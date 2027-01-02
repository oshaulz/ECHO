#include "cli/real_case_helpers.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/stochastic.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/surface/surface_layer.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace echo::cli {

int run_real_case(int argc, char* argv[]) {
    echo::RunConfig rcfg;
    echo::make_preset_config("great_lakes_2km", rcfg);
    bool explicit_stoch_override = false;
    bool cli_stoch_val = true;
    RealCaseCLIOptions t1_opts;

    // Pass 1: load optional --config <file.toml> first so CLI flags cleanly override it
    std::string config_path;
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--config" && a + 1 < argc) {
            config_path = argv[++a];
        }
    }
    if (!config_path.empty()) {
        std::string err;
        if (!echo::load_config_file(config_path, rcfg, err)) {
            std::cerr << "[ECHO] Config error in " << config_path << ": " << err << "\n";
            return 1;
        }
        std::cout << "\n[ECHO Config] Loaded " << config_path << " (preset=" << rcfg.preset << ")\n";
    }

    // Pass 2: apply --set overrides and direct CLI flags in order
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        bool missing_val = false;
        auto next_val = [&](const std::string& flag) -> std::string {
            if (a + 1 >= argc) {
                std::cerr << "[ECHO] Missing argument for " << flag << "\n";
                missing_val = true;
                return "";
            }
            return argv[++a];
        };
        try {
            if (arg == "--config")            { (void)next_val(arg); }
            else if (arg == "--ffsl" || arg == "--gale") {
                rcfg.model.dycore = echo::DycoreType::FFSL;
            }
            else if (arg == "--dycore") {
                std::string dv = next_val(arg);
                if (missing_val) return 1;
                std::string err;
                if (!echo::apply_config_override(rcfg, "dynamics.dycore=" + dv, err)) {
                    std::cerr << "[ECHO] " << err << "\n";
                    return 1;
                }
                if (rcfg.model.dycore == echo::DycoreType::RK3Hevi && rcfg.model.dt > 36.0) {
                    rcfg.model.dt = 10.0;
                    rcfg.model.n_acoustic = 6;
                }
            }
            else if (arg == "--set") {
                std::string ov = next_val(arg);
                if (missing_val) return 1;
                std::string err;
                if (!echo::apply_config_override(rcfg, ov, err)) {
                    std::cerr << "[ECHO] " << err << "\n";
                    return 1;
                }
            }
            else if (arg == "--p3-2cat-ice") {
                rcfg.model.enable_p3_2cat_ice = true;
            }
            else if (arg == "--p3-3mom-ice") {
                rcfg.model.enable_p3_3mom_ice = true;
            }
            else if (arg == "--smoke-aod" || arg == "--smoke-tracer") {
                rcfg.model.enable_smoke_tracer = true;
            }
            else if (arg == "--smoke-rad") {
                rcfg.model.enable_smoke_tracer = true;
                rcfg.model.smoke_rad_feedback  = true;
            }
            else if (arg == "--smoke-ccn") {
                rcfg.model.enable_smoke_tracer = true;
                rcfg.model.smoke_ccn_feedback  = true;
            }
            else if (arg == "--surface-v5") {
                rcfg.model.enable_surface_v5 = true;
            }
            else if (arg == "--enable-spp") {
                rcfg.model.enable_spp = true;
                rcfg.spp.enabled      = true;
            }
            else if (arg == "--no-spp") {
                rcfg.model.enable_spp = false;
                rcfg.spp.enabled      = false;
            }
            else if (arg == "--spec-nudge-tau") {
                const double tau_s = std::max(0.0, std::stod(next_val(arg)));
                rcfg.model.spectral_nudge_tau = tau_s;
                rcfg.model.spec_nudge_tau_s   = static_cast<echo::Real>(tau_s);
                rcfg.model.enable_spectral_nudging = (tau_s > 0.0);
            }
            else if (arg == "--spec-nudge-per-member") {
                rcfg.model.spec_nudge_ens_mean_only = false;
            }
            else if (arg == "--hybrid-envar") {
                t1_opts.hybrid_envar_beta = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
                if (t1_opts.hybrid_envar_beta > 0.0) t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-envar") {
                t1_opts.enable_dual_res_envar = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-beta") {
                t1_opts.dual_res_beta = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
                if (t1_opts.dual_res_beta > 0.0) {
                    t1_opts.enable_dual_res_envar = true;
                    t1_opts.force_det_3dvar = true;
                }
            }
            else if (arg == "--dual-res-stride") {
                t1_opts.dual_res_stride = std::max(2, std::min(16, std::stoi(next_val(arg))));
                t1_opts.dual_res_stride_explicit = true;
            }
            else if (arg == "--dual-res-members") {
                t1_opts.dual_res_members = std::max(2, std::min(64, std::stoi(next_val(arg))));
                t1_opts.dual_res_members_explicit = true;
            }
            else if (arg == "--dual-res-ens-nc" || arg == "--dual-res-geps") {
                t1_opts.dual_res_geps_path = next_val(arg);
                t1_opts.enable_dual_res_envar = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-4d") {
                t1_opts.enable_dual_res_4d = true;
            }
            else if (arg == "--no-dual-res-4d") {
                t1_opts.enable_dual_res_4d = false;
            }
            else if (arg == "--multiscale-da" || arg == "--multiscale-cascade") {
                t1_opts.enable_multiscale_da = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--cloud-before-pass2") {
                t1_opts.cloud_before_pass2 = true;
            }
            else if (arg == "--no-cloud-before-pass2") {
                t1_opts.cloud_before_pass2 = false;
            }
            else if (arg == "--var-topo-scale") {
                t1_opts.var_topo_scale_m = std::stod(next_val(arg));
            }
            else if (arg == "--no-var-coast-block") {
                t1_opts.var_coast_block = false;
            }
            else if (arg == "--var-outer-loops") {
                t1_opts.var_outer_loops = std::max(1, std::stoi(next_val(arg)));
            }
            else if (arg == "--no-varqc-huber") {
                t1_opts.varqc_huber = false;
            }
            else if (arg == "--varqc-huber-c") {
                t1_opts.varqc_huber_c = std::max(0.5, std::stod(next_val(arg)));
            }
            else if (arg == "--varbc")            t1_opts.enable_varbc = true;
            else if (arg == "--no-varbc")         t1_opts.enable_varbc = false;
            else if (arg == "--enable-mw-tb")     t1_opts.enable_mw_tb = true;
            else if (arg == "--no-mw-tb")         t1_opts.enable_mw_tb = false;
            else if (arg == "--varbc-file")       t1_opts.varbc_file_path = next_val(arg);
            else if (arg == "--varbc-in")         t1_opts.varbc_in_path = next_val(arg);
            else if (arg == "--varbc-out")        t1_opts.varbc_out_path = next_val(arg);
            else if (arg == "--morphing-letkf")   t1_opts.enable_morphing_letkf = true;
            else if (arg == "--no-morphing-letkf") t1_opts.enable_morphing_letkf = false;
            else if (arg == "--cmra-sup1-blend")  t1_opts.cmra_sup1_blend = true;
            else if (arg == "--out-profile") {
                std::string pv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : pv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (pv == "core") {
                    rcfg.io.out_profile = echo::OutputProfile::Core;
                } else if (pv == "full") {
                    rcfg.io.out_profile = echo::OutputProfile::Full;
                } else if (pv == "subhourly") {
                    rcfg.io.out_profile = echo::OutputProfile::Subhourly;
                } else {
                    std::cerr << "[ECHO] Invalid --out-profile '" << pv << "' (expected: full | core | subhourly)\n";
                    return 1;
                }
            }
            else if (arg == "--init")         rcfg.io.init_path = next_val(arg);
            else if (arg == "--lbc")          rcfg.io.lbc_path = next_val(arg);
            else if (arg == "--obs")          rcfg.io.obs_path = next_val(arg);
            else if (arg == "--obs-4d")       t1_opts.obs_4d_path = next_val(arg);
            else if (arg == "--det-3dvar")    t1_opts.force_det_3dvar = true;
            else if (arg == "--ls-blend-alpha") t1_opts.ls_blend_alpha = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
            else if (arg == "--caldas-soil-da") t1_opts.enable_caldas_soil_da = true;
            else if (arg == "--cloud-analysis") t1_opts.enable_cloud_analysis = true;
            else if (arg == "--mrms-goes")    rcfg.io.mrms_goes_path = next_val(arg);
            else if (arg == "--lh-iau-radar") t1_opts.lh_iau_radar_path = next_val(arg);
            else if (arg == "--lh-iau-radar-end") t1_opts.lh_iau_radar_end_path = next_val(arg);
            else if (arg == "--lh-iau-minutes") t1_opts.lh_iau_minutes = std::max(0.0, std::min(60.0, std::stod(next_val(arg))));
            else if (arg == "--boost-manifest") t1_opts.boost_manifest_path = next_val(arg);
            else if (arg == "--gridded-da")   { rcfg.io.fused_radar_path = next_val(arg); rcfg.io.radar_nudge = true; }
            else if (arg == "--fused-radar")  rcfg.io.fused_radar_path = next_val(arg);
            else if (arg == "--restart-in")   rcfg.io.restart_in_path = next_val(arg);
            else if (arg == "--restart-out")  rcfg.io.restart_out_path = next_val(arg);
            else if (arg == "--out")          rcfg.io.out_path = next_val(arg);
            else if (arg == "--subhourly-out") rcfg.io.subhourly_out_path = next_val(arg);
            else if (arg == "--subhourly-interval") rcfg.io.subhourly_interval_s = std::max(1.0, std::stod(next_val(arg)));
            else if (arg == "--n-ens")        rcfg.grid.n_ens = std::max(1, std::stoi(next_val(arg)));
            else if (arg == "--hours")        rcfg.io.duration_s = std::max(0.0, std::stod(next_val(arg)) * 3600.0);
            else if (arg == "--minutes")      rcfg.io.duration_s = std::max(0.0, std::stod(next_val(arg)) * 60.0);
            else if (arg == "--dt")           rcfg.model.dt = std::max(0.5, std::stod(next_val(arg)));
            else if (arg == "--out-interval") rcfg.io.out_interval_s = std::max(1.0, std::stod(next_val(arg)));
            else if (arg == "--iau-steps")    rcfg.letkf.iau_steps = std::max(0, std::stoi(next_val(arg)));
            else if (arg == "--horiz-loc")    rcfg.letkf.horiz_loc_m = std::max(1000.0, std::stod(next_val(arg)));
            else if (arg == "--no-letkf")     rcfg.letkf.enabled = false;
            else if (arg == "--no-stochastic") { explicit_stoch_override = true; cli_stoch_val = false; }
            else if (arg == "--radar-nudge")  rcfg.io.radar_nudge = true;
            else if (arg == "--members-mode") {
                std::string mv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : mv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (mv == "none" || mv == "off") {
                    rcfg.io.members_mode = echo::MembersExportMode::None;
                    rcfg.io.save_members = false;
                } else if (mv == "radar") {
                    rcfg.io.members_mode = echo::MembersExportMode::Radar;
                    rcfg.io.save_members = true;
                } else if (mv == "all") {
                    rcfg.io.members_mode = echo::MembersExportMode::All;
                    rcfg.io.save_members = true;
                } else {
                    std::cerr << "[ECHO] Invalid --members-mode '" << mv << "' (expected: all | radar | none)\n";
                    return 1;
                }
            }
            else if (arg == "--no-members")   { rcfg.io.save_members = false; rcfg.io.members_mode = echo::MembersExportMode::None; }
            else if (arg == "--compress") {
                std::string cv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : cv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (cv == "none" || cv == "off") {
                    rcfg.io.compress = echo::ForecastCompression::None;
                } else if (cv == "deflate" || cv == "zlib") {
                    rcfg.io.compress = echo::ForecastCompression::Deflate;
                } else if (cv == "zstd" || cv == "zstandard") {
                    rcfg.io.compress = echo::ForecastCompression::Zstd;
                } else {
                    std::cerr << "[ECHO] Invalid --compress '" << cv << "' (expected: deflate | zstd | none)\n";
                    return 1;
                }
            }
            else if (arg == "--io-sync-interval") {
                rcfg.io.sync_interval = std::max(0, std::stoi(next_val(arg)));
            }
            else if (arg == "--seed")         rcfg.model.rng_seed = std::stoull(next_val(arg));
            else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                std::cerr << "[ECHO] Unknown option: " << arg << "\n";
                return 1;
            }
            if (missing_val) return 1;
        } catch (const std::exception& ex) {
            std::cerr << "[ECHO] Invalid value for " << arg << ": " << ex.what() << "\n";
            return 1;
        }
    }

    if (explicit_stoch_override) {
        rcfg.model.enable_sppt = cli_stoch_val;
        rcfg.model.enable_skeb = cli_stoch_val;
        rcfg.model.enable_spp  = cli_stoch_val;
        rcfg.spp.enabled       = cli_stoch_val;
    }

    std::vector<std::string> warnings;
    std::string val_err;
    if (!echo::validate_config(rcfg, warnings, val_err)) {
        std::cerr << "[ECHO] Invalid configuration: " << val_err << "\n";
        return 1;
    }
    for (const auto& w : warnings) {
        std::cout << "[ECHO] Warning: " << w << "\n";
    }

    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        return run_real_case_ffsl(rcfg, t1_opts);
    }

    const std::string& lh_iau_radar_path     = t1_opts.lh_iau_radar_path;
    const std::string& lh_iau_radar_end_path = t1_opts.lh_iau_radar_end_path;
    const double       lh_iau_minutes        = t1_opts.lh_iau_minutes;
    const std::string& obs_4d_path           = t1_opts.obs_4d_path;
    const bool         force_det_3dvar       = t1_opts.force_det_3dvar;
    const bool         enable_cloud_analysis = t1_opts.enable_cloud_analysis;

    const std::string& init_path = rcfg.io.init_path;
    const std::string& lbc_path = rcfg.io.lbc_path;
    const std::string& obs_path = rcfg.io.obs_path;
    const std::string& mrms_goes_path = rcfg.io.mrms_goes_path;
    const std::string& fused_radar_path = rcfg.io.fused_radar_path;
    const std::string& restart_in_path = rcfg.io.restart_in_path;
    const std::string& restart_out_path = rcfg.io.restart_out_path;
    const std::string& out_path = rcfg.io.out_path;

    const int n_ens = rcfg.grid.n_ens;
    const double duration_s = rcfg.io.duration_s;
    const double dt = rcfg.model.dt;
    const double out_interval_s = rcfg.io.out_interval_s;
    const int iau_steps = rcfg.letkf.iau_steps;
    const bool enable_letkf = rcfg.letkf.enabled;
    const bool enable_radar_nudge = rcfg.io.radar_nudge;
    const echo::MembersExportMode members_mode = rcfg.io.members_mode;
    const uint64_t seed = rcfg.model.rng_seed;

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

    std::cout << "\n[ECHO Run] Loaded " << init_path << " (" << meta.source_model << ", valid "
              << meta.valid_time_utc << ")\n";
    std::cout << "  Grid      : " << grid->cfg.nx << " x " << grid->cfg.ny << " x " << grid->cfg.nz
              << " (dx=" << grid->cfg.dx << " m, n_ens=" << grid->cfg.n_ens
              << ", state=" << std::fixed << std::setprecision(1) << state->memory_mb() << " MB)\n";

    // Optional warm-cycling restart
    bool warm_started = false;
    bool restart_has_sfc_diag = false;
    if (!restart_in_path.empty()) {
        if (echo::io::load_restart_netcdf(restart_in_path, *grid, *state, ref.get(), &restart_has_sfc_diag)) {
            warm_started = true;
            std::cout << "  Warm Start: Loaded restart state from " << restart_in_path
                      << " (t=" << state->sim_time_s << " s)\n";
            // Zero cycle accumulators (precip_rain/ice, smoke_*_dep) on --restart-in handoff
            state->zero_cycle_accumulators();
            state->sim_time_s = 0.0;
        } else {
            std::cerr << "[ECHO] Warning: Failed to load restart " << restart_in_path
                      << "; proceeding with cold start.\n";
        }
    }

    // 2. Finalize operational ModelConfig from RunConfig + init metadata
    echo::ModelConfig mcfg = rcfg.model;
    mcfg.start_day_of_year = static_cast<int>(std::lround(meta.day_of_year));
    mcfg.start_utc_seconds = meta.utc_hour * 3600.0;
    mcfg.enable_sppt = rcfg.model.enable_sppt && (n_ens > 1);
    mcfg.enable_skeb = rcfg.model.enable_skeb && (n_ens > 1);
    mcfg.enable_spp  = (rcfg.model.enable_spp || rcfg.spp.enabled) && (n_ens > 1);

    // 3. Add balanced zero-mean initial-condition perturbations for cold-started ensembles
    if (n_ens > 1 && !warm_started) {
        echo::ensemble::StochasticEngine::add_ic_perturbations(
            *grid, *state, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), seed, 8, ref.get());
        echo::da::hydrostatic_rebalance(*grid, *ref, *state);
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/true);
        std::cout << "  Ensemble  : Generated " << n_ens << " hydrostatically balanced IC members\n";
    } else if (!warm_started || !restart_has_sfc_diag) {
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
    }

    // 4. Load surface/upper-air obs CSV; cold starts & deterministic runs use spread-preserving Mean-OI;
    //    warm-started ensembles run GPU LETKF + IAU BEFORE Pass A/B radar assimilation.
    std::vector<echo::da::Observation> all_obs;
    int holdout_skipped = 0;
    if (!obs_path.empty()) {
        if (echo::io::load_obs_csv(obs_path, *grid, all_obs, &holdout_skipped)) {
            std::cout << "  Obs CSV   : Loaded " << all_obs.size() << " observations from " << obs_path
                      << " (" << holdout_skipped << " blind holdout stations excluded)\n";
        }
    }
    bool use_iau = false;
    echo::da::IAUIncrement iau_inc;
    const bool has_radar_da = (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge));
    const bool run_warm_letkf = (warm_started && enable_letkf && n_ens >= 2);
    const bool will_run_radar_letkf = (enable_letkf && n_ens >= 2 && !fused_radar_path.empty() && !enable_radar_nudge);
    const std::string eff_varbc_in = !t1_opts.varbc_in_path.empty()
                                         ? t1_opts.varbc_in_path
                                         : (!t1_opts.varbc_file_path.empty()
                                                ? t1_opts.varbc_file_path
                                                : (!restart_in_path.empty() ? (restart_in_path + ".varbc.json") : ""));
    const std::string eff_varbc_out = !t1_opts.varbc_out_path.empty()
                                          ? t1_opts.varbc_out_path
                                          : (!t1_opts.varbc_file_path.empty()
                                                 ? t1_opts.varbc_file_path
                                                 : (!restart_out_path.empty() ? (restart_out_path + ".varbc.json") : ""));
    echo::io::VarBCState varbc_state{};
    varbc_state.enabled = t1_opts.enable_varbc;
    bool varbc_updated = false;
    if (t1_opts.enable_varbc && !eff_varbc_in.empty() && echo::io::load_varbc_state(eff_varbc_in, varbc_state)) {
        varbc_state.enabled = t1_opts.enable_varbc;
    }
    if (!run_warm_letkf && !all_obs.empty()) {
        const bool use_3dvar = should_use_det_3dvar(all_obs, force_det_3dvar);
        if (use_3dvar) {
            const bool arm_3dvar_iau = (iau_steps > 0 && !will_run_radar_letkf && !has_radar_da &&
                                        can_fit_iau_buffer(grid->cfg, 5.5));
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
            std::unique_ptr<echo::da::DualResEnVarOp> rk3_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> rk3_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1_opts, rk3_dual_op, rk3_dual_stepper);
            configure_3dvar_from_cli(t1_opts, vcfg, rk3_dual_op.get());
            const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;
            echo::io::Balanced3DVarStats vstats{};
            const int n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, all_obs, *state, nullptr, vcfg, &vstats, nullptr, nullptr,
                ens_bg_ptr, nullptr, &varbc_state);
            rk3_dual_op.reset();
            rk3_dual_stepper.reset();
            if (n_assimilated > 0) {
                if ((vstats.n_abi_used > 0 || vstats.n_mw_used > 0) && t1_opts.enable_varbc) varbc_updated = true;
                if (!eff_varbc_out.empty() && t1_opts.enable_varbc &&
                    (varbc_updated || !t1_opts.varbc_file_path.empty() || !t1_opts.varbc_out_path.empty())) {
                    (void)echo::io::save_varbc_state(eff_varbc_out, varbc_state);
                }
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (arm_3dvar_iau) {
                    echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
                    use_iau = true;
                } else if (mcfg.enable_surface) {
                    echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            } else if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement();
            }
        } else {
            const int n_assimilated = echo::io::apply_surface_obs_oi(*grid, *ref, all_obs, *state);
            if (n_assimilated > 0) {
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
        }
    }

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

    if (enable_letkf && n_ens >= 2 && !letkf_obs.empty()) {
        const bool arm_letkf_iau = (iau_steps > 0 && !has_radar_da && can_fit_iau_buffer(grid->cfg, 5.5));
        echo::View3D<echo::Real> bg_thp0;
        if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
            stash_iau_bg(*state, iau_inc);
        } else if (mcfg.enable_surface) {
            bg_thp0 = snapshot_k0_thp(*state);
        }

        echo::da::LETKFConfig lcfg;
        lcfg.horiz_loc_m = rcfg.letkf.horiz_loc_m;
        lcfg.vert_loc_m = rcfg.letkf.vert_loc_m;
        lcfg.mult_inflation = rcfg.letkf.mult_inflation;
        lcfg.adaptive_inflation = rcfg.letkf.adaptive_inflation;
        lcfg.rtps_alpha = rcfg.letkf.rtps_alpha;
        lcfg.mask_aware_surface = rcfg.letkf.mask_aware_surface;
        lcfg.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
        lcfg.weight_stride_xy = rcfg.letkf.weight_stride_xy;
        lcfg.weight_stride_z = rcfg.letkf.weight_stride_z;
        lcfg.adaptive_obs_loc = true;
        bool has_w3d_obs = false;
        for (const auto& o : letkf_obs) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { has_w3d_obs = true; break; }
        }
        lcfg.assimilate_w = has_w3d_obs;

        auto t_da0 = std::chrono::steady_clock::now();
        auto stats = echo::da::assimilate_letkf(*grid, *ref, lcfg, letkf_obs, *state);
        Kokkos::fence();
        double da_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_da0).count();

        std::cout << "  LETKF DA  : " << stats.assimilated_obs << "/" << stats.total_obs
                  << " assimilated (" << stats.rejected_qc << " QC rejected) in "
                  << std::setprecision(2) << da_s << " s | RMSE " << std::setprecision(3)
                  << stats.prior_rmse << " -> " << stats.posterior_rmse
                  << " | Spread " << stats.mean_prior_spread << " -> " << stats.mean_posterior_spread << "\n";

        if (arm_letkf_iau && stats.assimilated_obs > 0) {
            echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
            use_iau = true;
        } else if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement();
        } else if (stats.assimilated_obs > 0 && mcfg.enable_surface) {
            echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
            sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        }
    }

    // 5a. Pass A: Full-domain MRMS+GOES storm seeding & strictly gated aloft clear-air suppression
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

        // 5b. Pass B: Regional Gridded DA (4D multi-radar winds + exact P3 inverse + updraft balance; RK3-HEVI)
        if (!fused_radar_path.empty() && enable_radar_nudge) {
            echo::io::GriddedDAConfig gda_cfg;
            gda_cfg.enable_helmholtz_project = false;
            gda_cfg.enable_sup1_prior_blend  = t1_opts.cmra_sup1_blend;
            echo::io::GriddedDAStats gda_st;
            if (echo::io::apply_gridded_radar_da(
                    fused_radar_path, *grid, *ref, gda_cfg, *state, nullptr, &gda_st)) {
                radar_or_cloud_modified = true;
                std::cout << "  GriddedDA : Assimilated 4D multi-radar analysis from " << fused_radar_path
                          << " (uv=" << gda_st.n_uv_cells << " [sup2=" << gda_st.n_sup2_cells
                          << ", sup1=" << gda_st.n_sup1_cells << "], w=" << gda_st.n_w_levels
                          << ", wet=" << gda_st.n_wet_cells << ", updraft=" << gda_st.n_updraft_cells
                          << ", rk3_hevi)\n";
            }
        }

        // 5b2. GSD Cloud Analysis (based on NOAA/GSD HRRR; RK3-HEVI)
        if (run_cloud_analysis_if_enabled(*grid, *ref, mrms_goes_path, fused_radar_path, all_obs, enable_cloud_analysis, *state)) {
            radar_or_cloud_modified = true;
        }
        if (radar_or_cloud_modified && mcfg.enable_surface) {
            sync_surface_preserving_untouched(*grid, *ref, mcfg, pr_snap, *state);
        }
    }
    if (!eff_varbc_out.empty() && t1_opts.enable_varbc &&
        (varbc_updated || !t1_opts.varbc_file_path.empty() || !t1_opts.varbc_out_path.empty())) {
        (void)echo::io::save_varbc_state(eff_varbc_out, varbc_state);
    }

    // 5c. Optional Guarded Pre-Forecast Radar Latent Heating IAU (pre-cycling only; 0 B / 0 ms when omitted)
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
                      << " K/s, dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k << " K, rk3_hevi)\n";
        }
    }

    // 5d. Optional opt-in 4D-LETKF asynchronous observation trajectory (RK3-HEVI)
    echo::da::EnsembleObsTrajectory obs_4d_traj;
    if (!obs_4d_path.empty() && enable_letkf && n_ens >= 2) {
        std::vector<echo::da::Observation> obs_4d_host;
        int holdout_4d = 0;
        if (echo::io::load_obs_csv(obs_4d_path, *grid, obs_4d_host, &holdout_4d) && !obs_4d_host.empty()) {
            obs_4d_traj = echo::da::EnsembleObsTrajectory(obs_4d_host, n_ens);
            const int rec0 = echo::da::record_obs_slot(*grid, *ref, *state, 0.0, 0.5 * dt, obs_4d_traj);
            std::cout << "  4D-LETKF  : Armed async trajectory from " << obs_4d_path
                      << " (" << obs_4d_host.size() << " obs, " << holdout_4d
                      << " holdout excluded, t=0 recorded=" << rec0 << ", rk3_hevi)\n";
        }
    }

    // 6. Open optional time-varying Davies LBC streamer
    echo::io::LBCStreamer lbc;
    if (!lbc_path.empty()) {
        if (!lbc.open(lbc_path, *grid, mcfg.davies_width) || !lbc.update(0.0, *ref, *state)) {
            std::cerr << "[ECHO] ERROR: Failed to load valid LBC stream from " << lbc_path << "\n";
            return 1;
        }
        std::cout << "  LBC Stream: Opened " << lbc_path << " (" << lbc.num_times() << " time levels)\n";
    }

    // 7. Create CF-1.10 ensemble forecast writer & run forecast integration
    echo::Dycore dycore(*grid, *ref, mcfg);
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
    echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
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

    const int total_steps = static_cast<int>(std::llround(duration_s / dt));
    const int out_stride = std::max(1, static_cast<int>(std::llround(out_interval_s / dt)));
    const int swath_stride = std::max(1, static_cast<int>(std::llround(60.0 / dt)));  // Track swaths every 60 s
    std::cout << "\nIntegrating " << total_steps << " RK3 steps (" << std::setprecision(2)
              << duration_s / 3600.0 << " h, dt=" << dt << " s, output every "
              << out_interval_s << " s)...\n";

    auto t_run0 = std::chrono::steady_clock::now();
    for (int step = 1; step <= total_steps; ++step) {
        if (use_iau && step <= iau_steps) {
            echo::da::apply_iau_step(*grid, iau_inc, *state, step);
            if (mcfg.enable_surface) {
                const double w_iau = echo::da::iau_hann_weight(step, iau_steps);
                echo::io::couple_soil_to_da_increment(*grid, *ref, iau_inc.dtheta_p, *state, w_iau);
            }
        }
        if (lbc.is_open() && (step % 6 == 1 || step == total_steps)) {
            lbc.update(state->sim_time_s, *ref, *state);
        }
        if (lh_iau.is_active()) {
            lh_iau.apply_step(state->sim_time_s, dt, *grid, *ref, *state);
        }
        dycore.step(*state, dt);

        if (obs_4d_traj.n_obs > 0) {
            echo::da::record_obs_slot(*grid, *ref, *state, state->sim_time_s, 0.5 * dt, obs_4d_traj);
        }

        if (step % swath_stride == 0 || step % out_stride == 0 || step == total_steps) {
            echo::ensemble::update_hazard_swaths(*grid, *ref, *state, ens_diag);
        }

        const bool is_out_rk3 = (step % out_stride == 0 || step == total_steps);
        const bool is_sh_rk3 = has_subhourly && (step % subhourly_stride == 0 || step == total_steps);
        if (is_out_rk3) {
            if (has_writer) {
                writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_sh_rk3) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
            }
            auto d0 = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
            std::cout << "  [t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] max|w|=" << std::setprecision(2) << d0.max_abs_w
                      << " m/s | max|u|=" << d0.max_abs_u
                      << " m/s | max_qr=" << std::setprecision(2) << d0.max_qr * 1000.0
                      << " g/kg | max_qi=" << d0.max_qi * 1000.0 << " g/kg\n";
        } else if (is_sh_rk3) {
            subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
        }
    }
    Kokkos::fence();
    double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    writer.close();
    if (has_subhourly) subhourly_writer.close();

    if (obs_4d_traj.n_obs > 0 && obs_4d_traj.count_recorded() > 0) {
        echo::da::LETKFConfig lcfg_4d;
        lcfg_4d.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
        lcfg_4d.vert_loc_m            = rcfg.letkf.vert_loc_m;
        lcfg_4d.mult_inflation        = rcfg.letkf.mult_inflation;
        lcfg_4d.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
        lcfg_4d.rtps_alpha            = rcfg.letkf.rtps_alpha;
        lcfg_4d.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
        lcfg_4d.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
        lcfg_4d.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
        lcfg_4d.weight_stride_z       = rcfg.letkf.weight_stride_z;
        lcfg_4d.adaptive_obs_loc      = true;
        lcfg_4d.assimilate_w          = false;
        for (const auto& o : obs_4d_traj.obs_host) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { lcfg_4d.assimilate_w = true; break; }
        }
        echo::View3D<echo::Real> bg_thp0_4d;
        if (mcfg.enable_surface) bg_thp0_4d = snapshot_k0_thp(*state);
        auto st4d = echo::da::assimilate_4d_letkf(*grid, *ref, lcfg_4d, obs_4d_traj, *state);
        if (st4d.assimilated_obs > 0 && mcfg.enable_surface) {
            echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0_4d, *state, 1.0);
        }
        std::cout << "  4D-LETKF  : Assimilated " << st4d.assimilated_obs << "/" << st4d.total_obs
                  << " (" << st4d.rejected_qc << " QC rej) | RMSE " << std::setprecision(3)
                  << st4d.prior_rmse << " -> " << st4d.posterior_rmse
                  << " | rho=" << std::setprecision(2) << st4d.applied_inflation << "\n";
    }

    if (!restart_out_path.empty()) {
        if (echo::io::save_restart_netcdf(restart_out_path, *grid, *state, ref.get())) {
            std::cout << "  Restart   : Saved warm-cycling checkpoint to " << restart_out_path << "\n";
        }
    }

    double mcups = (run_s > 0.0)
                       ? (static_cast<double>(grid->cfg.n_ens) * grid->cfg.nx * grid->cfg.ny *
                          grid->cfg.nz * total_steps / (run_s * 1.0e6))
                       : 0.0;
    std::cout << "\nCompleted forecast in " << std::setprecision(2) << run_s
              << " s (" << mcups << " MCUPS) -> " << out_path << "\n";
    return 0;
}


}  // namespace echo::cli
