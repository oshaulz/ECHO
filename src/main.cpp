#include "cli/real_case_helpers.hpp"
#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "io/snapshot_writer.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace echo::cli {

void print_usage() {
    std::cout << "\nUsage:\n"
              << "  echo smoke [--rk3]                     Run 4-member ECHO (FFSL) smoke test (--rk3 for RK3-HEVI)\n"
              << "  echo info                              Print operational domain presets (incl. hrrr_hrdps_2km)\n"
              << "  echo config-init [options]             Generate a commented .toml config file\n"
              << "  echo config-check --config <file>      Validate a .toml config & print summary\n"
              << "  echo run [--config <file>] [options]   Run a real-case forecast / DA cycle\n"
              << "\nOptions for 'echo config-init':\n"
              << "  --preset <name>       hrrr_hrdps_2km | great_lakes_2km | north_america_stretched_gl2km |\n"
              << "                        north_america_6to12km | custom\n"
              << "  --out <file.toml>     Output path (prints to stdout if omitted)\n"
              << "\nOptions for 'echo config-check':\n"
              << "  --config <file.toml>  Path to ECHO TOML/INI config file\n"
              << "  --set <sec.key=val>   Apply inline override (repeatable)\n"
              << "\nOptions for 'echo run' (CLI flags override --config values):\n"
              << "  --config <file.toml>  Load full run configuration from TOML/INI file\n"
              << "  --dycore <name>       Dynamical core: ffsl (default) | rk3_hevi (reference baseline)\n"
              << "  --set <sec.key=val>   Inline config override, e.g. --set ffsl.enable_hazards=true (repeatable)\n"
              << "  --p3-2cat-ice         Enable 2-category P3 ice (rimed graupel/hail + unrimed snow/cirrus)\n"
              << "  --p3-3mom-ice         Enable 3-moment P3 ice reflectivity zi1/zi2 (dynamic shape mu_i)\n"
              << "  --smoke-aod           Enable wildfire smoke tracer q_smoke (alias: --smoke-tracer)\n"
              << "  --smoke-rad           Enable smoke SW/LW Delta-Eddington radiative feedback (implies --smoke-aod)\n"
              << "  --smoke-ccn           Enable smoke CCN droplet-activation feedback (implies --smoke-aod)\n"
              << "  --surface-v5          Enable 2-layer snow/canopy/FLake-lite/Urban surface physics\n"
              << "  --enable-spp / --no-spp  Toggle GPU Stochastically Perturbed Parameterizations (SPP)\n"
              << "  --spec-nudge-tau <S>  Spectral nudging relaxation timescale [s] (default: 3600; enables nudging)\n"
              << "  --spec-nudge-per-member  Nudge each ensemble member individually instead of ensemble-mean-only\n"
              << "  --hybrid-envar <beta> Hybrid 3D/4D-EnVar ensemble covariance weight beta in [0, 1]\n"
              << "  --dual-res-envar      Enable Dual-Resolution 10-20km->2km Hybrid EnVar (0 B VRAM when off)\n"
              << "  --dual-res-beta <B>   Dual-Res ensemble covariance weight beta in [0, 1] (default: 0.5)\n"
              << "  --dual-res-stride <S> Dual-Res coarse stride 5..10 (default: 5; auto-matched from NetCDF)\n"
              << "  --dual-res-members <N> Dual-Res coarse ensemble member count (default: 24)\n"
              << "  --dual-res-ens-nc <f> Coarse ECMWF ENS / GEPS NetCDF-4 for streaming 3D/4D DualRes-EnVar\n"
              << "  --dual-res-geps <f>   Alias for --dual-res-ens-nc\n"
              << "  --dual-res-4d / --no-dual-res-4d  Toggle true 4D-DualRes-EnVar on FGAT legs (default: ON)\n"
              << "  --multiscale-da       Enable 2-Pass Multi-Scale Cascade (synoptic + mesoscale)\n"
              << "  --multiscale-cascade  Alias for --multiscale-da\n"
              << "  --cloud-before-pass2 / --no-cloud-before-pass2  Run CloudDA before mesoscale pass when cascade ON (default: ON)\n"
              << "  --var-topo-scale <m>  3D-Var terrain-difference correlation scale [m] (default: 350; <=0 off)\n"
              << "  --no-var-coast-block  Disable strict land/water coastline blocking in 3D-Var\n"
              << "  --var-outer-loops <N> 3D-Var nonlinear outer loops (default: 2)\n"
              << "  --no-varqc-huber      Disable smooth Huber-norm Variational QC (VarQC)\n"
              << "  --varqc-huber-c <c>   Huber VarQC transition cutoff [sigma] (default: 2.5)\n"
              << "  --varbc / --no-varbc  Toggle Online GOES ABI/MW Variational Bias Correction (VarBC, default: ON)\n"
              << "  --enable-mw-tb / --no-mw-tb  Toggle All-Sky Microwave Tb radiance DA (default: OFF)\n"
              << "  --varbc-file <path>   Load & persist VarBC JSON coefficients across cycles (read + write)\n"
              << "  --varbc-in <path>     Load initial VarBC JSON coefficients (defaults to <restart-in>.varbc.json)\n"
              << "  --varbc-out <path>    Save updated VarBC JSON coefficients (defaults to <restart-out>.varbc.json)\n"
              << "  --morphing-letkf / --no-morphing-letkf  Toggle Horizontal-SO(2) Morphing LETKF (default: ON)\n"
              << "  --cmra-sup1-blend     Enable CMRA V3.1 guarded two-way prior blend on support_class==1 gaps\n"
              << "  --out-profile <mode>  ForecastWriter output profile: full (default, ~56 vars) | core (~15 vars) | subhourly (6 vars)\n"
              << "  --init <file>         Input echo_init.nc (GDPS/RDPS/RAP/RRFS + WCPS/GLERL + DEM)\n"
              << "  --lbc <file>          Time-varying echo_lbc.nc for Davies boundary sponge & spectral nudging\n"
              << "  --obs <file>          SWOB-ML / buoy / sonde observations CSV\n"
              << "  --obs-4d <file>       Opt-in 4D-LETKF async obs CSV (recorded along leg, assimilated before restart-out)\n"
              << "  --det-3dvar           Force Deterministic Balanced GPU 3D-Var on cold-start / n_ens=1 runs\n"
              << "  --ls-blend-alpha <A>  Scale-selective 2D DCT-II parent blending weight on warm cycles [0..1]\n"
              << "  --caldas-soil-da      Enable CaLDAS/HRRR dRH2 -> root-zone q_soil & 3-layer T_soil feedback\n"
              << "  --cloud-analysis      Force GSD Cloud Analysis (GOES-IR + METAR Ceil/ClrSky, based on HRRR)\n"
              << "  --mrms-goes <file>    Full-domain MRMS+GOES NetCDF-4 (Pass A storm init + aloft clear-air)\n"
              << "  --lh-iau-radar <file> Guarded pre-forecast radar latent-heating IAU NetCDF-4 (pre-cycling only)\n"
              << "  --lh-iau-radar-end <f> Optional end-of-leg radar NetCDF-4 for moving-storm LH-IAU interpolation\n"
              << "  --lh-iau-minutes <M>  LH-IAU ramp duration [min] (default: min(duration, 15); hard cap <= 60)\n"
              << "  --boost-manifest <f>  JSON manifest for in-process causal sub-hourly FGAT pre-forecast boost legs\n"
              << "  --gridded-da <file>   Gridded DA: 4D multi-radar (u,v,dBZ,dual-pol) + Helmholtz balance (Pass B)\n"
              << "  --fused-radar <file>  Fused multi-radar CF-1.10 NetCDF-4 (u,v,w,dBZ,dual-pol)\n"
              << "  --radar-nudge         Enable Gridded DA (3D winds + dual-pol P3 + updraft/Helmholtz balance)\n"
              << "  --restart-in <file>   Warm-start ensemble state from previous cycle restart\n"
              << "  --restart-out <file>  Save ensemble restart state at end of run (15-min/1h cycling)\n"
              << "  --out <file>          Output CF-1.10 NetCDF-4 ensemble forecast (default: echo_forecast.nc)\n"
              << "  --subhourly-out <f>   Optional lean 6-var 2D subhourly NetCDF-4 (refl, t2m, q2m, p_sfc, pwat, gust)\n"
              << "  --subhourly-interval <sec>  Subhourly output cadence [s] (default: 900 = 15 min)\n"
              << "  --n-ens <N>           Ensemble member count (default: 16; 1 = deterministic)\n"
              << "  --hours <H>           Forecast duration in hours (default: 6.0)\n"
              << "  --minutes <M>         Forecast duration in minutes (overrides --hours)\n"
              << "  --dt <sec>            Macro-timestep [s] (default: 60.0 FFSL; 10.0 RK3-HEVI)\n"
              << "  --out-interval <sec>  Forecast output cadence [s] (default: 1800)\n"
              << "  --iau-steps <N>       IAU ramp steps after warm-cycle LETKF analysis (default: 10)\n"
              << "  --horiz-loc <m>       LETKF horizontal localization half-width [m] (default: 40000)\n"
              << "  --no-letkf            Skip LETKF / 4D-MM-LETKF assimilation even if obs are supplied\n"
              << "  --no-stochastic       Disable SPPT/SKEB stochastic perturbations\n"
              << "  --members-mode <mode> 4D member export mode: all (default) | radar | none\n"
              << "  --no-members          Alias for --members-mode none (PMM & 40 km NMEP still written)\n"
              << "  --compress <codec>    NetCDF-4 compression: deflate (default) | zstd | none\n"
              << "  --io-sync-interval <N> Call nc_sync every N output frames (default: 4; 0 = close only)\n"
              << "  --seed <int>          PRNG seed for ensemble IC & SPPT/SKEB (default: 424242)\n";
}

void print_config_summary(const echo::RunConfig& rcfg, const std::vector<std::string>& warnings) {
    auto est = echo::estimate_config_memory_mb(rcfg);
    std::cout << "\n[ECHO Config Summary]\n"
              << "  Preset    : " << rcfg.preset << "\n"
              << "  Grid      : " << rcfg.grid.nx << " x " << rcfg.grid.ny << " x " << rcfg.grid.nz
              << " (dx=" << std::fixed << std::setprecision(0) << rcfg.grid.dx
              << " m, z_top=" << rcfg.grid.z_top << " m, n_ens=" << rcfg.grid.n_ens
              << (rcfg.grid.enable_horiz_stretch ? ", C^2 stretched" : ", uniform") << ")\n"
              << "  Dynamics  : dycore=" << echo::to_string(rcfg.model.dycore)
              << ", dt=" << std::setprecision(1) << rcfg.model.dt << " s";
    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        std::cout << ", 0 acoustic substeps";
    } else {
        std::cout << ", n_acoustic=" << rcfg.model.n_acoustic;
    }
    std::cout << ", spectral_nudging=" << (rcfg.model.enable_spectral_nudging ? "ON" : "OFF") << "\n";

    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        const auto& g = rcfg.model.ffsl;
        std::cout << "  FFSL Core : alpha_si=" << std::setprecision(2) << g.alpha_si
                  << ", n_fast=" << g.n_fast_modes
                  << ", cheb=" << g.cheb_outer_iters << "x" << g.cheb_local_sweeps
                  << ", duhamel=" << (g.enable_duhamel ? "ON" : "OFF")
                  << ", qdeim=" << (g.enable_qdeim ? "ON" : "OFF")
                  << ", wet_p3=" << (g.enable_wet_p3_compaction ? "ON" : "OFF")
                  << ", hazards_500m=" << (g.enable_hazards ? "ON" : "OFF") << "\n";
    }

    std::cout << "  Physics   : turb=" << (rcfg.model.enable_turbulence ? "ON" : "OFF")
              << ", pbl=" << (rcfg.model.enable_pbl_tke ? "ON" : "OFF")
              << ", sfc=" << (rcfg.model.enable_surface ? "ON" : "OFF")
              << ", sfc_v5=" << (rcfg.model.enable_surface_v5 ? "ON" : "OFF")
              << ", rad=" << (rcfg.model.enable_radiation ? "ON" : "OFF")
              << ", p3=" << (rcfg.model.enable_microphysics ? "ON" : "OFF")
              << ", p3_2cat=" << (rcfg.model.enable_p3_2cat_ice ? "ON" : "OFF")
              << ", p3_3mom=" << (rcfg.model.enable_p3_3mom_ice ? "ON" : "OFF")
              << ", smoke=" << (rcfg.model.enable_smoke_tracer ? "ON" : "OFF") << "\n"
              << "  Ensemble  : sppt=" << (rcfg.model.enable_sppt ? "ON" : "OFF")
              << ", skeb=" << (rcfg.model.enable_skeb ? "ON" : "OFF")
              << ", spp=" << ((rcfg.model.enable_spp || rcfg.spp.enabled) ? "ON" : "OFF")
              << ", out_profile=" << echo::to_string(rcfg.io.out_profile) << "\n";

    std::cout << "  LETKF/IAU : " << (rcfg.letkf.enabled ? "ON" : "OFF")
              << " (iau_steps=" << rcfg.letkf.iau_steps
              << ", horiz_loc=" << std::setprecision(0) << rcfg.letkf.horiz_loc_m << " m)\n"
              << "  Horizon   : " << std::setprecision(2) << (rcfg.io.duration_s / 3600.0)
              << " h (output every " << std::setprecision(0) << rcfg.io.out_interval_s << " s)\n"
              << "  Est. Mem  : " << std::setprecision(1) << est.total_mb / 1024.0
              << " GiB total (" << std::setprecision(0) << est.bytes_per_cell
              << " B/cell: state=" << std::setprecision(1) << est.state_mb / 1024.0
              << ", grid+ref=" << est.grid_ref_mb / 1024.0
              << ", lbc=" << est.lbc_mb / 1024.0
              << ", dycore=" << est.dycore_mb / 1024.0 << " GiB)\n";

    for (const auto& w : warnings) {
        std::cout << "  [WARN] " << w << "\n";
    }
}

int run_config_init(int argc, char* argv[]) {
    std::string preset = "great_lakes_2km";
    std::string out_path;

    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--preset" && a + 1 < argc) {
            preset = argv[++a];
        } else if (arg == "--out" && a + 1 < argc) {
            out_path = argv[++a];
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "[ECHO] Unknown option for config-init: " << arg << "\n";
            return 1;
        }
    }

    echo::RunConfig cfg;
    if (!echo::make_preset_config(preset, cfg)) {
        std::cerr << "[ECHO] Unknown preset '" << preset << "'.\n";
        return 1;
    }

    if (out_path.empty()) {
        std::cout << "\n" << echo::serialize_config_toml(cfg);
        return 0;
    }

    std::string err;
    if (!echo::write_config_file(out_path, cfg, err)) {
        std::cerr << "[ECHO] " << err << "\n";
        return 1;
    }
    std::cout << "\n[ECHO] Wrote config preset '" << preset << "' -> " << out_path << "\n";
    return 0;
}

int run_config_check(int argc, char* argv[]) {
    std::string config_path;
    std::vector<std::string> overrides;

    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--config" && a + 1 < argc) {
            config_path = argv[++a];
        } else if (arg == "--set" && a + 1 < argc) {
            overrides.push_back(argv[++a]);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "[ECHO] Unknown option for config-check: " << arg << "\n";
            return 1;
        }
    }

    if (config_path.empty()) {
        std::cerr << "[ECHO] --config <file.toml> is required for 'echo config-check'.\n";
        return 1;
    }

    echo::RunConfig cfg;
    echo::make_preset_config("great_lakes_2km", cfg);
    std::string err;
    if (!echo::load_config_file(config_path, cfg, err)) {
        std::cerr << "[ECHO] Config parse error: " << err << "\n";
        return 1;
    }
    for (const auto& ov : overrides) {
        if (!echo::apply_config_override(cfg, ov, err)) {
            std::cerr << "[ECHO] Override error: " << err << "\n";
            return 1;
        }
    }

    std::vector<std::string> warnings;
    if (!echo::validate_config(cfg, warnings, err)) {
        std::cerr << "[ECHO] Config validation FAILED: " << err << "\n";
        return 1;
    }

    print_config_summary(cfg, warnings);
    std::cout << "\n[ECHO] Config OK.\n";
    return 0;
}


}  // namespace echo::cli

using echo::cli::print_usage;
using echo::cli::run_config_check;
using echo::cli::run_config_init;
using echo::cli::run_real_case;

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    int exit_code = 0;
    {
        std::cout << "====================================================================\n";
        std::cout << "  ECHO — Explicit Convection & Hydrodynamics Optimizer\n";
        std::cout << "====================================================================\n";
        std::cout << "Execution Space : " << echo::ExecSpace::name() << "\n";
        std::cout << "Concurrency     : " << echo::ExecSpace().concurrency() << "\n";
        std::cout << "FP64 HEVI Solver: "
#if defined(ECHO_USE_FP64_SOLVER) && (ECHO_USE_FP64_SOLVER == 1)
                  << "ON\n";
#else
                  << "OFF (Pure FP32)\n";
#endif
        std::cout << "BF16 Storage    : "
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
                  << "ON (2 B/cell P3 hydrometeors, km, rad_dth_dt & tendencies)\n";
#else
                  << "OFF (FP32)\n";
#endif
        std::cout << "CUDA Graph RK3  : "
#if defined(KOKKOS_ENABLE_CUDA) && defined(ECHO_USE_CUDA_GRAPH) && (ECHO_USE_CUDA_GRAPH == 1)
                  << "ON\n";
#else
                  << "OFF\n";
#endif
        std::cout << "NetCDF4 I/O     : "
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
                  << "ON\n";
#else
                  << "OFF\n";
#endif

        std::string mode = (argc > 1) ? argv[1] : "smoke";
        if (mode == "run") {
            exit_code = run_real_case(argc, argv);
        } else if (mode == "config-init") {
            exit_code = run_config_init(argc, argv);
        } else if (mode == "config-check") {
            exit_code = run_config_check(argc, argv);
        } else if (mode == "--help" || mode == "-h" || mode == "help") {
            print_usage();
        } else {
            // Display operational presets
            auto hh = echo::GridConfig::hrrr_hrdps_2km(1);
            echo::LambertConformalProjection hh_proj(hh.ref_lat, hh.ref_lon, hh.truelat1, hh.truelat2);
            double hh_sw_lat, hh_sw_lon, hh_sw_m, hh_sw_f;
            double hh_ne_lat, hh_ne_lon, hh_ne_m, hh_ne_f;
            hh_proj.xy_to_latlon(-0.5 * hh.nx * hh.dx, -0.5 * hh.ny * hh.dy, hh_sw_lat, hh_sw_lon, hh_sw_m, hh_sw_f);
            hh_proj.xy_to_latlon(+0.5 * hh.nx * hh.dx, +0.5 * hh.ny * hh.dy, hh_ne_lat, hh_ne_lon, hh_ne_m, hh_ne_f);
            echo::RunConfig hh_rcfg;
            echo::make_preset_config("hrrr_hrdps_2km", hh_rcfg);
            auto hh_est = echo::estimate_config_memory_mb(hh_rcfg);

            auto gl = echo::GridConfig::great_lakes_2km(16);
            echo::LambertConformalProjection proj(gl.ref_lat, gl.ref_lon, gl.truelat1, gl.truelat2);
            double sw_lat, sw_lon, sw_m, sw_f;
            double ne_lat, ne_lon, ne_m, ne_f;
            proj.xy_to_latlon(-0.5 * gl.nx * gl.dx, -0.5 * gl.ny * gl.dy, sw_lat, sw_lon, sw_m, sw_f);
            proj.xy_to_latlon(+0.5 * gl.nx * gl.dx, +0.5 * gl.ny * gl.dy, ne_lat, ne_lon, ne_m, ne_f);

            std::cout << "\nDefault Dycore  : ECHO FFSL (semi-implicit FFSL + Fused Chebyshev 3D SLEVE, dt=60 s)\n";
            std::cout << "Baseline Dycore : RK3-HEVI  (Wicker-Skamarock RK3 + WENO5-Z + HEVI, --dycore rk3_hevi)\n";
            std::cout << "\nOperational Presets (configs/*.toml | echo config-init --preset <name>):\n";
            std::cout << "  1. hrrr_hrdps_2km                : " << hh.nx << " x " << hh.ny << " x " << hh.nz
                      << " (dx=2 km, z_top=32 km, 491.5M cells, ~" << std::fixed << std::setprecision(1)
                      << hh_est.total_mb / 1024.0 << " GB VRAM, SW " << std::setprecision(2)
                      << hh_sw_lat << "N/" << hh_sw_lon << "E -> NE " << hh_ne_lat << "N/" << hh_ne_lon << "E)\n";
            std::cout << "  2. great_lakes_2km               : " << gl.nx << " x " << gl.ny << " x " << gl.nz
                      << " (dx=2 km, ECHO FFSL default, SW " << std::fixed << std::setprecision(2)
                      << sw_lat << "N/" << sw_lon << "E -> NE " << ne_lat << "N/" << ne_lon << "E)\n";
            auto na6 = echo::GridConfig::north_america_6to12km(1);
            std::cout << "  3. north_america_6to12km         : " << na6.nx << " x " << na6.ny << " x " << na6.nz
                      << " (6->12 km C^2 stretch, RK3-HEVI baseline)\n";
            auto na = echo::GridConfig::north_america_stretched_gl2km(16);
            std::cout << "  4. north_america_stretched_gl2km : " << na.nx << " x " << na.ny << " x " << na.nz
                      << " (2->7 km C^2 stretch, RK3-HEVI baseline)\n";

            if (mode == "smoke") {
                bool use_rk3 = false;
                for (int a = 2; a < argc; ++a) {
                    std::string flag = argv[a];
                    if (flag == "--rk3" || flag == "--rk3-hevi" || flag == "--rk3_hevi") {
                        use_rk3 = true;
                    } else if (flag == "--ffsl" || flag == "--gale") {
                        use_rk3 = false;
                    }
                }

                if (use_rk3) {
                    echo::GridConfig cfg;
                    cfg.nx = 64;
                    cfg.ny = 64;
                    cfg.nz = 40;
                    cfg.n_ens = 4;
                    cfg.dx = 2000.0;
                    cfg.dy = 2000.0;
                    cfg.z_top = 18000.0;

                    echo::Grid grid(cfg);
                    echo::ReferenceState ref(grid);
                    ref.init_constant_N(grid, 300.0, 0.01);

                    echo::ModelConfig mcfg;
                    mcfg.dycore = echo::DycoreType::RK3Hevi;
                    mcfg.dt = 10.0;
                    mcfg.n_acoustic = 6;
                    mcfg.enable_microphysics = true;
                    mcfg.enable_p3_ice = true;

                    echo::State state(cfg);
                    state.init_moisture_from_ref(ref);
                    echo::Dycore dycore(grid, ref, mcfg);

                    std::cout << "\nRunning 4-member RK3-HEVI reference smoke test (" << cfg.nx << "x" << cfg.ny
                              << "x" << cfg.nz << ", state=" << std::setprecision(1)
                              << state.memory_mb() << " MB)...\n";

                    auto t0 = std::chrono::steady_clock::now();
                    dycore.advance(state, 10, mcfg.dt);
                    Kokkos::fence();
                    auto t1 = std::chrono::steady_clock::now();
                    double secs = std::chrono::duration<double>(t1 - t0).count();
                    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);

                    std::cout << "Completed 10 RK3-HEVI steps in " << std::setprecision(3) << secs
                              << " s | max|w|=" << std::scientific << diag.max_abs_w << " m/s\n";
                } else {
                    echo::GridConfig cfg;
                    cfg.nx = 32;
                    cfg.ny = 32;
                    cfg.nz = 32;
                    cfg.n_ens = 4;
                    cfg.dx = 2000.0;
                    cfg.dy = 2000.0;
                    cfg.z_top = 20000.0;

                    echo::Grid grid(cfg);
                    echo::ReferenceState ref(grid);
                    ref.init_constant_N(grid, 300.0, 0.01);

                    echo::ModelConfig mcfg;
                    mcfg.dycore = echo::DycoreType::FFSL;
                    mcfg.dt = 60.0;
                    mcfg.enable_microphysics = true;
                    mcfg.enable_p3_ice = true;
                    mcfg.ffsl.n_fast_modes = 10;

                    echo::State state(cfg);
                    state.init_moisture_from_ref(ref);
                    echo::ffsl::Ffsl3DDycore dycore(grid, ref, mcfg, mcfg.ffsl);
                    dycore.import_from_state(state);

                    std::cout << "\nRunning 4-member ECHO FFSL smoke test (" << cfg.nx << "x" << cfg.ny
                              << "x" << cfg.nz << ", dt=60 s, state=" << std::setprecision(1)
                              << state.memory_mb() << " MB)...\n";

                    auto t0 = std::chrono::steady_clock::now();
                    dycore.advance(state, 4, mcfg.dt);
                    Kokkos::fence();
                    auto t1 = std::chrono::steady_clock::now();
                    double secs = std::chrono::duration<double>(t1 - t0).count();
                    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
                    const auto& gst = dycore.last_stats();

                    std::cout << "Completed 4 ECHO FFSL steps (240 s) in " << std::setprecision(3) << secs
                              << " s | max|w|=" << std::scientific << diag.max_abs_w
                              << " m/s | helm_res=" << gst.helm_rel_res
                              << " | dry_mass_drift=" << gst.dry_mass_rel_drift << "\n";
                }
            }
        }
    }
    Kokkos::finalize();
    return exit_code;
}
