#include "core/config.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void test_defaults_and_presets() {
    echo::ModelConfig default_mc;
    check(default_mc.dycore == echo::DycoreType::FFSL,
          "ModelConfig defaults to DycoreType::FFSL (ECHO semi-implicit FFSL)");

    echo::RunConfig hh;
    check(echo::make_preset_config("hrrr_hrdps_2km", hh), "make_preset hrrr_hrdps_2km");
    check(hh.model.dycore == echo::DycoreType::FFSL &&
              hh.grid.nx == 3200 && hh.grid.ny == 2560 && hh.grid.nz == 60 &&
              std::abs(hh.grid.dx - 2000.0) < 1e-6 &&
              std::abs(hh.grid.z_top - 32000.0) < 1e-6 &&
              std::abs(hh.model.dt - 60.0) < 1e-6 &&
              std::abs(hh.io.duration_s - 120.0 * 3600.0) < 1e-3,
          "hrrr_hrdps_2km preset matches 3200x2560x60 uniform 2 km, z_top=32 km, dt=60 s, 120 h");
    auto hh_mem = echo::estimate_config_memory_mb(hh);
    const double hh_gib = hh_mem.total_mb / 1024.0;
    check(hh_mem.grid_ref_mb < 300.0 && hh_mem.lbc_mb < 1500.0 &&
              hh_gib >= 45.0 && hh_gib <= 90.0 && hh_mem.bytes_per_cell > 90.0,
          "hrrr_hrdps_2km audited device VRAM estimate is honest (" + std::to_string(hh_gib) +
              " GiB, " + std::to_string(static_cast<int>(hh_mem.bytes_per_cell)) + " B/cell; grid+ref=" +
              std::to_string(hh_mem.grid_ref_mb) + " MiB, lbc=" + std::to_string(hh_mem.lbc_mb) + " MiB)");

    echo::RunConfig gl;
    check(echo::make_preset_config("great_lakes_2km", gl), "make_preset great_lakes_2km");
    check(gl.model.dycore == echo::DycoreType::FFSL && std::abs(gl.model.dt - 60.0) < 1e-6,
          "great_lakes_2km preset uses ECHO FFSL with dt=60 s");
    auto gl_mem = echo::estimate_config_memory_mb(gl);
    check(gl_mem.total_mb == gl_mem.grid_state_mb && gl_mem.total_mb > 0.0,
          "great_lakes_2km memory estimate equals audited grid+state+dycore total");

    echo::RunConfig na;
    check(echo::make_preset_config("north_america_6to12km", na), "make_preset north_america_6to12km");
    check(na.model.dycore == echo::DycoreType::RK3Hevi, "north_america_6to12km uses RK3-HEVI reference dycore");
    check(na.grid.nx == 1320 && na.grid.ny == 1140 && na.grid.nz == 60,
          "North America preset dimensions match 1320x1140x60");
    check(std::abs(na.grid.dx - 6000.0) < 1e-6 && na.grid.enable_horiz_stretch &&
              std::abs(na.grid.outer_stretch_ratio - 2.0) < 1e-6,
          "North America preset uses 6->12 km C^2 stretching");
    check(std::abs(na.model.dt - 36.0) < 1e-6 && na.model.enable_spectral_nudging,
          "North America preset defaults to dt=36s + spectral nudging");
}

void test_parse_overrides_and_roundtrip() {
    const std::string toml = R"(
        # Sample North America config with comments & underscores
        [run]
        preset = "north_america_6to12km"
        n_ens = 8
        hours = 18.5
        out_interval_s = 1800

        [dynamics]
        dt = 30.0 # slightly tighter step
        enable_spectral_nudging = true
        spectral_nudge_wavelength_m = 2_500_000.0

        [letkf]
        iau_steps = 12
        horiz_loc_m = 45000.0
        weight_stride_xy = 4

        [io]
        init = "case/echo_init.nc"
        lbc = "case/gdps_lbc.nc"
        out = "case/forecast.nc"
        save_members = false
    )";

    echo::RunConfig cfg;
    std::string err;
    check(echo::load_config_string(toml, cfg, err), "Parse TOML string (" + err + ")");
    check(cfg.grid.nx == 1320 && cfg.grid.n_ens == 8, "Preset seeded + n_ens=8 override");
    check(std::abs(cfg.io.duration_s - 18.5 * 3600.0) < 1e-3, "run.hours parsed accurately");
    check(std::abs(cfg.model.dt - 30.0) < 1e-6, "dynamics.dt parsed with inline comment");
    check(std::abs(cfg.model.spectral_nudge_wavelength_m - 2500000.0) < 1e-3,
          "Numeric underscore literal parsed");
    check(cfg.letkf.iau_steps == 12 && cfg.letkf.weight_stride_xy == 4, "LETKF section parsed");
    check(cfg.io.init_path == "case/echo_init.nc" && !cfg.io.save_members, "IO section parsed");

    // Inline CLI overrides
    check(echo::apply_config_override(cfg, "dynamics.dt=24.0", err),
          "Inline override dynamics.dt=24.0");
    check(std::abs(cfg.model.dt - 24.0) < 1e-6,
          "Inline override updates dynamics.dt");

    check(echo::apply_config_override(cfg, "run.n_ens=4", err),
          "Inline override run.n_ens=4");
    check(cfg.grid.n_ens == 4,
          "Inline override updates run.n_ens");

    // Serialize -> parse roundtrip
    std::string serialized = echo::serialize_config_toml(cfg);
    echo::RunConfig cfg2;
    check(echo::load_config_string(serialized, cfg2, err),
          "Roundtrip re-parse serialized TOML (" + err + ")");
    check(cfg2.grid.nx == cfg.grid.nx && cfg2.grid.n_ens == cfg.grid.n_ens &&
              std::abs(cfg2.model.dt - cfg.model.dt) < 1e-6 &&
              std::abs(cfg2.model.spectral_nudge_wavelength_m - cfg.model.spectral_nudge_wavelength_m) < 1e-3 &&
              cfg2.letkf.iau_steps == cfg.letkf.iau_steps &&
              cfg2.io.out_path == cfg.io.out_path,
          "Serialized TOML roundtrips identically");

    std::vector<std::string> warnings;
    check(echo::validate_config(cfg2, warnings, err), "Validated roundtripped config (" + err + ")");

    // [ffsl] TOML parsing, alias support ("ffsl", "echo", "echo_ffsl", legacy "gale"/"echo_gale"), and full round-trip
    const std::string ffsl_toml = R"(
        [run]
        preset = "hrrr_hrdps_2km"
        n_ens = 2
        hours = 48.0

        [dynamics]
        dycore = "ffsl"
        dt = 45.0

        [ffsl]
        alpha_si = 0.58
        n_fast_modes = 16
        cheb_local_sweeps = 7
        cheb_outer_iters = 9
        cheb_lmin = 0.45
        cheb_lmax = 1.30
        tucker_eps = 1.5e-2
        rh_guard_thresh = 0.94
        duhamel_window_steps = 16
        duhamel_max_strain = 1.4
        enable_duhamel = true
        enable_qdeim = false
        enable_wet_p3_compaction = true
        enable_cuda_graphs = false
        enable_hazards = true
    )";
    echo::RunConfig fcfg;
    check(echo::load_config_string(ffsl_toml, fcfg, err), "Parse [ffsl] TOML (" + err + ")");
    check(fcfg.model.dycore == echo::DycoreType::FFSL &&
              std::abs(fcfg.model.ffsl.alpha_si - 0.58) < 1e-6 &&
              fcfg.model.ffsl.n_fast_modes == 16 &&
              fcfg.model.ffsl.cheb_local_sweeps == 7 &&
              fcfg.model.ffsl.cheb_outer_iters == 9 &&
              !fcfg.model.ffsl.enable_qdeim && !fcfg.model.ffsl.enable_cuda_graphs &&
              fcfg.model.ffsl.enable_hazards,
          "[ffsl] settings parsed accurately");
    check(echo::apply_config_override(fcfg, "dynamics.dycore=echo", err) &&
              fcfg.model.dycore == echo::DycoreType::FFSL,
          "dynamics.dycore='echo' alias maps to DycoreType::FFSL");
    std::string fser = echo::serialize_config_toml(fcfg);
    check(fser.find("[ffsl]") != std::string::npos && fser.find("dycore = \"ffsl\"") != std::string::npos,
          "Serialized TOML emits canonical [ffsl] section and dycore='ffsl'");
    echo::RunConfig fcfg2;
    check(echo::load_config_string(fser, fcfg2, err), "Roundtrip re-parse [ffsl] TOML (" + err + ")");
    check(fcfg2.model.dycore == echo::DycoreType::FFSL &&
              std::abs(fcfg2.model.ffsl.alpha_si - fcfg.model.ffsl.alpha_si) < 1e-6 &&
              fcfg2.model.ffsl.n_fast_modes == fcfg.model.ffsl.n_fast_modes &&
              fcfg2.model.ffsl.cheb_local_sweeps == fcfg.model.ffsl.cheb_local_sweeps &&
              fcfg2.model.ffsl.cheb_outer_iters == fcfg.model.ffsl.cheb_outer_iters &&
              fcfg2.model.ffsl.duhamel_window_steps == fcfg.model.ffsl.duhamel_window_steps &&
              fcfg2.model.ffsl.enable_qdeim == fcfg.model.ffsl.enable_qdeim &&
              fcfg2.model.ffsl.enable_hazards == fcfg.model.ffsl.enable_hazards,
          "[ffsl] TOML roundtrips identically");

    // Backwards-compatible legacy [gale] / dycore='gale' / --set gale.* alias support
    const std::string legacy_alias_toml = R"(
        [run]
        preset = "hrrr_hrdps_2km"
        n_ens = 2

        [dynamics]
        dycore = "echo_gale"

        [gale]
        alpha_si = 0.60
        n_fast_modes = 14
        enable_hazards = true
    )";
    echo::RunConfig lcfg;
    check(echo::load_config_string(legacy_alias_toml, lcfg, err) &&
              lcfg.model.dycore == echo::DycoreType::FFSL &&
              std::abs(lcfg.model.ffsl.alpha_si - 0.60) < 1e-6 &&
              lcfg.model.ffsl.n_fast_modes == 14 &&
              lcfg.model.ffsl.enable_hazards,
          "Legacy [gale] section and dycore='echo_gale' silently alias to [ffsl]/DycoreType::FFSL");
    check(echo::apply_config_override(lcfg, "dynamics.dycore=gale", err) &&
              echo::apply_config_override(lcfg, "gale.enable_hazards=false", err) &&
              lcfg.model.dycore == echo::DycoreType::FFSL && !lcfg.model.ffsl.enable_hazards,
          "Legacy dynamics.dycore='gale' and gale.* CLI overrides silently alias to ffsl");
}

void test_validation_and_error_reporting() {
    echo::RunConfig cfg;
    std::string err;
    std::vector<std::string> warnings;

    // Unknown key must fail with line number
    bool ok = echo::load_config_string("[dynamics]\nnonexistent_knob = 42\n", cfg, err);
    check(!ok && err.find("Line 2") != std::string::npos,
          "Unknown key fails fast with line number (" + err + ")");

    // Invalid dynamics.dt <= 0 must fail validation
    echo::make_preset_config("north_america_6to12km", cfg);
    cfg.model.dt = -5.0;
    check(!echo::validate_config(cfg, warnings, err),
          "Rejects non-positive dynamics.dt (" + err + ")");

    // Invalid ffsl.cheb_lmin >= ffsl.cheb_lmax must fail validation
    echo::make_preset_config("great_lakes_2km", cfg);
    cfg.model.ffsl.cheb_lmin = 1.5;
    cfg.model.ffsl.cheb_lmax = 1.2;
    check(!echo::validate_config(cfg, warnings, err),
          "Rejects ffsl.cheb_lmin >= ffsl.cheb_lmax (" + err + ")");

    // Advisory warning when stochastic physics enabled with n_ens=1
    echo::make_preset_config("great_lakes_2km", cfg);
    cfg.grid.n_ens = 1;
    cfg.model.enable_sppt = true;
    warnings.clear();
    check(echo::validate_config(cfg, warnings, err) && !warnings.empty(),
          "Emits advisory when stochastic physics enabled with n_ens=1");
}

void test_bundled_preset_files() {
    // Locate configs/ relative to current working directory or parent (CTest runs from build dir)
    std::vector<std::string> roots = {"configs", "../configs", "../../configs"};
    std::string cfg_dir;
    for (const auto& r : roots) {
        if (std::filesystem::exists(r + "/north_america_6km.toml")) {
            cfg_dir = r;
            break;
        }
    }
    check(!cfg_dir.empty(), "Located bundled configs/ directory");
    if (cfg_dir.empty()) return;

    const std::vector<std::pair<std::string, echo::DycoreType>> files = {
        {"hrrr_hrdps_2km.toml", echo::DycoreType::FFSL},
        {"hrrr_conus_2km.toml", echo::DycoreType::FFSL},
        {"ne_pacific_2km.toml", echo::DycoreType::FFSL},
        {"canada_severe_2km.toml", echo::DycoreType::FFSL},
        {"great_lakes_2km.toml", echo::DycoreType::FFSL},
        {"southern_plains_2km.toml", echo::DycoreType::FFSL},
        {"southern_ontario_2km_mig.toml", echo::DycoreType::FFSL},
        {"regional_1km.toml", echo::DycoreType::FFSL},
        {"north_america_6km.toml", echo::DycoreType::RK3Hevi},
    };
    for (const auto& [fname, expect_dycore] : files) {
        echo::RunConfig cfg;
        std::string err;
        std::vector<std::string> warnings;
        bool loaded = echo::load_config_file(cfg_dir + "/" + fname, cfg, err);
        bool valid = loaded && echo::validate_config(cfg, warnings, err);
        check(loaded && valid && cfg.model.dycore == expect_dycore,
              "Bundled config " + fname + " loads, validates, dycore=" +
                  echo::to_string(expect_dycore));
    }
}

}  // namespace

int main() {
    std::cout << "=== ECHO Lightweight Configuration System Unit Tests ===\n";
    test_defaults_and_presets();
    test_parse_overrides_and_roundtrip();
    test_validation_and_error_reporting();
    test_bundled_preset_files();

    if (g_failures == 0) {
        std::cout << "\nALL CONFIG UNIT TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\n" << g_failures << " CONFIG UNIT TEST(S) FAILED!\n";
    return 1;
}
