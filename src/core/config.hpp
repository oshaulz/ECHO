#pragma once

#include "core/types.hpp"

#include <string>
#include <vector>

namespace echo {

// Plain runtime settings for LETKF + IAU assimilation (mirrors echo::da::LETKFConfig without heavy includes)
struct LETKFRunSettings {
    bool enabled = true;
    int iau_steps = 10;
    double horiz_loc_m = 40000.0;
    double vert_loc_m = 3000.0;
    double mult_inflation = 1.05;
    bool adaptive_inflation = true;
    double rtps_alpha = 0.70;
    bool mask_aware_surface = true;
    bool hydrostatic_rebalance = true;
    int weight_stride_xy = 1;
    int weight_stride_z = 1;
};

// Member 4D array export mode in CF-1.10 ForecastWriter (f32 + shuffle + deflate=1)
enum class MembersExportMode : int {
    None  = 0,  // Omit all 4D member_* arrays (PMM & 40 km NMEP still written when n_ens >= 2)
    Radar = 1,  // Export member_dbz_comp + member_precip_total only (~165 MB / 6h @ 640x512x16)
    All   = 2   // Export all 4 member_* arrays (t2m, wind10m, dbz_comp, precip_total)
};

// NetCDF-4 compression codec for CF-1.10 ForecastWriter
enum class ForecastCompression : int {
    None    = 0,  // Uncompressed chunked NetCDF-4 (fastest scratch I/O)
    Deflate = 1,  // Shuffle + zlib deflate level 1 (default; universal reader compatibility)
    Zstd    = 2   // Shuffle + Zstd level 1 (filter 32015, 4-8x faster; graceful fallback to deflate)
};

// Output variable profile for CF-1.10 ForecastWriter (IO-3: ~15 core vs ~56 full vs 6 subhourly vars)
enum class OutputProfile : int {
    Full      = 0,  // All ~56 operational diagnostic & severe/winter hazard variables (default)
    Core      = 1,  // Lean ~15 core forecast variables (~3.5x smaller NetCDF-4)
    Subhourly = 2   // High-frequency 6-var 2D stream (refl, t2m, q2m, p_sfc, pwat, gust_10m)
};

// Plain runtime settings for Stochastically Perturbed Parameterizations (W4.2 SPP)
struct SPPRunSettings {
    bool enabled = false;
    double tau_s = 3600.0;
    double sigma_r_skin = 0.25;
    double sigma_z0 = 0.25;
    double sigma_edmf_ent = 0.22;
    double sigma_p3_rime = 0.28;
    double sigma_p3_auto = 0.30;
    double log_cap = 0.336472;
};

// Plain runtime I/O & forecast horizon settings
struct IORunSettings {
    std::string init_path;
    std::string lbc_path;
    std::string obs_path;
    std::string mrms_goes_path;
    std::string fused_radar_path;
    std::string restart_in_path;
    std::string restart_out_path;
    std::string out_path = "echo_forecast.nc";
    std::string subhourly_out_path;  // Optional 15-min lean 2D NetCDF-4 output stream

    bool radar_nudge = false;
    bool save_members = true;
    MembersExportMode members_mode = MembersExportMode::All;
    ForecastCompression compress = ForecastCompression::Deflate;
    OutputProfile out_profile = OutputProfile::Full;
    int sync_interval = 4;  // nc_sync cadence in output frames (0 = sync only on close)
    double duration_s = 6.0 * 3600.0;
    double out_interval_s = 1800.0;
    double subhourly_interval_s = 900.0;  // Subhourly cadence [s] (default: 900 s = 15 min)
};

// Unified lightweight configuration for an ECHO forecast / cycling run
struct RunConfig {
    std::string preset = "great_lakes_2km";
    GridConfig grid = GridConfig::great_lakes_2km(16);
    ModelConfig model;
    LETKFRunSettings letkf;
    SPPRunSettings spp;
    IORunSettings io;
};

// Enum string helpers
const char* to_string(BoundaryType bc);
const char* to_string(DycoreType dy);
const char* to_string(MembersExportMode mode);
const char* to_string(ForecastCompression comp);
const char* to_string(OutputProfile prof);

// Create a ready-to-run configuration from a named preset:
//   "hrrr_hrdps_2km", "great_lakes_2km", "north_america_stretched_gl2km", "north_america_6to12km", "custom"
bool make_preset_config(const std::string& preset_name, RunConfig& out);

// Parse TOML-subset / INI text into RunConfig (preset is applied first, then explicit overrides).
// Returns false and populates err with line number on syntax or unknown-key errors.
bool load_config_string(const std::string& text, RunConfig& cfg, std::string& err);

// Load RunConfig from a .toml / .cfg file on disk.
bool load_config_file(const std::string& path, RunConfig& cfg, std::string& err);

// Apply a single CLI override of the form "section.key=value" (e.g. "ffsl.enable_hazards=true", "run.hours=12").
bool apply_config_override(RunConfig& cfg, const std::string& expr, std::string& err);

// Validate physical and numerical configuration invariants.
// Fatal misconfigurations return false with err; non-fatal advisories are appended to warnings.
bool validate_config(const RunConfig& cfg, std::vector<std::string>& warnings, std::string& err);

// Serialize RunConfig to a clean, commented TOML string (roundtrip-compatible with load_config_string).
std::string serialize_config_toml(const RunConfig& cfg);

// Write serialized TOML to disk.
bool write_config_file(const std::string& path, const RunConfig& cfg, std::string& err);

// Audited device VRAM estimate [MB] (State + Grid/Ref + Compact LBC + Dycore)
struct ConfigMemoryEstimate {
    double state_mb       = 0.0;
    double grid_ref_mb    = 0.0;
    double lbc_mb         = 0.0;
    double dycore_mb      = 0.0;
    double grid_state_mb  = 0.0;  // state_mb + grid_ref_mb + lbc_mb + dycore_mb
    double total_mb       = 0.0;
    double bytes_per_cell = 0.0;  // total bytes / (n_ens * nx * ny * nz)
};
ConfigMemoryEstimate estimate_config_memory_mb(const RunConfig& cfg);

}  // namespace echo
