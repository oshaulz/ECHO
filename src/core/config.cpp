#include "core/config.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace echo {

namespace {

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Strip unquoted '#' comments
std::string strip_comment(const std::string& line) {
    bool in_single = false;
    bool in_double = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (c == '\'' && !in_double) {
            in_single = !in_single;
        } else if (c == '"' && !in_single) {
            in_double = !in_double;
        } else if (c == '#' && !in_single && !in_double) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(const std::string& raw) {
    std::string s = trim(raw);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') ||
                          (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

bool parse_bool(const std::string& raw, bool& out) {
    std::string v = to_lower(unquote(raw));
    if (v == "true" || v == "1" || v == "yes" || v == "on") {
        out = true;
        return true;
    }
    if (v == "false" || v == "0" || v == "no" || v == "off") {
        out = false;
        return true;
    }
    return false;
}

bool parse_int(const std::string& raw, int& out) {
    std::string v = unquote(raw);
    // Allow TOML numeric underscores (e.g. 250_000)
    v.erase(std::remove(v.begin(), v.end(), '_'), v.end());
    try {
        size_t pos = 0;
        long long val = std::stoll(v, &pos);
        if (pos != v.size()) return false;
        out = static_cast<int>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_u64(const std::string& raw, uint64_t& out) {
    std::string v = unquote(raw);
    v.erase(std::remove(v.begin(), v.end(), '_'), v.end());
    try {
        size_t pos = 0;
        unsigned long long val = std::stoull(v, &pos);
        if (pos != v.size()) return false;
        out = static_cast<uint64_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double(const std::string& raw, double& out) {
    std::string v = unquote(raw);
    v.erase(std::remove(v.begin(), v.end(), '_'), v.end());
    try {
        size_t pos = 0;
        double val = std::stod(v, &pos);
        if (pos != v.size() || !std::isfinite(val)) return false;
        out = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_boundary(const std::string& raw, BoundaryType& out) {
    std::string v = to_lower(unquote(raw));
    if (v == "periodic" || v == "0") {
        out = BoundaryType::Periodic;
        return true;
    }
    if (v == "open" || v == "1") {
        out = BoundaryType::Open;
        return true;
    }
    if (v == "davies" || v == "2") {
        out = BoundaryType::Davies;
        return true;
    }
    return false;
}

bool parse_pulse_mode(const std::string& raw, PulseMode& out) {
    std::string v = to_lower(unquote(raw));
    if (v == "off" || v == "none" || v == "0") {
        out = PulseMode::Off;
        return true;
    }
    if (v == "pulse" || v == "hardened_pulse" || v == "hardened" || v == "1") {
        out = PulseMode::HardenedPulse;
        return true;
    }
    if (v == "hybrid_amr" || v == "hybrid_amr_pulse_b" || v == "hybrid" || v == "2") {
        out = PulseMode::HybridAmrPulseB;
        return true;
    }
    return false;
}

bool parse_dycore_type(const std::string& raw, DycoreType& out) {
    std::string v = to_lower(unquote(raw));
    if (v == "rk3_hevi" || v == "rk3" || v == "hevi" || v == "0") {
        out = DycoreType::RK3Hevi;
        return true;
    }
    if (v == "gale" || v == "echo" || v == "echo_gale" || v == "echo-gale" || v == "1") {
        out = DycoreType::GALE;
        return true;
    }
    return false;
}

struct ParsedEntry {
    int line_no = 0;
    std::string section;
    std::string key;
    std::string value;
};

bool apply_entry(RunConfig& cfg, const std::string& section_in,
                 const std::string& key_in, const std::string& val_raw,
                 std::string& err) {
    const std::string sec = to_lower(section_in);
    const std::string key = to_lower(key_in);

    auto fail_val = [&](const char* expected) {
        err = "Invalid " + std::string(expected) + " value '" + val_raw + "' for " + sec + "." + key;
        return false;
    };

    if (sec.empty() || sec == "run") {
        if (key == "preset") {
            cfg.preset = to_lower(unquote(val_raw));
            return true;
        }
        if (key == "hours") {
            double h = 0.0;
            if (!parse_double(val_raw, h)) return fail_val("number");
            cfg.io.duration_s = h * 3600.0;
            return true;
        }
        if (key == "minutes") {
            double m = 0.0;
            if (!parse_double(val_raw, m)) return fail_val("number");
            cfg.io.duration_s = m * 60.0;
            return true;
        }
        if (key == "duration_s") {
            if (!parse_double(val_raw, cfg.io.duration_s)) return fail_val("number");
            return true;
        }
        if (key == "out_interval_s") {
            if (!parse_double(val_raw, cfg.io.out_interval_s)) return fail_val("number");
            return true;
        }
        if (key == "n_ens") {
            if (!parse_int(val_raw, cfg.grid.n_ens)) return fail_val("integer");
            return true;
        }
        if (key == "seed" || key == "rng_seed") {
            if (!parse_u64(val_raw, cfg.model.rng_seed)) return fail_val("unsigned integer");
            return true;
        }
    } else if (sec == "grid") {
        if (key == "nx")                  return parse_int(val_raw, cfg.grid.nx) || fail_val("integer");
        if (key == "ny")                  return parse_int(val_raw, cfg.grid.ny) || fail_val("integer");
        if (key == "nz")                  return parse_int(val_raw, cfg.grid.nz) || fail_val("integer");
        if (key == "ng")                  return parse_int(val_raw, cfg.grid.ng) || fail_val("integer");
        if (key == "n_ens")               return parse_int(val_raw, cfg.grid.n_ens) || fail_val("integer");
        if (key == "dx")                  return parse_double(val_raw, cfg.grid.dx) || fail_val("number");
        if (key == "dy")                  return parse_double(val_raw, cfg.grid.dy) || fail_val("number");
        if (key == "z_top")               return parse_double(val_raw, cfg.grid.z_top) || fail_val("number");
        if (key == "dz_stretch")          return parse_double(val_raw, cfg.grid.dz_stretch) || fail_val("number");
        if (key == "enable_horiz_stretch") return parse_bool(val_raw, cfg.grid.enable_horiz_stretch) || fail_val("bool");
        if (key == "core_frac_x")         return parse_double(val_raw, cfg.grid.core_frac_x) || fail_val("number");
        if (key == "core_frac_y")         return parse_double(val_raw, cfg.grid.core_frac_y) || fail_val("number");
        if (key == "outer_stretch_ratio") return parse_double(val_raw, cfg.grid.outer_stretch_ratio) || fail_val("number");
        if (key == "sleve_s1")            return parse_double(val_raw, cfg.grid.sleve_s1) || fail_val("number");
        if (key == "sleve_s2")            return parse_double(val_raw, cfg.grid.sleve_s2) || fail_val("number");
        if (key == "bc_x")                return parse_boundary(val_raw, cfg.grid.bc_x) || fail_val("boundary (periodic|open|davies)");
        if (key == "bc_y")                return parse_boundary(val_raw, cfg.grid.bc_y) || fail_val("boundary (periodic|open|davies)");
        if (key == "enable_coriolis")     return parse_bool(val_raw, cfg.grid.enable_coriolis) || fail_val("bool");
        if (key == "enable_map_factors")  return parse_bool(val_raw, cfg.grid.enable_map_factors) || fail_val("bool");
        if (key == "ref_lat")             return parse_double(val_raw, cfg.grid.ref_lat) || fail_val("number");
        if (key == "ref_lon")             return parse_double(val_raw, cfg.grid.ref_lon) || fail_val("number");
        if (key == "truelat1")            return parse_double(val_raw, cfg.grid.truelat1) || fail_val("number");
        if (key == "truelat2")            return parse_double(val_raw, cfg.grid.truelat2) || fail_val("number");
    } else if (sec == "dynamics") {
        if (key == "dycore")                      return parse_dycore_type(val_raw, cfg.model.dycore) || fail_val("dycore (gale|rk3_hevi)");
        if (key == "dt")                          return parse_double(val_raw, cfg.model.dt) || fail_val("number");
        if (key == "n_acoustic")                  return parse_int(val_raw, cfg.model.n_acoustic) || fail_val("integer");
        if (key == "div_damp_alpha")              return parse_double(val_raw, cfg.model.div_damp_alpha) || fail_val("number");
        if (key == "hevi_beta")                   return parse_double(val_raw, cfg.model.hevi_beta) || fail_val("number");
        if (key == "rayleigh_depth")              return parse_double(val_raw, cfg.model.rayleigh_depth) || fail_val("number");
        if (key == "rayleigh_tau")                return parse_double(val_raw, cfg.model.rayleigh_tau) || fail_val("number");
        if (key == "davies_width")                return parse_int(val_raw, cfg.model.davies_width) || fail_val("integer");
        if (key == "davies_tau")                  return parse_double(val_raw, cfg.model.davies_tau) || fail_val("number");
        if (key == "enable_spectral_nudging")     return parse_bool(val_raw, cfg.model.enable_spectral_nudging) || fail_val("bool");
        if (key == "spectral_nudge_wavelength_m") return parse_double(val_raw, cfg.model.spectral_nudge_wavelength_m) || fail_val("number");
        if (key == "spectral_nudge_tau" || key == "spec_nudge_tau_s") {
            double v = 0.0;
            if (!parse_double(val_raw, v)) return fail_val("number");
            cfg.model.spectral_nudge_tau = v;
            cfg.model.spec_nudge_tau_s   = static_cast<Real>(v);
            return true;
        }
        if (key == "spec_nudge_ens_mean_only")    return parse_bool(val_raw, cfg.model.spec_nudge_ens_mean_only) || fail_val("bool");
        if (key == "spec_nudge_per_member_lbc") {
            bool pm = false;
            if (!parse_bool(val_raw, pm)) return fail_val("bool");
            cfg.model.spec_nudge_ens_mean_only = !pm;
            return true;
        }
    } else if (sec == "gale") {
        auto& g = cfg.model.gale;
        if (key == "alpha_si")                 return parse_double(val_raw, g.alpha_si) || fail_val("number");
        if (key == "n_fast_modes")             return parse_int(val_raw, g.n_fast_modes) || fail_val("integer");
        if (key == "cheb_local_sweeps")        return parse_int(val_raw, g.cheb_local_sweeps) || fail_val("integer");
        if (key == "cheb_outer_iters")         return parse_int(val_raw, g.cheb_outer_iters) || fail_val("integer");
        if (key == "cheb_lmin")                return parse_double(val_raw, g.cheb_lmin) || fail_val("number");
        if (key == "cheb_lmax")                return parse_double(val_raw, g.cheb_lmax) || fail_val("number");
        if (key == "tucker_eps")               return parse_double(val_raw, g.tucker_eps) || fail_val("number");
        if (key == "rh_guard_thresh")          return parse_double(val_raw, g.rh_guard_thresh) || fail_val("number");
        if (key == "duhamel_window_steps")     return parse_int(val_raw, g.duhamel_window_steps) || fail_val("integer");
        if (key == "duhamel_max_strain")       return parse_double(val_raw, g.duhamel_max_strain) || fail_val("number");
        if (key == "enable_duhamel")           return parse_bool(val_raw, g.enable_duhamel) || fail_val("bool");
        if (key == "enable_qdeim")             return parse_bool(val_raw, g.enable_qdeim) || fail_val("bool");
        if (key == "enable_wet_p3_compaction") return parse_bool(val_raw, g.enable_wet_p3_compaction) || fail_val("bool");
        if (key == "enable_cuda_graphs")       return parse_bool(val_raw, g.enable_cuda_graphs) || fail_val("bool");
        if (key == "enable_hazards")           return parse_bool(val_raw, g.enable_hazards) || fail_val("bool");
        if (key == "enable_ab2_traj")          return parse_bool(val_raw, g.enable_ab2_traj) || fail_val("bool");
        if (key == "ab2_max_vram_gib")         return parse_double(val_raw, g.ab2_max_vram_gib) || fail_val("number");
    } else if (sec == "physics") {
        if (key == "enable_turbulence")   return parse_bool(val_raw, cfg.model.enable_turbulence) || fail_val("bool");
        if (key == "smag_cs")             return parse_double(val_raw, cfg.model.smag_cs) || fail_val("number");
        if (key == "prandtl_t")           return parse_double(val_raw, cfg.model.prandtl_t) || fail_val("number");
        if (key == "k_min")               return parse_double(val_raw, cfg.model.k_min) || fail_val("number");
        if (key == "enable_pbl_tke")      return parse_bool(val_raw, cfg.model.enable_pbl_tke) || fail_val("bool");
        if (key == "enable_surface")      return parse_bool(val_raw, cfg.model.enable_surface) || fail_val("bool");
        if (key == "enable_surface_v5")   return parse_bool(val_raw, cfg.model.enable_surface_v5) || fail_val("bool");
        if (key == "enable_radiation")    return parse_bool(val_raw, cfg.model.enable_radiation) || fail_val("bool");
        if (key == "rad_dt")              return parse_double(val_raw, cfg.model.rad_dt) || fail_val("number");
        if (key == "start_day_of_year")   return parse_int(val_raw, cfg.model.start_day_of_year) || fail_val("integer");
        if (key == "start_utc_seconds")   return parse_double(val_raw, cfg.model.start_utc_seconds) || fail_val("number");
        if (key == "enable_microphysics") return parse_bool(val_raw, cfg.model.enable_microphysics) || fail_val("bool");
        if (key == "enable_p3_ice")       return parse_bool(val_raw, cfg.model.enable_p3_ice) || fail_val("bool");
        if (key == "enable_p3_2cat_ice")  return parse_bool(val_raw, cfg.model.enable_p3_2cat_ice) || fail_val("bool");
        if (key == "enable_p3_3mom_ice")  return parse_bool(val_raw, cfg.model.enable_p3_3mom_ice) || fail_val("bool");
        if (key == "p3_nc0")              return parse_double(val_raw, cfg.model.p3_nc0) || fail_val("number");
        if (key == "enable_smoke_tracer" || key == "enable_smoke_aod") return parse_bool(val_raw, cfg.model.enable_smoke_tracer) || fail_val("bool");
        if (key == "smoke_rad_feedback" || key == "enable_smoke_rad")  return parse_bool(val_raw, cfg.model.smoke_rad_feedback) || fail_val("bool");
        if (key == "smoke_ccn_feedback" || key == "enable_smoke_ccn")  return parse_bool(val_raw, cfg.model.smoke_ccn_feedback) || fail_val("bool");
    } else if (sec == "pulse") {
        auto& p = cfg.model.pulse;
        if (key == "enabled") {
            if (!parse_bool(val_raw, p.enabled)) return fail_val("bool");
            if (p.enabled && p.mode == PulseMode::Off) p.mode = PulseMode::HardenedPulse;
            if (!p.enabled) p.mode = PulseMode::Off;
            return true;
        }
        if (key == "mode") {
            if (!parse_pulse_mode(val_raw, p.mode)) {
                return fail_val("pulse mode (off|pulse|hybrid_amr)");
            }
            p.enabled = (p.mode != PulseMode::Off);
            if (p.mode == PulseMode::HybridAmrPulseB) {
                p.enable_plumes = false;
                p.enable_super_particles = true;
            }
            return true;
        }
        if (key == "enable_plumes")              return parse_bool(val_raw, p.enable_plumes) || fail_val("bool");
        if (key == "enable_super_particles")     return parse_bool(val_raw, p.enable_super_particles) || fail_val("bool");
        if (key == "enable_surface_swath_2km")   return parse_bool(val_raw, p.enable_surface_swath_2km) || fail_val("bool");
        if (key == "enable_lake_fetch_plumes")   return parse_bool(val_raw, p.enable_lake_fetch_plumes) || fail_val("bool");
        if (key == "enable_cold_pool_wake")      return parse_bool(val_raw, p.enable_cold_pool_wake) || fail_val("bool");
        if (key == "enable_dynamic_suction")     return parse_bool(val_raw, p.enable_dynamic_suction) || fail_val("bool");
        if (key == "enable_plume_merging")       return parse_bool(val_raw, p.enable_plume_merging) || fail_val("bool");
        if (key == "enable_anvil_radiation")     return parse_bool(val_raw, p.enable_anvil_radiation) || fail_val("bool");
        if (key == "enable_post_da_sync")        return parse_bool(val_raw, p.enable_post_da_sync) || fail_val("bool");
        if (key == "sub_dt")                     return parse_double(val_raw, p.sub_dt) || fail_val("number");
        if (key == "plumes_per_member")          return parse_int(val_raw, p.plumes_per_member) || fail_val("integer");
        if (key == "super_particles_per_member") return parse_int(val_raw, p.super_particles_per_member) || fail_val("integer");
        if (key == "overflow_merge_frac")        return parse_double(val_raw, p.overflow_merge_frac) || fail_val("number");
        if (key == "sort_interval_steps")        return parse_int(val_raw, p.sort_interval_steps) || fail_val("integer");
        if (key == "spatial_hash_dx_m")          return parse_double(val_raw, p.spatial_hash_dx_m) || fail_val("number");
        if (key == "spatial_hash_dz_m")          return parse_double(val_raw, p.spatial_hash_dz_m) || fail_val("number");
        if (key == "entrainment_coeff")          return parse_double(val_raw, p.entrainment_coeff) || fail_val("number");
        if (key == "virtual_mass_gamma")         return parse_double(val_raw, p.virtual_mass_gamma) || fail_val("number");
        if (key == "drag_coeff")                 return parse_double(val_raw, p.drag_coeff) || fail_val("number");
        if (key == "dx_explicit_m")              return parse_double(val_raw, p.dx_explicit_m) || fail_val("number");
        if (key == "dx_param_m")                 return parse_double(val_raw, p.dx_param_m) || fail_val("number");
        if (key == "stochastic_spawn")           return parse_bool(val_raw, p.stochastic_spawn) || fail_val("bool");
    } else if (sec == "ensemble") {
        if (key == "enable_sppt")        return parse_bool(val_raw, cfg.model.enable_sppt) || fail_val("bool");
        if (key == "sppt_stddev")        return parse_double(val_raw, cfg.model.sppt_stddev) || fail_val("number");
        if (key == "sppt_tau")           return parse_double(val_raw, cfg.model.sppt_tau) || fail_val("number");
        if (key == "enable_skeb")        return parse_bool(val_raw, cfg.model.enable_skeb) || fail_val("bool");
        if (key == "skeb_amp")           return parse_double(val_raw, cfg.model.skeb_amp) || fail_val("number");
        if (key == "enable_spp") {
            if (!parse_bool(val_raw, cfg.spp.enabled)) return fail_val("bool");
            cfg.model.enable_spp = cfg.spp.enabled;
            return true;
        }
        if (key == "spp_tau")            return parse_double(val_raw, cfg.spp.tau_s) || fail_val("number");
        if (key == "spp_sigma_r_skin")   return parse_double(val_raw, cfg.spp.sigma_r_skin) || fail_val("number");
        if (key == "spp_sigma_z0")       return parse_double(val_raw, cfg.spp.sigma_z0) || fail_val("number");
        if (key == "spp_sigma_edmf_ent") return parse_double(val_raw, cfg.spp.sigma_edmf_ent) || fail_val("number");
        if (key == "spp_sigma_p3_rime")  return parse_double(val_raw, cfg.spp.sigma_p3_rime) || fail_val("number");
        if (key == "spp_sigma_p3_auto")  return parse_double(val_raw, cfg.spp.sigma_p3_auto) || fail_val("number");
        if (key == "spp_log_cap")        return parse_double(val_raw, cfg.spp.log_cap) || fail_val("number");
        if (key == "rng_seed" || key == "seed") return parse_u64(val_raw, cfg.model.rng_seed) || fail_val("unsigned integer");
    } else if (sec == "letkf") {
        if (key == "enabled")               return parse_bool(val_raw, cfg.letkf.enabled) || fail_val("bool");
        if (key == "iau_steps")             return parse_int(val_raw, cfg.letkf.iau_steps) || fail_val("integer");
        if (key == "horiz_loc_m")           return parse_double(val_raw, cfg.letkf.horiz_loc_m) || fail_val("number");
        if (key == "vert_loc_m")            return parse_double(val_raw, cfg.letkf.vert_loc_m) || fail_val("number");
        if (key == "mult_inflation")        return parse_double(val_raw, cfg.letkf.mult_inflation) || fail_val("number");
        if (key == "adaptive_inflation")    return parse_bool(val_raw, cfg.letkf.adaptive_inflation) || fail_val("bool");
        if (key == "rtps_alpha")            return parse_double(val_raw, cfg.letkf.rtps_alpha) || fail_val("number");
        if (key == "mask_aware_surface")    return parse_bool(val_raw, cfg.letkf.mask_aware_surface) || fail_val("bool");
        if (key == "hydrostatic_rebalance") return parse_bool(val_raw, cfg.letkf.hydrostatic_rebalance) || fail_val("bool");
        if (key == "weight_stride_xy")      return parse_int(val_raw, cfg.letkf.weight_stride_xy) || fail_val("integer");
        if (key == "weight_stride_z")       return parse_int(val_raw, cfg.letkf.weight_stride_z) || fail_val("integer");
    } else if (sec == "io") {
        if (key == "init")           { cfg.io.init_path = unquote(val_raw); return true; }
        if (key == "lbc")            { cfg.io.lbc_path = unquote(val_raw); return true; }
        if (key == "obs")            { cfg.io.obs_path = unquote(val_raw); return true; }
        if (key == "mrms_goes")      { cfg.io.mrms_goes_path = unquote(val_raw); return true; }
        if (key == "fused_radar")    { cfg.io.fused_radar_path = unquote(val_raw); return true; }
        if (key == "restart_in")     { cfg.io.restart_in_path = unquote(val_raw); return true; }
        if (key == "restart_out")    { cfg.io.restart_out_path = unquote(val_raw); return true; }
        if (key == "out")            { cfg.io.out_path = unquote(val_raw); return true; }
        if (key == "radar_nudge")    return parse_bool(val_raw, cfg.io.radar_nudge) || fail_val("bool");
        if (key == "save_members") {
            bool sm = true;
            if (!parse_bool(val_raw, sm)) return fail_val("bool");
            cfg.io.save_members = sm;
            cfg.io.members_mode = sm ? MembersExportMode::All : MembersExportMode::None;
            return true;
        }
        if (key == "members_mode") {
            std::string mv = to_lower(unquote(val_raw));
            if (mv == "none" || mv == "off") {
                cfg.io.members_mode = MembersExportMode::None;
                cfg.io.save_members = false;
                return true;
            }
            if (mv == "radar") {
                cfg.io.members_mode = MembersExportMode::Radar;
                cfg.io.save_members = true;
                return true;
            }
            if (mv == "all") {
                cfg.io.members_mode = MembersExportMode::All;
                cfg.io.save_members = true;
                return true;
            }
            return fail_val("members_mode (none | radar | all)");
        }
        if (key == "compress") {
            std::string cv = to_lower(unquote(val_raw));
            if (cv == "none" || cv == "off") {
                cfg.io.compress = ForecastCompression::None;
                return true;
            }
            if (cv == "deflate" || cv == "zlib") {
                cfg.io.compress = ForecastCompression::Deflate;
                return true;
            }
            if (cv == "zstd" || cv == "zstandard") {
                cfg.io.compress = ForecastCompression::Zstd;
                return true;
            }
            return fail_val("compress (deflate | zstd | none)");
        }
        if (key == "out_profile") {
            std::string pv = to_lower(unquote(val_raw));
            if (pv == "full") {
                cfg.io.out_profile = OutputProfile::Full;
                return true;
            }
            if (pv == "core") {
                cfg.io.out_profile = OutputProfile::Core;
                return true;
            }
            return fail_val("out_profile (full | core)");
        }
        if (key == "sync_interval") {
            int si = 4;
            if (!parse_int(val_raw, si) || si < 0) return fail_val("non-negative integer sync_interval");
            cfg.io.sync_interval = si;
            return true;
        }
    }

    err = "Unknown config key: " + (sec.empty() ? key : (sec + "." + key));
    return false;
}

}  // namespace

const char* to_string(BoundaryType bc) {
    switch (bc) {
        case BoundaryType::Periodic: return "periodic";
        case BoundaryType::Open:     return "open";
        case BoundaryType::Davies:   return "davies";
    }
    return "periodic";
}

const char* to_string(PulseMode mode) {
    switch (mode) {
        case PulseMode::Off:             return "off";
        case PulseMode::HardenedPulse:   return "pulse";
        case PulseMode::HybridAmrPulseB: return "hybrid_amr";
    }
    return "off";
}

const char* to_string(DycoreType dy) {
    switch (dy) {
        case DycoreType::RK3Hevi: return "rk3_hevi";
        case DycoreType::GALE:    return "gale";
    }
    return "gale";
}

const char* to_string(MembersExportMode mode) {
    switch (mode) {
        case MembersExportMode::None:  return "none";
        case MembersExportMode::Radar: return "radar";
        case MembersExportMode::All:   return "all";
    }
    return "all";
}

const char* to_string(ForecastCompression comp) {
    switch (comp) {
        case ForecastCompression::None:    return "none";
        case ForecastCompression::Deflate: return "deflate";
        case ForecastCompression::Zstd:    return "zstd";
    }
    return "deflate";
}

const char* to_string(OutputProfile prof) {
    switch (prof) {
        case OutputProfile::Full: return "full";
        case OutputProfile::Core: return "core";
    }
    return "full";
}

bool make_preset_config(const std::string& preset_name, RunConfig& out, bool enable_pulse) {
    const std::string name = to_lower(trim(preset_name));
    out = RunConfig{};
    out.preset = name;

    // Default operational physics suite enabled for all named run presets
    out.model.enable_turbulence = true;
    out.model.enable_pbl_tke = true;
    out.model.enable_surface = true;
    out.model.enable_radiation = true;
    out.model.rad_dt = 300.0;
    out.model.enable_microphysics = true;
    out.model.enable_p3_ice = true;

    if (name == "hrrr_hrdps_2km") {
        out.grid = GridConfig::hrrr_hrdps_2km(1);
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.rayleigh_depth = 6000.0;
        out.model.rayleigh_tau = 300.0;
        out.model.enable_spectral_nudging = true;
        out.model.spectral_nudge_wavelength_m = 2000000.0;
        out.model.spectral_nudge_tau = 3600.0;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 120.0 * 3600.0;
        out.io.out_interval_s = 3600.0;
        out.io.save_members = false;
        out.io.members_mode = MembersExportMode::None;
    } else if (name == "hrrr_conus_2km") {
        out.grid = GridConfig::hrrr_conus_2km(1);
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.rayleigh_depth = 6000.0;
        out.model.rayleigh_tau = 300.0;
        out.model.enable_spectral_nudging = true;
        out.model.spectral_nudge_wavelength_m = 2000000.0;
        out.model.spectral_nudge_tau = 3600.0;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 48.0 * 3600.0;
        out.io.out_interval_s = 3600.0;
        out.io.save_members = false;
        out.io.members_mode = MembersExportMode::None;
    } else if (name == "canada_severe_2km") {
        out.grid = GridConfig::canada_severe_2km(1);
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.rayleigh_depth = 6000.0;
        out.model.rayleigh_tau = 300.0;
        out.model.enable_spectral_nudging = true;
        out.model.spectral_nudge_wavelength_m = 2000000.0;
        out.model.spectral_nudge_tau = 3600.0;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 36.0 * 3600.0;
        out.io.out_interval_s = 3600.0;
        out.io.save_members = false;
        out.io.members_mode = MembersExportMode::None;
    } else if (name == "ne_pacific_2km") {
        out.grid = GridConfig::ne_pacific_2km(1);
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.rayleigh_depth = 6000.0;
        out.model.rayleigh_tau = 300.0;
        out.model.enable_spectral_nudging = true;
        out.model.spectral_nudge_wavelength_m = 2000000.0;
        out.model.spectral_nudge_tau = 3600.0;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 72.0 * 3600.0;
        out.io.out_interval_s = 3600.0;
        out.io.save_members = false;
        out.io.members_mode = MembersExportMode::None;
    } else if (name == "great_lakes_2km") {
        out.grid = GridConfig::great_lakes_2km(16);
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.enable_sppt = true;
        out.model.enable_skeb = true;
    } else if (name == "north_america_stretched_gl2km") {
        out.grid = GridConfig::north_america_stretched_gl2km(16);
        out.model.dycore = DycoreType::RK3Hevi;
        out.model.dt = 10.0;
        out.model.n_acoustic = 6;
        out.model.enable_sppt = true;
        out.model.enable_skeb = true;
    } else if (name == "north_america_6to12km") {
        out.grid = GridConfig::north_america_6to12km(1);
        out.model.dycore = DycoreType::RK3Hevi;
        out.model.dt = 36.0;
        out.model.n_acoustic = 6;
        out.model.enable_spectral_nudging = true;
        out.model.spectral_nudge_wavelength_m = 2000000.0;
        out.model.spectral_nudge_tau = 3600.0;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 24.0 * 3600.0;
        out.io.out_interval_s = 3600.0;
    } else if (name == "regional_1km") {
        out.grid = GridConfig::great_lakes_2km(1);
        out.grid.nx = 640;
        out.grid.ny = 512;
        out.grid.nz = 60;
        out.grid.dx = 1000.0;
        out.grid.dy = 1000.0;
        out.grid.z_top = 32000.0;
        out.grid.dz_stretch = 1.8;
        out.grid.ref_lat = 35.5;
        out.grid.ref_lon = -95.0;
        out.grid.truelat1 = 30.0;
        out.grid.truelat2 = 42.0;
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 30.0;
        out.model.n_acoustic = 1;
        out.model.enable_sppt = false;
        out.model.enable_skeb = false;
        out.io.duration_s = 6.0 * 3600.0;
        out.io.out_interval_s = 900.0;
        out.io.out_profile = OutputProfile::Full;
    } else if (name == "southern_ontario_2km_mig") {
        out.grid = GridConfig::great_lakes_2km(10);
        out.grid.nx = 480;
        out.grid.ny = 360;
        out.grid.nz = 60;
        out.grid.dx = 2000.0;
        out.grid.dy = 2000.0;
        out.grid.z_top = 20000.0;
        out.grid.dz_stretch = 2.2;
        out.grid.ref_lat = 43.8;
        out.grid.ref_lon = -79.8;
        out.grid.truelat1 = 41.5;
        out.grid.truelat2 = 46.0;
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
        out.model.gale.ab2_max_vram_gib = 1.0;
        out.model.enable_p3_2cat_ice = false;
        out.model.enable_sppt = true;
        out.model.enable_skeb = true;
        out.model.enable_spp = true;
        out.spp.enabled = true;
        out.io.duration_s = 6.0 * 3600.0;
        out.io.out_interval_s = 900.0;
        out.io.members_mode = MembersExportMode::Radar;
        out.io.out_profile = OutputProfile::Core;
    } else if (name == "custom") {
        out.grid = GridConfig{};
        out.model.dycore = DycoreType::GALE;
        out.model.dt = 60.0;
        out.model.n_acoustic = 1;
    } else {
        return false;
    }

    // ECHO-PULSE is strictly optional (disabled unless requested)
    out.model.pulse = PulseConfig{};
    if (enable_pulse) {
        out.model.pulse.enabled = true;
        out.model.pulse.mode = PulseMode::HardenedPulse;
    }
    return true;
}

bool load_config_string(const std::string& text, RunConfig& cfg, std::string& err) {
    std::istringstream iss(text);
    std::string line;
    std::string cur_section;
    std::vector<ParsedEntry> entries;
    std::string detected_preset;
    int line_no = 0;

    while (std::getline(iss, line)) {
        ++line_no;
        std::string clean = trim(strip_comment(line));
        if (clean.empty()) continue;

        if (clean.front() == '[') {
            if (clean.back() != ']' || clean.size() < 3) {
                err = "Line " + std::to_string(line_no) + ": malformed section header '" + clean + "'";
                return false;
            }
            cur_section = to_lower(trim(clean.substr(1, clean.size() - 2)));
            continue;
        }

        size_t eq = clean.find('=');
        if (eq == std::string::npos) {
            err = "Line " + std::to_string(line_no) + ": expected 'key = value', got '" + clean + "'";
            return false;
        }

        std::string key = trim(clean.substr(0, eq));
        std::string val = trim(clean.substr(eq + 1));
        if (key.empty()) {
            err = "Line " + std::to_string(line_no) + ": empty key name";
            return false;
        }

        if ((cur_section.empty() || cur_section == "run") && to_lower(key) == "preset") {
            detected_preset = to_lower(unquote(val));
        }
        entries.push_back(ParsedEntry{line_no, cur_section, key, val});
    }

    // Pass 1: seed defaults from preset if provided in config
    if (!detected_preset.empty()) {
        if (!make_preset_config(detected_preset, cfg, false)) {
            err = "Unknown preset '" + detected_preset +
                  "' (valid: hrrr_hrdps_2km, hrrr_conus_2km, canada_severe_2km, ne_pacific_2km, great_lakes_2km, north_america_stretched_gl2km, north_america_6to12km, custom)";
            return false;
        }
    }

    // Pass 2: apply all key overrides in file order
    for (const auto& e : entries) {
        std::string entry_err;
        if (!apply_entry(cfg, e.section, e.key, e.value, entry_err)) {
            err = "Line " + std::to_string(e.line_no) + ": " + entry_err;
            return false;
        }
    }

    return true;
}

bool load_config_file(const std::string& path, RunConfig& cfg, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "Failed to open config file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return load_config_string(oss.str(), cfg, err);
}

bool apply_config_override(RunConfig& cfg, const std::string& expr, std::string& err) {
    size_t eq = expr.find('=');
    if (eq == std::string::npos) {
        err = "Invalid override '" + expr + "' (expected section.key=value)";
        return false;
    }
    std::string lhs = trim(expr.substr(0, eq));
    std::string val = trim(expr.substr(eq + 1));
    std::string sec;
    std::string key = lhs;
    size_t dot = lhs.find('.');
    if (dot != std::string::npos) {
        sec = trim(lhs.substr(0, dot));
        key = trim(lhs.substr(dot + 1));
    }

    if ((sec.empty() || to_lower(sec) == "run") && to_lower(key) == "preset") {
        std::string p = to_lower(unquote(val));
        if (!make_preset_config(p, cfg, cfg.model.pulse.enabled)) {
            err = "Unknown preset '" + p + "'";
            return false;
        }
        return true;
    }
    return apply_entry(cfg, sec, key, val, err);
}

bool validate_config(const RunConfig& cfg, std::vector<std::string>& warnings, std::string& err) {
    if (cfg.grid.nx <= 0 || cfg.grid.ny <= 0 || cfg.grid.nz <= 0) {
        err = "grid.nx, grid.ny, and grid.nz must all be > 0";
        return false;
    }
    if (cfg.grid.nz > 128) {
        err = "grid.nz must be <= 128 (column physics/diagnostics fixed stack limit)";
        return false;
    }
    if (cfg.grid.ng < 1) {
        err = "grid.ng must be >= 1 (3 recommended for WENO5-Z)";
        return false;
    }
    if (cfg.grid.n_ens < 1) {
        err = "grid.n_ens must be >= 1";
        return false;
    }
    if (cfg.grid.dx <= 0.0 || cfg.grid.dy <= 0.0 || cfg.grid.z_top <= 0.0) {
        err = "grid.dx, grid.dy, and grid.z_top must be > 0";
        return false;
    }
    if (cfg.grid.enable_horiz_stretch) {
        if (cfg.grid.core_frac_x <= 0.0 || cfg.grid.core_frac_x > 1.0 ||
            cfg.grid.core_frac_y <= 0.0 || cfg.grid.core_frac_y > 1.0) {
            err = "grid.core_frac_x and grid.core_frac_y must be in (0, 1]";
            return false;
        }
        if (cfg.grid.outer_stretch_ratio < 1.0) {
            err = "grid.outer_stretch_ratio must be >= 1.0";
            return false;
        }
    }
    if (cfg.model.dt <= 0.0) {
        err = "dynamics.dt must be > 0";
        return false;
    }
    if (cfg.model.n_acoustic < 1) {
        err = "dynamics.n_acoustic must be >= 1";
        return false;
    }
    if (cfg.model.davies_tau <= 0.0) {
        err = "dynamics.davies_tau must be > 0";
        return false;
    }
    if (cfg.model.enable_spectral_nudging &&
        (cfg.model.spectral_nudge_wavelength_m <= 0.0 || cfg.model.spectral_nudge_tau <= 0.0)) {
        err = "dynamics.spectral_nudge_wavelength_m and spectral_nudge_tau must be > 0 when enabled";
        return false;
    }
    if (cfg.io.duration_s < 0.0 || cfg.io.out_interval_s <= 0.0) {
        err = "run.duration_s must be >= 0 and run.out_interval_s must be > 0";
        return false;
    }
    if (cfg.letkf.iau_steps < 0 || cfg.letkf.horiz_loc_m <= 0.0 || cfg.letkf.vert_loc_m <= 0.0) {
        err = "letkf localization widths must be > 0 and iau_steps >= 0";
        return false;
    }
    if (cfg.letkf.weight_stride_xy < 1 || cfg.letkf.weight_stride_z < 1) {
        err = "letkf.weight_stride_xy and weight_stride_z must be >= 1";
        return false;
    }

    // ECHO-GALE dynamical core validation
    if (cfg.model.dycore == DycoreType::GALE) {
        const auto& g = cfg.model.gale;
        if (g.alpha_si < 0.5 || g.alpha_si > 1.0) {
            err = "gale.alpha_si must be in [0.5, 1.0]";
            return false;
        }
        if (g.n_fast_modes < 1 || g.n_fast_modes > cfg.grid.nz) {
            err = "gale.n_fast_modes must be in [1, grid.nz]";
            return false;
        }
        if (g.cheb_local_sweeps < 1 || g.cheb_outer_iters < 1) {
            err = "gale.cheb_local_sweeps and gale.cheb_outer_iters must be >= 1";
            return false;
        }
        if (g.cheb_lmin <= 0.0 || g.cheb_lmax <= g.cheb_lmin) {
            err = "gale.cheb_lmin must be > 0 and strictly less than gale.cheb_lmax";
            return false;
        }
        if (g.tucker_eps <= 0.0 || g.tucker_eps >= 1.0) {
            err = "gale.tucker_eps must be in (0, 1)";
            return false;
        }
        if (g.rh_guard_thresh <= 0.0 || g.rh_guard_thresh > 1.0) {
            err = "gale.rh_guard_thresh must be in (0, 1]";
            return false;
        }
        if (g.duhamel_window_steps < 1 || g.duhamel_max_strain <= 0.0) {
            err = "gale.duhamel_window_steps must be >= 1 and gale.duhamel_max_strain > 0";
            return false;
        }
        if (cfg.grid.enable_horiz_stretch) {
            warnings.push_back(
                "grid.enable_horiz_stretch is true with dycore='gale'; ECHO-GALE operates on uniform LCC grids.");
        }
    }

    // Optional ECHO-PULSE validation (strictly skipped when disabled)
    const auto& p = cfg.model.pulse;
    if (p.enabled) {
        if (p.mode == PulseMode::Off) {
            err = "pulse.enabled is true but pulse.mode is 'off' (use 'pulse' or 'hybrid_amr')";
            return false;
        }
        if (p.sub_dt <= 0.0 || p.sub_dt > cfg.model.dt) {
            err = "pulse.sub_dt must satisfy 0 < pulse.sub_dt <= dynamics.dt";
            return false;
        }
        if (p.plumes_per_member < 0 || p.super_particles_per_member < 0) {
            err = "pulse pool capacities per member must be >= 0";
            return false;
        }
        if (p.overflow_merge_frac <= 0.1 || p.overflow_merge_frac > 1.0) {
            err = "pulse.overflow_merge_frac must be in (0.1, 1.0]";
            return false;
        }
        if (p.sort_interval_steps < 1) {
            err = "pulse.sort_interval_steps must be >= 1";
            return false;
        }
        if (p.spatial_hash_dx_m <= 0.0 || p.spatial_hash_dz_m <= 0.0) {
            err = "pulse.spatial_hash_dx_m and spatial_hash_dz_m must be > 0";
            return false;
        }
        if (p.dx_explicit_m <= 0.0 || p.dx_explicit_m >= p.dx_param_m) {
            err = "pulse.dx_explicit_m must be > 0 and strictly less than pulse.dx_param_m";
            return false;
        }
        if (p.entrainment_coeff < 0.0 || p.virtual_mass_gamma < 0.0 || p.drag_coeff < 0.0) {
            err = "pulse entrainment_coeff, virtual_mass_gamma, and drag_coeff must be >= 0";
            return false;
        }
        if (cfg.grid.dx <= 2000.0 && p.enable_plumes) {
            warnings.push_back(
                "pulse.enable_plumes is active on a <=2 km grid; Arakawa-Wu scale-awareness will "
                "heavily attenuate Species A plumes (consider mode='hybrid_amr' or Species B only).");
        }
        if (!cfg.model.enable_microphysics) {
            warnings.push_back(
                "pulse.enabled is true while physics.enable_microphysics is false; "
                "P3 background cloud/stratiform coupling will be inactive.");
        }
    }

    if (cfg.spp.enabled) {
        if (cfg.spp.tau_s <= 0.0 || cfg.spp.log_cap <= 0.0) {
            err = "ensemble.spp_tau and ensemble.spp_log_cap must be > 0 when enable_spp is true";
            return false;
        }
        if (cfg.spp.sigma_r_skin < 0.0 || cfg.spp.sigma_z0 < 0.0 ||
            cfg.spp.sigma_edmf_ent < 0.0 || cfg.spp.sigma_p3_rime < 0.0 ||
            cfg.spp.sigma_p3_auto < 0.0) {
            err = "ensemble.spp_sigma_* must be >= 0";
            return false;
        }
    }

    if (cfg.grid.n_ens == 1 && (cfg.model.enable_sppt || cfg.model.enable_skeb || cfg.spp.enabled)) {
        warnings.push_back(
            "ensemble.enable_sppt/skeb/spp enabled with n_ens=1 (stochastic physics is ignored for deterministic runs).");
    }

    return true;
}

std::string serialize_config_toml(const RunConfig& cfg) {
    std::ostringstream os;
    auto bstr = [](bool v) { return v ? "true" : "false"; };

    os << "# ECHO Lightweight Run Configuration (TOML-subset / INI)\n"
       << "# Load with: echo run --config <this_file.toml> [--set section.key=value ...]\n\n";

    os << "[run]\n"
       << "preset = \"" << cfg.preset << "\"\n"
       << "n_ens = " << cfg.grid.n_ens << "\n"
       << "hours = " << std::fixed << std::setprecision(2) << (cfg.io.duration_s / 3600.0) << "\n"
       << "out_interval_s = " << std::setprecision(1) << cfg.io.out_interval_s << "\n"
       << "rng_seed = " << cfg.model.rng_seed << "\n\n";

    os << "[grid]\n"
       << "nx = " << cfg.grid.nx << "\n"
       << "ny = " << cfg.grid.ny << "\n"
       << "nz = " << cfg.grid.nz << "\n"
       << "ng = " << cfg.grid.ng << "\n"
       << "dx = " << std::setprecision(1) << cfg.grid.dx << "\n"
       << "dy = " << std::setprecision(1) << cfg.grid.dy << "\n"
       << "z_top = " << std::setprecision(1) << cfg.grid.z_top << "\n"
       << "dz_stretch = " << std::setprecision(3) << cfg.grid.dz_stretch << "\n"
       << "enable_horiz_stretch = " << bstr(cfg.grid.enable_horiz_stretch) << "\n"
       << "core_frac_x = " << std::setprecision(3) << cfg.grid.core_frac_x << "\n"
       << "core_frac_y = " << std::setprecision(3) << cfg.grid.core_frac_y << "\n"
       << "outer_stretch_ratio = " << std::setprecision(3) << cfg.grid.outer_stretch_ratio << "\n"
       << "sleve_s1 = " << std::setprecision(1) << cfg.grid.sleve_s1 << "\n"
       << "sleve_s2 = " << std::setprecision(1) << cfg.grid.sleve_s2 << "\n"
       << "bc_x = \"" << to_string(cfg.grid.bc_x) << "\"\n"
       << "bc_y = \"" << to_string(cfg.grid.bc_y) << "\"\n"
       << "enable_coriolis = " << bstr(cfg.grid.enable_coriolis) << "\n"
       << "enable_map_factors = " << bstr(cfg.grid.enable_map_factors) << "\n"
       << "ref_lat = " << std::setprecision(4) << cfg.grid.ref_lat << "\n"
       << "ref_lon = " << std::setprecision(4) << cfg.grid.ref_lon << "\n"
       << "truelat1 = " << std::setprecision(4) << cfg.grid.truelat1 << "\n"
       << "truelat2 = " << std::setprecision(4) << cfg.grid.truelat2 << "\n\n";

    os << "[dynamics]\n"
       << "dycore = \"" << to_string(cfg.model.dycore) << "\"   # gale | rk3_hevi\n"
       << "dt = " << std::setprecision(2) << cfg.model.dt << "\n"
       << "n_acoustic = " << cfg.model.n_acoustic << "\n"
       << "div_damp_alpha = " << std::setprecision(4) << cfg.model.div_damp_alpha << "\n"
       << "hevi_beta = " << std::setprecision(4) << cfg.model.hevi_beta << "\n"
       << "rayleigh_depth = " << std::setprecision(1) << cfg.model.rayleigh_depth << "\n"
       << "rayleigh_tau = " << std::setprecision(1) << cfg.model.rayleigh_tau << "\n"
       << "davies_width = " << cfg.model.davies_width << "\n"
       << "davies_tau = " << std::setprecision(1) << cfg.model.davies_tau << "\n"
       << "enable_spectral_nudging = " << bstr(cfg.model.enable_spectral_nudging) << "\n"
       << "spectral_nudge_wavelength_m = " << std::setprecision(1) << cfg.model.spectral_nudge_wavelength_m << "\n"
       << "spectral_nudge_tau = " << std::setprecision(1) << cfg.model.spectral_nudge_tau << "\n\n";

    const auto& g = cfg.model.gale;
    os << "[gale]\n"
       << "alpha_si = " << std::setprecision(3) << g.alpha_si << "\n"
       << "n_fast_modes = " << g.n_fast_modes << "\n"
       << "cheb_local_sweeps = " << g.cheb_local_sweeps << "\n"
       << "cheb_outer_iters = " << g.cheb_outer_iters << "\n"
       << "cheb_lmin = " << std::setprecision(3) << g.cheb_lmin << "\n"
       << "cheb_lmax = " << std::setprecision(3) << g.cheb_lmax << "\n"
       << "tucker_eps = " << std::scientific << std::setprecision(3) << g.tucker_eps << "\n"
       << std::fixed
       << "rh_guard_thresh = " << std::setprecision(3) << g.rh_guard_thresh << "\n"
       << "duhamel_window_steps = " << g.duhamel_window_steps << "\n"
       << "duhamel_max_strain = " << std::setprecision(3) << g.duhamel_max_strain << "\n"
       << "enable_duhamel = " << bstr(g.enable_duhamel) << "\n"
       << "enable_qdeim = " << bstr(g.enable_qdeim) << "\n"
       << "enable_wet_p3_compaction = " << bstr(g.enable_wet_p3_compaction) << "\n"
       << "enable_cuda_graphs = " << bstr(g.enable_cuda_graphs) << "\n"
       << "enable_hazards = " << bstr(g.enable_hazards) << "\n"
       << "enable_ab2_traj = " << bstr(g.enable_ab2_traj) << "\n"
       << "ab2_max_vram_gib = " << std::setprecision(2) << g.ab2_max_vram_gib << "\n\n";

    os << "[physics]\n"
       << "enable_turbulence = " << bstr(cfg.model.enable_turbulence) << "\n"
       << "smag_cs = " << std::setprecision(4) << cfg.model.smag_cs << "\n"
       << "prandtl_t = " << std::setprecision(6) << cfg.model.prandtl_t << "\n"
       << "k_min = " << std::setprecision(4) << cfg.model.k_min << "\n"
       << "enable_pbl_tke = " << bstr(cfg.model.enable_pbl_tke) << "\n"
       << "enable_surface = " << bstr(cfg.model.enable_surface) << "\n"
       << "enable_radiation = " << bstr(cfg.model.enable_radiation) << "\n"
       << "rad_dt = " << std::setprecision(1) << cfg.model.rad_dt << "\n"
       << "enable_microphysics = " << bstr(cfg.model.enable_microphysics) << "\n"
       << "enable_p3_ice = " << bstr(cfg.model.enable_p3_ice) << "\n"
       << "enable_p3_2cat_ice = " << bstr(cfg.model.enable_p3_2cat_ice) << "\n"
       << "p3_nc0 = " << std::scientific << std::setprecision(3) << cfg.model.p3_nc0 << "\n\n"
       << std::fixed;

    const auto& p = cfg.model.pulse;
    os << "# Optional ECHO-PULSE meshless Lagrangian sub-grid engine (off by default)\n"
       << "[pulse]\n"
       << "enabled = " << bstr(p.enabled) << "\n"
       << "mode = \"" << to_string(p.mode) << "\"   # off | pulse | hybrid_amr\n"
       << "enable_plumes = " << bstr(p.enable_plumes) << "\n"
       << "enable_super_particles = " << bstr(p.enable_super_particles) << "\n"
       << "enable_surface_swath_2km = " << bstr(p.enable_surface_swath_2km) << "\n"
       << "enable_lake_fetch_plumes = " << bstr(p.enable_lake_fetch_plumes) << "\n"
       << "enable_cold_pool_wake = " << bstr(p.enable_cold_pool_wake) << "\n"
       << "enable_dynamic_suction = " << bstr(p.enable_dynamic_suction) << "\n"
       << "enable_plume_merging = " << bstr(p.enable_plume_merging) << "\n"
       << "enable_anvil_radiation = " << bstr(p.enable_anvil_radiation) << "\n"
       << "enable_post_da_sync = " << bstr(p.enable_post_da_sync) << "\n"
       << "sub_dt = " << std::setprecision(2) << p.sub_dt << "\n"
       << "plumes_per_member = " << p.plumes_per_member << "\n"
       << "super_particles_per_member = " << p.super_particles_per_member << "\n"
       << "overflow_merge_frac = " << std::setprecision(2) << p.overflow_merge_frac << "\n"
       << "sort_interval_steps = " << p.sort_interval_steps << "\n"
       << "spatial_hash_dx_m = " << std::setprecision(1) << p.spatial_hash_dx_m << "\n"
       << "spatial_hash_dz_m = " << std::setprecision(1) << p.spatial_hash_dz_m << "\n"
       << "entrainment_coeff = " << std::setprecision(3) << p.entrainment_coeff << "\n"
       << "virtual_mass_gamma = " << std::setprecision(3) << p.virtual_mass_gamma << "\n"
       << "drag_coeff = " << std::setprecision(3) << p.drag_coeff << "\n"
       << "dx_explicit_m = " << std::setprecision(1) << p.dx_explicit_m << "\n"
       << "dx_param_m = " << std::setprecision(1) << p.dx_param_m << "\n"
       << "stochastic_spawn = " << bstr(p.stochastic_spawn) << "\n\n";

    os << "[ensemble]\n"
       << "enable_sppt = " << bstr(cfg.model.enable_sppt) << "\n"
       << "sppt_stddev = " << std::setprecision(3) << cfg.model.sppt_stddev << "\n"
       << "sppt_tau = " << std::setprecision(1) << cfg.model.sppt_tau << "\n"
       << "enable_skeb = " << bstr(cfg.model.enable_skeb) << "\n"
       << "skeb_amp = " << std::setprecision(5) << cfg.model.skeb_amp << "\n"
       << "enable_spp = " << bstr(cfg.spp.enabled) << "\n"
       << "spp_tau = " << std::setprecision(1) << cfg.spp.tau_s << "\n"
       << "spp_sigma_r_skin = " << std::setprecision(3) << cfg.spp.sigma_r_skin << "\n"
       << "spp_sigma_z0 = " << std::setprecision(3) << cfg.spp.sigma_z0 << "\n"
       << "spp_sigma_edmf_ent = " << std::setprecision(3) << cfg.spp.sigma_edmf_ent << "\n"
       << "spp_sigma_p3_rime = " << std::setprecision(3) << cfg.spp.sigma_p3_rime << "\n"
       << "spp_sigma_p3_auto = " << std::setprecision(3) << cfg.spp.sigma_p3_auto << "\n"
       << "spp_log_cap = " << std::setprecision(6) << cfg.spp.log_cap << "\n\n";

    os << "[letkf]\n"
       << "enabled = " << bstr(cfg.letkf.enabled) << "\n"
       << "iau_steps = " << cfg.letkf.iau_steps << "\n"
       << "horiz_loc_m = " << std::setprecision(1) << cfg.letkf.horiz_loc_m << "\n"
       << "vert_loc_m = " << std::setprecision(1) << cfg.letkf.vert_loc_m << "\n"
       << "mult_inflation = " << std::setprecision(3) << cfg.letkf.mult_inflation << "\n"
       << "adaptive_inflation = " << bstr(cfg.letkf.adaptive_inflation) << "\n"
       << "rtps_alpha = " << std::setprecision(3) << cfg.letkf.rtps_alpha << "\n"
       << "mask_aware_surface = " << bstr(cfg.letkf.mask_aware_surface) << "\n"
       << "hydrostatic_rebalance = " << bstr(cfg.letkf.hydrostatic_rebalance) << "\n"
       << "weight_stride_xy = " << cfg.letkf.weight_stride_xy << "\n"
       << "weight_stride_z = " << cfg.letkf.weight_stride_z << "\n\n";

    os << "[io]\n"
       << "init = \"" << cfg.io.init_path << "\"\n"
       << "lbc = \"" << cfg.io.lbc_path << "\"\n"
       << "obs = \"" << cfg.io.obs_path << "\"\n"
       << "mrms_goes = \"" << cfg.io.mrms_goes_path << "\"\n"
       << "fused_radar = \"" << cfg.io.fused_radar_path << "\"\n"
       << "restart_in = \"" << cfg.io.restart_in_path << "\"\n"
       << "restart_out = \"" << cfg.io.restart_out_path << "\"\n"
       << "out = \"" << cfg.io.out_path << "\"\n"
       << "radar_nudge = " << bstr(cfg.io.radar_nudge) << "\n"
       << "save_members = " << bstr(cfg.io.save_members) << "\n"
       << "members_mode = \"" << to_string(cfg.io.members_mode) << "\"\n"
       << "compress = \"" << to_string(cfg.io.compress) << "\"\n"
       << "out_profile = \"" << to_string(cfg.io.out_profile) << "\"\n"
       << "sync_interval = " << cfg.io.sync_interval << "\n";

    return os.str();
}

bool write_config_file(const std::string& path, const RunConfig& cfg, std::string& err) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        err = "Failed to open config file for writing: " + path;
        return false;
    }
    ofs << serialize_config_toml(cfg);
    if (!ofs.good()) {
        err = "Write error while saving config file: " + path;
        return false;
    }
    return true;
}

ConfigMemoryEstimate estimate_config_memory_mb(const RunConfig& cfg) {
    constexpr double bytes_per_mb = 1024.0 * 1024.0;
    constexpr double b_real = static_cast<double>(sizeof(Real));
    constexpr double b_stor = static_cast<double>(sizeof(StorageReal));
    constexpr double b_solv = static_cast<double>(sizeof(SolverReal));
    constexpr double b_f64  = static_cast<double>(sizeof(double));
    constexpr double b_f32  = static_cast<double>(sizeof(float));

    ConfigMemoryEstimate est;
    const double ne     = static_cast<double>(std::max(1, cfg.grid.n_ens));
    const double nx     = static_cast<double>(cfg.grid.nx);
    const double ny     = static_cast<double>(cfg.grid.ny);
    const double nz     = static_cast<double>(cfg.grid.nz);
    const double nx_t   = static_cast<double>(cfg.grid.nx_tot());
    const double ny_t   = static_cast<double>(cfg.grid.ny_tot());
    const double cols_1 = nx * ny;
    const double cols_t = nx_t * ny_t;
    const double c_int1 = cols_1 * nz;
    const double c_tot1 = cols_t * nz;

    // 1. State (7 FP32 4D fields: u,v,w,theta_p,pi_p,qv,tke + 10 StorageReal 4D fields:
    //    8 primary P3 hydrometeors + km + rad_dth_dt + optional 4 Cat-2 ice + SurfaceState + P3 active queues)
    const double n_stor_4d = 10.0 + ((cfg.model.enable_microphysics && cfg.model.enable_p3_2cat_ice) ? 4.0 : 0.0);
    const double state_4d_b =
        ne * (nz * ny_t * (nx_t + 1.0) + nz * (ny_t + 1.0) * nx_t + (nz + 1.0) * cols_t + 4.0 * c_tot1) * b_real +
        ne * n_stor_4d * c_tot1 * b_stor;
    const double sfc_b = (7.0 + ne * 27.0) * cols_t * b_real;
    const double p3_q_b = ne * cols_1 * static_cast<double>(sizeof(int) + sizeof(int64_t));
    const double state_b = state_4d_b + sfc_b + p3_q_b;

    // 2. Grid (7 2D arrays; 0 3D arrays via on-the-fly SLEVE functors) + ReferenceState (6x4097 1D tables)
    const double grid_ref_b =
        (7.0 * cols_t + 6.0 * 4097.0 + 16.0 * (nz + 1.0) + 7.0 * (nx_t + ny_t)) * b_real;

    // 3. Compact LBCState (5 fields) + LBCStreamer double-buffer (2x5 fields) when Davies BC is active
    double lbc_b = 0.0;
    if (cfg.grid.bc_x == BoundaryType::Davies || cfg.grid.bc_y == BoundaryType::Davies) {
        const int rim_w = cfg.grid.ng + std::max(cfg.model.davies_width + 6, 16);
        const int nrx   = std::min(rim_w, (cfg.grid.nx_tot() + 1) / 2);
        const int nry   = std::min(rim_w, (cfg.grid.ny_tot() + 1) / 2);
        const int nys   = std::max(2, (cfg.grid.ny + 15) / 16);
        const int nxs   = std::max(2, (cfg.grid.nx + 15) / 16);
        const double compact_cells =
            nz * (2.0 * ny_t * nrx + 2.0 * nry * nx_t + static_cast<double>(nys) * nxs);
        lbc_b = 15.0 * compact_cells * b_real;
    }

    // 4. Dycore + Solver device workspace
    double dycore_b = 0.0;
    if (cfg.model.dycore == DycoreType::GALE) {
        const int n_fast = std::max(1, std::min(cfg.grid.nz, cfg.model.gale.n_fast_modes));
        // Gale3DDycore: rho_dry_(FP64, per-member) + pre-physics snapshots (n_ens>1) + shared 1-member scratch (36 B/cell)
        const double gale_rho_b   = ne * c_int1 * b_f64;
        const double gale_pre_b   = (cfg.grid.n_ens > 1)
                                        ? (1.0 + (cfg.model.enable_microphysics ? 1.0 : 0.0)) * ne * c_tot1 * b_real
                                        : 0.0;
        const double gale_scr_b   = c_int1 * (5.0 * b_real + 2.0 * b_f64);
        // Gale3DHelmholtz (shared across members): 2 FP32 vertical metric arrays (wv, wv_g2; z_s/wm/wxf/wyf are 0-VRAM SLEVE functors!) + 3 FP32 outer Cheb scratch + FP32 2D MG
        const double helm_3d_b    = c_int1 * (2.0 * b_f32 + 3.0 * b_f32);
        const double helm_mg2d_b  = cols_1 * static_cast<double>(n_fast) * (8.0 / 3.0) * b_f32;
        double hazard_500m_b = 0.0;
        if (cfg.model.gale.enable_hazards) {
            const double nt_x = std::ceil(nx / 16.0);
            const double nt_y = std::ceil(ny / 16.0);
            hazard_500m_b = ne * nt_x * nt_y * 0.08 * 65536.0;
        }
        dycore_b = gale_rho_b + gale_pre_b + gale_scr_b + helm_3d_b + helm_mg2d_b + hazard_500m_b;
    } else {
        // RK3-HEVI DycoreWorkspace: per-member (6+3 Real + 6 StorageReal) + shared static HEVI LU (5 Real + 7 SolverReal)
        dycore_b = ne * c_tot1 * (9.0 * b_real + 6.0 * b_stor) + c_tot1 * (5.0 * b_real + 7.0 * b_solv);
    }

    est.state_mb      = state_b / bytes_per_mb;
    est.grid_ref_mb   = grid_ref_b / bytes_per_mb;
    est.lbc_mb        = lbc_b / bytes_per_mb;
    est.dycore_mb     = dycore_b / bytes_per_mb;
    est.grid_state_mb = est.state_mb + est.grid_ref_mb + est.lbc_mb + est.dycore_mb;

    if (cfg.model.pulse.enabled) {
        const auto& p = cfg.model.pulse;
        double pulse_bytes = 0.0;
        if (p.enable_plumes) {
            pulse_bytes += ne * p.plumes_per_member * 64.0;
        }
        if (p.enable_super_particles) {
            pulse_bytes += ne * p.super_particles_per_member * 48.0;
        }
        if (p.enable_surface_swath_2km) {
            double core_nx_2km = (nx * cfg.grid.core_frac_x * cfg.grid.dx) / 2000.0;
            double core_ny_2km = (ny * cfg.grid.core_frac_y * cfg.grid.dy) / 2000.0;
            if (!cfg.grid.enable_horiz_stretch) {
                core_nx_2km = (nx * cfg.grid.dx) / 2000.0;
                core_ny_2km = (ny * cfg.grid.dy) / 2000.0;
            }
            pulse_bytes += ne * core_nx_2km * core_ny_2km * 16.0;
        }
        est.pulse_pools_mb = pulse_bytes / bytes_per_mb;
    }

    est.total_mb = est.grid_state_mb + est.pulse_pools_mb;
    const double total_cells = ne * c_int1;
    est.bytes_per_cell = (total_cells > 0.0) ? ((est.total_mb * bytes_per_mb) / total_cells) : 0.0;
    return est;
}

}  // namespace echo
