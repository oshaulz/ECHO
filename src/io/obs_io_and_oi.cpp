#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "dynamics/boundary.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/surface/surface_column.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <vector>

namespace echo::io {

using namespace detail;

// ============================================================================
// Surface / Upper-Air Observation CSV Loader (SWOB-ML, Buoys, Sondes)
// ============================================================================
bool load_obs_csv(const std::string& path,
                  const Grid& grid,
                  std::vector<da::Observation>& obs_out,
                  int* n_holdout_skipped) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::cerr << "[ECHO IO] Failed to open obs CSV: " << path << "\n";
        return false;
    }

    const double lx = grid.cfg.nx * grid.cfg.dx;
    const double ly = grid.cfg.ny * grid.cfg.dy;
    int holdout_cnt = 0;

    struct ParsedObs {
        std::string station;
        double lon = 0.0;
        da::Observation ob;
        bool rotated = false;
    };
    std::vector<ParsedObs> parsed;

    std::string line;
    bool first_line = true;
    while (std::getline(in, line)) {
        std::string s = trim_copy(line);
        if (s.empty() || s[0] == '#') continue;

        std::vector<std::string> cols;
        std::stringstream ss(s);
        std::string item;
        while (std::getline(ss, item, ',')) cols.push_back(trim_copy(item));

        if (first_line) {
            first_line = false;
            if (!cols.empty() && lower_copy(cols[0]).find("station") != std::string::npos) {
                continue;  // Skip CSV header
            }
        }
        if (cols.size() < 8) continue;

        // Check optional holdout column (col 8) for blind station verification
        if (cols.size() >= 9 && (cols[8] == "1" || lower_copy(cols[8]) == "true")) {
            ++holdout_cnt;
            continue;
        }

        int otype = 0;
        if (!parse_obs_type(cols[4], otype)) continue;

        try {
            double lat = std::stod(cols[1]);
            double lon = std::stod(cols[2]);
            double z_m = std::stod(cols[3]);
            double val = std::stod(cols[5]);
            double err = std::stod(cols[6]);
            double lmk = std::stod(cols[7]);

            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            double x_m = xc + 0.5 * lx;
            double y_m = yc + 0.5 * ly;

            if (x_m < 0.0 || x_m > lx || y_m < 0.0 || y_m > ly) continue;

            da::Observation ob;
            ob.x_m = static_cast<Real>(x_m);
            ob.y_m = static_cast<Real>(y_m);
            ob.z_m = static_cast<Real>(
                (otype == static_cast<int>(da::ObsType::Psfc)) ? std::max(-500.0, z_m)
                                                               : std::max(0.0, z_m));
            ob.value = static_cast<Real>(val);
            const double err_floor = (otype == static_cast<int>(da::ObsType::GPSRO)) ? 1.0e-7 : 1.0e-5;
            ob.error_std = static_cast<Real>(std::max(err_floor, err));
            ob.land_mask = static_cast<Real>(std::max(0.0, std::min(1.0, lmk)));
            ob.type = otype;
            if (cols.size() >= 10 && !cols[9].empty()) {
                try {
                    const double tv = std::stod(cols[9]);
                    if (std::isfinite(tv)) ob.time_s = static_cast<Real>(tv);
                } catch (...) {}
            }
            if (cols.size() >= 11 && !cols[10].empty()) {
                try {
                    const double qv = std::stod(cols[10]);
                    if (std::isfinite(qv)) ob.quality = static_cast<Real>(qv);
                } catch (...) {}
            }
            if (cols.size() >= 12 && !cols[11].empty()) {
                try {
                    const double av = std::stod(cols[11]);
                    if (std::isfinite(av)) ob.aux_param = static_cast<Real>(av);
                } catch (...) {}
            }
            const auto obt_enum = static_cast<da::ObsType>(otype);
            if (obt_enum == da::ObsType::IPW) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GpsIPW);
            } else if (da::is_abi_obs(obt_enum)) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GoesABI);
            } else if (da::is_gpsro_obs(obt_enum)) {
                ob.source_class = static_cast<int>(da::ObsSourceClass::GpsRO);
            } else if (da::is_mw_obs(obt_enum)) {
                const std::string sid_lo = lower_copy(cols[0]);
                if (sid_lo.rfind("gmi", 0) == 0 || sid_lo.rfind("gpm", 0) == 0) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwConical);
                } else {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwSounder);
                }
            } else {
                const std::string sid_lo = lower_copy(cols[0]);
                if (sid_lo.rfind("amv", 0) == 0 || sid_lo.find("_amv") != std::string::npos) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesAMV);
                } else if (sid_lo.rfind("meso", 0) == 0 || sid_lo.rfind("okm", 0) == 0 ||
                           sid_lo.rfind("nysm", 0) == 0 || sid_lo.rfind("wtm", 0) == 0 ||
                           sid_lo.rfind("rwis", 0) == 0) {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::Mesonet);
                }
            }
            if (cols.size() >= 13 && !cols[12].empty()) {
                const std::string sc_lo = lower_copy(cols[12]);
                if (sc_lo == "amv" || sc_lo == "goes_amv" || sc_lo == "1") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesAMV);
                } else if (sc_lo == "mesonet" || sc_lo == "meso" || sc_lo == "2") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::Mesonet);
                } else if (sc_lo == "ipw" || sc_lo == "gps_ipw" || sc_lo == "3") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GpsIPW);
                } else if (sc_lo == "abi" || sc_lo == "goes_abi" || sc_lo == "4") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GoesABI);
                } else if (sc_lo == "gpsro" || sc_lo == "gps_ro" || sc_lo == "5") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::GpsRO);
                } else if (sc_lo == "mw" || sc_lo == "mw_tb" || sc_lo == "6") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwSounder);
                } else if (sc_lo == "mw_conical" || sc_lo == "gmi" || sc_lo == "7") {
                    ob.source_class = static_cast<int>(da::ObsSourceClass::MwConical);
                }
            }
            parsed.push_back(ParsedObs{cols[0], lon, ob, false});
        } catch (...) {
            continue;
        }
    }

    // Rotate paired Earth-relative (U10m, V10m), (U3D, V3D), and (RadarU3D, RadarV3D) onto LCC grid axes in O(N)
    int unpaired_wind_skipped = 0;
    const int u10_t = static_cast<int>(da::ObsType::U10m);
    const int v10_t = static_cast<int>(da::ObsType::V10m);
    const int u3d_t = static_cast<int>(da::ObsType::U3D);
    const int v3d_t = static_cast<int>(da::ObsType::V3D);
    const int ru3d_t = static_cast<int>(da::ObsType::RadarU3D);
    const int rv3d_t = static_cast<int>(da::ObsType::RadarV3D);
    if (grid.cfg.enable_map_factors) {
        std::unordered_map<std::string, std::vector<size_t>> v_index;
        v_index.reserve(parsed.size() / 2 + 16);
        for (size_t b = 0; b < parsed.size(); ++b) {
            const int tb = parsed[b].ob.type;
            if (tb == v10_t || tb == v3d_t || tb == rv3d_t) {
                v_index[parsed[b].station].push_back(b);
            }
        }
        for (size_t a = 0; a < parsed.size(); ++a) {
            if (parsed[a].rotated) continue;
            const int ta = parsed[a].ob.type;
            if (ta != u10_t && ta != u3d_t && ta != ru3d_t) continue;
            const int match_t = (ta == u10_t) ? v10_t : (ta == u3d_t ? v3d_t : rv3d_t);
            auto it = v_index.find(parsed[a].station);
            if (it == v_index.end()) continue;
            for (size_t b : it->second) {
                if (b == a || parsed[b].rotated || parsed[b].ob.type != match_t) continue;
                if (std::abs(parsed[b].ob.z_m - parsed[a].ob.z_m) < 1.0e-2f &&
                    std::abs(parsed[b].ob.time_s - parsed[a].ob.time_s) < 1.0e-2f) {
                    Real ug = Real(0.0), vg = Real(0.0);
                    grid.proj.earth_to_grid_wind(parsed[a].ob.value, parsed[b].ob.value, parsed[a].lon, ug, vg);
                    parsed[a].ob.value = ug;
                    parsed[b].ob.value = vg;
                    parsed[a].rotated = true;
                    parsed[b].rotated = true;
                    break;
                }
            }
        }
    }
    for (const auto& p : parsed) {
        if (grid.cfg.enable_map_factors && !p.rotated) {
            int tp = p.ob.type;
            if (tp == u10_t || tp == v10_t || tp == u3d_t || tp == v3d_t || tp == ru3d_t || tp == rv3d_t) {
                ++unpaired_wind_skipped;
                continue;
            }
        }
        obs_out.push_back(p.ob);
    }
    if (unpaired_wind_skipped > 0) {
        std::cerr << "[ECHO IO] Warning: skipped " << unpaired_wind_skipped
                  << " unpaired Earth-relative wind obs in " << path
                  << " (cannot rotate single component onto LCC grid)\n";
    }

    if (n_holdout_skipped != nullptr) *n_holdout_skipped = holdout_cnt;
    return true;
}

// ============================================================================
// GOES AMV QC/Inflation/Thinning & High-Density Mesonet QC/Buddy-Thinning
// ============================================================================
std::vector<da::Observation> preprocess_and_qc_obs(const Grid& grid,
                                                   const ReferenceState& ref,
                                                   const State& state,
                                                   const std::vector<da::Observation>& raw_obs,
                                                   const ObsPreprocessConfig& pcfg,
                                                   ObsPreprocessStats* stats_out) {
    (void)ref;
    ObsPreprocessStats st{};
    if (stats_out != nullptr) *stats_out = st;
    if (raw_obs.empty()) return {};

    bool has_amv = false;
    bool has_meso = false;
    for (const auto& ob : raw_obs) {
        const auto sc = static_cast<da::ObsSourceClass>(ob.source_class);
        if (sc == da::ObsSourceClass::GoesAMV)  has_amv = true;
        if (sc == da::ObsSourceClass::Mesonet) has_meso = true;
    }
    if ((!has_amv || !pcfg.enable_amv_qc) && (!has_meso || !pcfg.enable_mesonet_qc)) {
        return raw_obs;
    }

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;
    const double lx = nx * dx;
    const double ly = ny * dy;

    std::vector<da::Observation> out;
    out.reserve(raw_obs.size());

    std::vector<da::Observation> amv_list;
    std::vector<da::Observation> meso_list;
    for (const auto& ob : raw_obs) {
        const auto sc = static_cast<da::ObsSourceClass>(ob.source_class);
        if (sc == da::ObsSourceClass::GoesAMV && pcfg.enable_amv_qc) {
            amv_list.push_back(ob);
        } else if (sc == da::ObsSourceClass::Mesonet && pcfg.enable_mesonet_qc) {
            meso_list.push_back(ob);
        } else {
            out.push_back(ob);
        }
    }

    // 1. GOES AMV QC: strict QI >= 80 + vertical-shear height-assignment error inflation + thinning
    if (!amv_list.empty()) {
        st.n_amv_in = static_cast<int>(amv_list.size());
        auto h_zs = grid.host_z_s();
        auto s_u0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        auto s_v0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
        auto h_u0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_u0);
        auto h_v0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, s_v0);

        double sum_sig_in = 0.0;
        std::vector<da::Observation> amv_qc;
        amv_qc.reserve(amv_list.size());
        for (const auto& ob_in : amv_list) {
            sum_sig_in += static_cast<double>(ob_in.error_std);
            if (!std::isfinite(static_cast<double>(ob_in.value)) ||
                !std::isfinite(static_cast<double>(ob_in.quality)) ||
                static_cast<double>(ob_in.quality) < pcfg.amv_min_qi) {
                ++st.n_amv_qi_rej;
                continue;
            }
            const double ox = static_cast<double>(ob_in.x_m);
            const double oy = static_cast<double>(ob_in.y_m);
            if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) {
                ++st.n_amv_qi_rej;
                continue;
            }
            const int ci = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(ox / dx))));
            const int cj = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(oy / dy)))) : 0;
            const int gi = ng + ci;
            const int gj = ng + cj;
            const double z_msl = static_cast<double>(ob_in.z_m);

            // Compute local background vertical wind shear |du/dz| or |dv/dz| at AMV altitude
            int k0 = 0;
            for (int k = 0; k < nz - 1; ++k) {
                if (z_msl >= static_cast<double>(h_zs(k, gj, gi))) k0 = k;
            }
            const int km = std::max(0, k0 - 1);
            const int kp = std::min(nz - 1, k0 + 1);
            const double dz_sh = std::max(50.0, static_cast<double>(h_zs(kp, gj, gi) - h_zs(km, gj, gi)));
            double shear = 0.0;
            const auto tp = static_cast<da::ObsType>(ob_in.type);
            if (tp == da::ObsType::U3D) {
                const double u_lo = 0.5 * static_cast<double>(h_u0(km, gj, gi) + h_u0(km, gj, gi + 1));
                const double u_hi = 0.5 * static_cast<double>(h_u0(kp, gj, gi) + h_u0(kp, gj, gi + 1));
                shear = std::abs(u_hi - u_lo) / dz_sh;
            } else if (tp == da::ObsType::V3D) {
                const double v_lo = 0.5 * static_cast<double>(h_v0(km, gj, gi) + h_v0(km, gj + 1, gi));
                const double v_hi = 0.5 * static_cast<double>(h_v0(kp, gj, gi) + h_v0(kp, gj + 1, gi));
                shear = std::abs(v_hi - v_lo) / dz_sh;
            }

            // Height-assignment error inflation: sigma_eff = sqrt(sigma_0^2 + (scale * |du/dz| * sigma_z)^2)
            const double qi_val = std::max(pcfg.amv_min_qi, std::min(100.0, static_cast<double>(ob_in.quality)));
            const double qi_factor = 1.0 + 0.025 * std::max(0.0, 95.0 - qi_val);
            const double sig_z_base = (static_cast<double>(ob_in.aux_param) > 10.0)
                                          ? static_cast<double>(ob_in.aux_param)
                                          : std::max(50.0, pcfg.amv_height_err_m);
            const double sig_z = sig_z_base * qi_factor;
            const double sig_h = std::max(0.0, pcfg.amv_shear_inflate_scale) * shear * sig_z;
            const double sig0  = std::max(0.5, static_cast<double>(ob_in.error_std));
            const double sig_eff = std::hypot(sig0, sig_h);

            da::Observation ob_out = ob_in;
            ob_out.error_std = static_cast<Real>(sig_eff);
            amv_qc.push_back(ob_out);
        }
        st.amv_mean_sigma_in = sum_sig_in / static_cast<double>(st.n_amv_in);

        // Optional horizontal/vertical thinning (keeping highest-QI observation per type & bin)
        std::vector<da::Observation> amv_kept;
        if (pcfg.amv_thin_dist_m > 1.0 && !amv_qc.empty()) {
            const double inv_dh = 1.0 / pcfg.amv_thin_dist_m;
            const double inv_dz = 1.0 / std::max(100.0, pcfg.amv_thin_dz_m);
            struct BinKey {
                int type, bx, by, bz;
                bool operator==(const BinKey& o) const {
                    return type == o.type && bx == o.bx && by == o.by && bz == o.bz;
                }
            };
            struct BinHash {
                size_t operator()(const BinKey& k) const {
                    size_t h = static_cast<size_t>(k.type) * 73856093u;
                    h ^= static_cast<size_t>(k.bx) * 19349663u;
                    h ^= static_cast<size_t>(k.by) * 83492791u;
                    h ^= static_cast<size_t>(k.bz) * 2971215073u;
                    return h;
                }
            };
            std::unordered_map<BinKey, size_t, BinHash> best_in_bin;
            best_in_bin.reserve(amv_qc.size());
            for (size_t idx = 0; idx < amv_qc.size(); ++idx) {
                const auto& ob = amv_qc[idx];
                const BinKey key{
                    ob.type,
                    static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.z_m) * inv_dz))};
                auto it = best_in_bin.find(key);
                if (it == best_in_bin.end()) {
                    best_in_bin.emplace(key, idx);
                } else {
                    const auto& prev = amv_qc[it->second];
                    if (ob.quality > prev.quality ||
                        (ob.quality == prev.quality && ob.error_std < prev.error_std)) {
                        it->second = idx;
                    }
                    ++st.n_amv_thinned;
                }
            }
            std::vector<size_t> kept_idx;
            kept_idx.reserve(best_in_bin.size());
            for (const auto& kv : best_in_bin) kept_idx.push_back(kv.second);
            std::sort(kept_idx.begin(), kept_idx.end());
            amv_kept.reserve(kept_idx.size());
            for (size_t idx : kept_idx) amv_kept.push_back(amv_qc[idx]);
        } else {
            amv_kept = std::move(amv_qc);
        }

        double sum_sig_out = 0.0;
        for (const auto& ob : amv_kept) {
            sum_sig_out += static_cast<double>(ob.error_std);
            out.push_back(ob);
        }
        st.n_amv_kept = static_cast<int>(amv_kept.size());
        if (st.n_amv_kept > 0) st.amv_mean_sigma_out = sum_sig_out / static_cast<double>(st.n_amv_kept);
    }

    // 2. High-Density Mesonet QC: exposure score + strict coastal land/water mask + 10-15 km buddy thinning
    if (!meso_list.empty()) {
        st.n_meso_in = static_cast<int>(meso_list.size());
        auto h_lm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);

        std::vector<da::Observation> meso_valid;
        meso_valid.reserve(meso_list.size());
        for (const auto& ob : meso_list) {
            if (!std::isfinite(static_cast<double>(ob.value)) ||
                !std::isfinite(static_cast<double>(ob.quality)) ||
                static_cast<double>(ob.quality) < pcfg.mesonet_min_exposure) {
                ++st.n_meso_exp_rej;
                continue;
            }
            const double ox = static_cast<double>(ob.x_m);
            const double oy = static_cast<double>(ob.y_m);
            if (ox < 0.0 || ox >= lx || oy < 0.0 || oy >= ly) {
                ++st.n_meso_exp_rej;
                continue;
            }
            const int ci = std::max(0, std::min(nx - 1, static_cast<int>(std::floor(ox / dx))));
            const int cj = (ny > 1) ? std::max(0, std::min(ny - 1, static_cast<int>(std::floor(oy / dy)))) : 0;
            const double grid_lm = (static_cast<double>(h_lm(ng + cj, ng + ci)) > 0.5) ? 1.0 : 0.0;
            const double obs_lm  = (static_cast<double>(ob.land_mask) > 0.5) ? 1.0 : 0.0;
            if (pcfg.mesonet_strict_coast && std::abs(grid_lm - obs_lm) > 0.5) {
                ++st.n_meso_coast_rej;
                continue;
            }
            meso_valid.push_back(ob);
        }

        // Spatial buddy-check + 10-15 km thinning per (type, land_mask) bin
        if (pcfg.mesonet_thin_dist_m > 1.0 && !meso_valid.empty()) {
            const double inv_dh = 1.0 / pcfg.mesonet_thin_dist_m;
            struct MesoKey {
                int type, lm_bin, bx, by;
                bool operator==(const MesoKey& o) const {
                    return type == o.type && lm_bin == o.lm_bin && bx == o.bx && by == o.by;
                }
            };
            struct MesoHash {
                size_t operator()(const MesoKey& k) const {
                    size_t h = static_cast<size_t>(k.type) * 73856093u;
                    h ^= static_cast<size_t>(k.lm_bin) * 19349663u;
                    h ^= static_cast<size_t>(k.bx) * 83492791u;
                    h ^= static_cast<size_t>(k.by) * 2971215073u;
                    return h;
                }
            };
            std::unordered_map<MesoKey, std::vector<size_t>, MesoHash> clusters;
            clusters.reserve(meso_valid.size());
            std::vector<MesoKey> key_order;
            for (size_t idx = 0; idx < meso_valid.size(); ++idx) {
                const auto& ob = meso_valid[idx];
                const MesoKey key{
                    ob.type,
                    (static_cast<double>(ob.land_mask) > 0.5) ? 1 : 0,
                    static_cast<int>(std::floor(static_cast<double>(ob.x_m) * inv_dh)),
                    static_cast<int>(std::floor(static_cast<double>(ob.y_m) * inv_dh))};
                if (clusters.find(key) == clusters.end()) key_order.push_back(key);
                clusters[key].push_back(idx);
            }

            auto median_sorted = [](const std::vector<double>& v) -> double {
                const size_t n = v.size();
                return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
            };

            for (const auto& key : key_order) {
                const auto& members = clusters[key];
                if (members.size() == 1u) {
                    out.push_back(meso_valid[members[0]]);
                    ++st.n_meso_kept;
                    continue;
                }
                // Buddy check inside cluster: reject local exposure outliers via median + 3.5*MAD
                std::vector<double> vals;
                vals.reserve(members.size());
                for (size_t idx : members) vals.push_back(static_cast<double>(meso_valid[idx].value));
                std::sort(vals.begin(), vals.end());
                const double med = median_sorted(vals);
                std::vector<double> devs(vals.size());
                for (size_t q = 0; q < vals.size(); ++q) devs[q] = std::abs(vals[q] - med);
                std::sort(devs.begin(), devs.end());
                const double mad = 1.4826 * median_sorted(devs);

                // Pick highest-quality buddy-consistent representative (thinning cluster to 1 obs)
                size_t best_idx = members[0];
                bool found_clean = false;
                double best_score = -1.0e30;
                for (size_t idx : members) {
                    const auto& ob = meso_valid[idx];
                    const double s_bud = std::max(2.0 * static_cast<double>(ob.error_std), mad);
                    const double diff  = std::abs(static_cast<double>(ob.value) - med);
                    if (members.size() >= 3u && diff > 3.5 * s_bud) {
                        ++st.n_meso_buddy_rej;
                        continue;
                    }
                    const double score = static_cast<double>(ob.quality) - 0.1 * (diff / std::max(1.0e-5, s_bud));
                    if (!found_clean || score > best_score) {
                        found_clean = true;
                        best_score = score;
                        best_idx = idx;
                    }
                }
                if (found_clean) {
                    out.push_back(meso_valid[best_idx]);
                    ++st.n_meso_kept;
                    const int n_clean = static_cast<int>(members.size()) -
                                        (st.n_meso_buddy_rej > 0 ? 0 : 0);
                    (void)n_clean;
                }
            }
            st.n_meso_thinned = std::max(0, static_cast<int>(meso_valid.size()) - st.n_meso_kept - st.n_meso_buddy_rej);
        } else {
            for (const auto& ob : meso_valid) {
                out.push_back(ob);
                ++st.n_meso_kept;
            }
        }
    }

    if (stats_out != nullptr) *stats_out = st;
    return out;
}

// ============================================================================
// GPU-Native Spatial-Tiled Mean-OI (Surface + AMDAR/RAOB) + Top-Down Balance
// ============================================================================
namespace {

struct RawObsOI {
    float x_m, y_m, z_m, value, land_mask;
    int type;
};

struct EvalObsOI {
    int i0, j0, vidx;
    int status;     // 0=skip, -1=QC_rej, 1=valid_sfc, 2=valid_ua
    float h_m, lm, z_msl, innov;
    float dt_stat;  // dT [K] for T2m / T3D RMS log
};

struct SfcItemOI {
    int i0, j0, vidx;
    float h_m, lm, innov;
};

struct UaItemOI {
    int i0, j0, vidx;
    float z_msl, innov;
};

ECHO_INLINE double oi_eval_mean_thv(int ne, double inv_ne_d, int k, int gj, int gi,
                                    const ReferenceState::RefView& th_bar,
                                    const View4D<Real>& thp,
                                    const View4D<Real>& qv) {
    double thp_m = 0.0, qv_m = 0.0;
    for (int e = 0; e < ne; ++e) {
        thp_m += static_cast<double>(thp(e, k, gj, gi));
        qv_m  += Kokkos::max(0.0, static_cast<double>(qv(e, k, gj, gi)));
    }
    thp_m *= inv_ne_d;
    qv_m  *= inv_ne_d;
    const double th_tot = static_cast<double>(th_bar(k, gj, gi)) + thp_m;
    return Kokkos::max(150.0, th_tot * (1.0 + double(phys::rv_rd_m1) * qv_m));
}

ECHO_INLINE float oi_gather_ua_cell(int v, int k, int j, int i, int ng,
                                    int ntx, int nty, int tcx, int tcy,
                                    float dx_f, float dy_f, float r_cut2, float dz_cut,
                                    float inv_lh2, float inv_lz2, float z_sponge_cap,
                                    float weight_ua, float max_inc_v,
                                    const Grid::MetricView& z_s,
                                    const View1D<int>& d_off,
                                    const View1D<UaItemOI>& d_items) {
    const float z_cell = static_cast<float>(z_s(k, j + ng, i + ng));
    if (z_cell > z_sponge_cap) return 0.0f;
    const int tx0 = i / tcx;
    const int ty0 = j / tcy;
    const int tx_lo = Kokkos::max(0, tx0 - 1);
    const int tx_hi = Kokkos::min(ntx - 1, tx0 + 1);
    const int ty_lo = Kokkos::max(0, ty0 - 1);
    const int ty_hi = Kokkos::min(nty - 1, ty0 + 1);
    const int v_base = v * nty * ntx;

    float num = 0.0f, den = 0.0f, wmax = 0.0f;
    for (int ty = ty_lo; ty <= ty_hi; ++ty) {
        const int row_t = v_base + ty * ntx;
        for (int tx = tx_lo; tx <= tx_hi; ++tx) {
            const int b = row_t + tx;
            const int beg = d_off(b);
            const int end = d_off(b + 1);
            for (int m = beg; m < end; ++m) {
                const UaItemOI it = d_items(m);
                const float dz_m = z_cell - it.z_msl;
                if (Kokkos::abs(dz_m) > dz_cut) continue;
                const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                const float r2 = dx_m * dx_m + dy_m * dy_m;
                if (r2 > r_cut2) continue;
                const float arg = r2 * inv_lh2 + (dz_m * dz_m) * inv_lz2;
                if (arg > 12.0f) continue;
                const float w = Kokkos::exp(-arg);
                num += w * it.innov;
                den += w;
                if (w > wmax) wmax = w;
            }
        }
    }
    if (den <= 1.0e-6f) return 0.0f;
    const float inc = weight_ua * wmax * (num / den);
    return Kokkos::max(-max_inc_v, Kokkos::min(max_inc_v, inc));
}

void oi_eval_innovations_gpu(int n_obs, const Grid& grid, const ReferenceState& ref,
                             const State& state, float z_sponge_cap,
                             const View1D<RawObsOI>& d_raw,
                             const View1D<EvalObsOI>& d_eval) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    auto topo  = grid.h_topo;
    auto lm    = state.sfc.land_mask;
    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto t2m   = state.sfc.t2m;
    auto q2m   = state.sfc.q2m;
    auto u10m  = state.sfc.u10m;
    auto v10m  = state.sfc.v10m;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;
    auto u     = state.u;
    auto v     = state.v;

    Kokkos::parallel_for(
        "oi.eval_innov",
        Kokkos::RangePolicy<ExecSpace>(0, n_obs),
        KOKKOS_LAMBDA(int m) {
            const RawObsOI o = d_raw(m);
            EvalObsOI ev{0, 0, 0, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int i0 = static_cast<int>(Kokkos::floor(static_cast<double>(o.x_m) / dx));
            const int j0 = static_cast<int>(Kokkos::floor(static_cast<double>(o.y_m) / dy));
            if (i0 < 0 || i0 >= nx || j0 < 0 || j0 >= ny) {
                d_eval(m) = ev;
                return;
            }
            const int gj = j0 + ng;
            const int gi = i0 + ng;
            const float hm = static_cast<float>(topo(gj, gi));
            const auto tp = static_cast<da::ObsType>(o.type);

            if (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
                tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
                int i_s = i0, j_s = j0;
                const float o_lm = o.land_mask;
                if (Kokkos::abs(static_cast<float>(lm(gj, gi)) - o_lm) > 0.5f) {
                    int best_d2 = 999;
                    bool found = false;
                    for (int dj = -2; dj <= 2; ++dj) {
                        const int jj = j0 + dj;
                        if (jj < 0 || jj >= ny) continue;
                        for (int di = -2; di <= 2; ++di) {
                            const int ii = i0 + di;
                            if (ii < 0 || ii >= nx) continue;
                            if (Kokkos::abs(static_cast<float>(lm(jj + ng, ii + ng)) - o_lm) <= 0.5f) {
                                const int d2 = di * di + dj * dj;
                                if (d2 < best_d2) {
                                    best_d2 = d2;
                                    i_s = ii;
                                    j_s = jj;
                                    found = true;
                                }
                            }
                        }
                    }
                    if (!found) {
                        ev.status = -1;
                        d_eval(m) = ev;
                        return;
                    }
                }
                const int gj_s = j_s + ng;
                const int gi_s = i_s + ng;
                const float hm_s = static_cast<float>(topo(gj_s, gi_s));
                float bg = 0.0f, max_d = 0.0f;
                int vidx = 0;
                if (tp == da::ObsType::T2m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(t2m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 8.0f; vidx = 0;
                } else if (tp == da::ObsType::Q2m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(q2m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 0.004f; vidx = 1;
                } else if (tp == da::ObsType::U10m) {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(u10m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 12.0f; vidx = 2;
                } else {
                    for (int e = 0; e < ne; ++e) bg += static_cast<float>(v10m(e, gj_s, gi_s));
                    bg *= inv_ne_f; max_d = 12.0f; vidx = 3;
                }
                const float d = o.value - bg;
                if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
                    ev.status = -1;
                    d_eval(m) = ev;
                    return;
                }
                ev.i0 = i_s; ev.j0 = j_s; ev.vidx = vidx; ev.status = 1;
                ev.h_m = hm_s; ev.lm = o_lm; ev.innov = d;
                ev.dt_stat = (vidx == 0) ? d : 0.0f;
                d_eval(m) = ev;
            } else if (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
                       tp == da::ObsType::Qv3D || tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
                const float z_msl = o.z_m;
                if (!Kokkos::isfinite(z_msl) || z_msl < hm - 100.0f || z_msl > z_sponge_cap) {
                    d_eval(m) = ev;
                    return;
                }
                int best_k = 0;
                float best_dz = 1.0e9f;
                for (int k = 0; k < nz; ++k) {
                    const float dz = Kokkos::abs(static_cast<float>(z_s(k, gj, gi)) - z_msl);
                    if (dz < best_dz) { best_dz = dz; best_k = k; }
                }
                if (best_dz > 1500.0f) {
                    d_eval(m) = ev;
                    return;
                }
                float pip_m = 0.0f;
                for (int e = 0; e < ne; ++e) pip_m += static_cast<float>(pip(e, best_k, gj, gi));
                pip_m *= inv_ne_f;
                const float pi_bg = Kokkos::max(0.05f, static_cast<float>(pibar(best_k, gj, gi)) + pip_m);
                float d = 0.0f, max_d = 0.0f, dt_st = 0.0f;
                int vidx = 0;
                if (tp == da::ObsType::T3D) {
                    float thp_m = 0.0f;
                    for (int e = 0; e < ne; ++e) thp_m += static_cast<float>(thp(e, best_k, gj, gi));
                    thp_m *= inv_ne_f;
                    const float T_bg = (static_cast<float>(thbar(best_k, gj, gi)) + thp_m) * pi_bg;
                    const float dT = o.value - T_bg;
                    if (!Kokkos::isfinite(dT) || Kokkos::abs(dT) > 8.0f) {
                        ev.status = -1;
                        d_eval(m) = ev;
                        return;
                    }
                    d = dT / pi_bg; max_d = 100.0f; vidx = 0; dt_st = dT;
                } else if (tp == da::ObsType::Theta3D) {
                    float thp_m = 0.0f;
                    for (int e = 0; e < ne; ++e) thp_m += static_cast<float>(thp(e, best_k, gj, gi));
                    thp_m *= inv_ne_f;
                    const float th_bg = static_cast<float>(thbar(best_k, gj, gi)) + thp_m;
                    d = o.value - th_bg; max_d = 10.0f; vidx = 0;
                } else if (tp == da::ObsType::Qv3D) {
                    float qv_m = 0.0f;
                    for (int e = 0; e < ne; ++e) qv_m += static_cast<float>(qv(e, best_k, gj, gi));
                    qv_m *= inv_ne_f;
                    d = o.value - qv_m; max_d = 0.004f; vidx = 1;
                } else if (tp == da::ObsType::U3D) {
                    float u_bg = 0.0f;
                    for (int e = 0; e < ne; ++e) {
                        u_bg += 0.5f * static_cast<float>(u(e, best_k, gj, gi) + u(e, best_k, gj, gi + 1));
                    }
                    u_bg *= inv_ne_f;
                    d = o.value - u_bg; max_d = 12.0f; vidx = 2;
                } else {
                    float v_bg = 0.0f;
                    for (int e = 0; e < ne; ++e) {
                        v_bg += 0.5f * static_cast<float>(v(e, best_k, gj, gi) + v(e, best_k, gj + 1, gi));
                    }
                    v_bg *= inv_ne_f;
                    d = o.value - v_bg; max_d = 12.0f; vidx = 3;
                }
                if (!Kokkos::isfinite(d) || Kokkos::abs(d) > max_d) {
                    ev.status = -1;
                    d_eval(m) = ev;
                    return;
                }
                ev.i0 = i0; ev.j0 = j0; ev.vidx = vidx; ev.status = 2;
                ev.h_m = hm; ev.z_msl = z_msl; ev.innov = d; ev.dt_stat = dt_st;
                d_eval(m) = ev;
            } else {
                d_eval(m) = ev;
            }
        });
}

void oi_sfc_barnes_gather_gpu(int ny, int nx, int ng,
                              int ntx, int nty, int tcx, int tcy,
                              float dx_f, float dy_f, float r_cut2,
                              float inv_lh2, float inv_dh2, float wgt_pass,
                              bool add_to_existing,
                              const View2D<Real>& topo,
                              const View2D<Real>& lm,
                              const View1D<int>& d_off,
                              const View1D<SfcItemOI>& d_items,
                              const View3D<float>& d_inc) {
    Kokkos::parallel_for(
        add_to_existing ? "oi.sfc_pass2" : "oi.sfc_pass1",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = j + ng;
            const int gi = i + ng;
            const float lm_c = static_cast<float>(lm(gj, gi));
            const float h_c  = static_cast<float>(topo(gj, gi));
            const int tx0 = i / tcx;
            const int ty0 = j / tcy;
            const int tx_lo = Kokkos::max(0, tx0 - 1);
            const int tx_hi = Kokkos::min(ntx - 1, tx0 + 1);
            const int ty_lo = Kokkos::max(0, ty0 - 1);
            const int ty_hi = Kokkos::min(nty - 1, ty0 + 1);
            const float max_inc[4] = {6.0f, 0.003f, 10.0f, 10.0f};

            for (int v = 0; v < 4; ++v) {
                const int v_base = v * nty * ntx;
                float num = 0.0f, den = 0.0f, wmax = 0.0f;
                for (int ty = ty_lo; ty <= ty_hi; ++ty) {
                    const int row_t = v_base + ty * ntx;
                    for (int tx = tx_lo; tx <= tx_hi; ++tx) {
                        const int b = row_t + tx;
                        const int beg = d_off(b);
                        const int end = d_off(b + 1);
                        for (int m = beg; m < end; ++m) {
                            const SfcItemOI it = d_items(m);
                            const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                            const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                            const float r2 = dx_m * dx_m + dy_m * dy_m;
                            if (r2 > r_cut2) continue;
                            if (Kokkos::abs(lm_c - it.lm) > 0.5f) continue;
                            const float dh = h_c - it.h_m;
                            const float arg = r2 * inv_lh2 + (dh * dh) * inv_dh2;
                            if (arg > 12.0f) continue;
                            const float w = Kokkos::exp(-arg);
                            num += w * it.innov;
                            den += w;
                            if (w > wmax) wmax = w;
                        }
                    }
                }
                const float mx = max_inc[v];
                if (den > 1.0e-6f) {
                    const float inc = wgt_pass * wmax * (num / den);
                    const float tot = add_to_existing ? (d_inc(v, j, i) + inc) : inc;
                    d_inc(v, j, i) = Kokkos::max(-mx, Kokkos::min(mx, tot));
                } else if (!add_to_existing) {
                    d_inc(v, j, i) = 0.0f;
                }
            }
        });
}

void oi_sfc_compute_residual_gpu(int n_sfc, const View3D<float>& d_inc,
                                 const View1D<SfcItemOI>& d_items) {
    Kokkos::parallel_for(
        "oi.sfc_residual",
        Kokkos::RangePolicy<ExecSpace>(0, n_sfc),
        KOKKOS_LAMBDA(int m) {
            SfcItemOI it = d_items(m);
            it.innov -= d_inc(it.vidx, it.j0, it.i0);
            d_items(m) = it;
        });
}

void oi_sfc_apply_scalars_and_hydrostatic_gpu(const Grid& grid, const ReferenceState& ref,
                                              const View3D<float>& d_inc, State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));
    const double inv_ne_d = 1.0 / static_cast<double>(std::max(1, ne));
    const double g_cp_d = double(phys::g) / double(phys::cp);
    const double p0_d = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);

    auto z_s   = grid.z_s;
    auto z_w   = grid.z_w;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto lm    = state.sfc.land_mask;
    auto snow  = state.sfc.snow_swe;
    auto t2m   = state.sfc.t2m;
    auto q2m   = state.sfc.q2m;
    auto u10m  = state.sfc.u10m;
    auto v10m  = state.sfc.v10m;
    auto tskin = state.sfc.t_skin;
    auto tsoil = state.sfc.t_soil;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;

    Kokkos::parallel_for(
        "oi.sfc_apply_scalars",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const float dT = d_inc(0, j, i);
            const float dQ = d_inc(1, j, i);
            const float dU = d_inc(2, j, i);
            const float dV = d_inc(3, j, i);
            if (Kokkos::abs(dT) < 1e-7f && Kokkos::abs(dQ) < 1e-9f &&
                Kokkos::abs(dU) < 1e-7f && Kokkos::abs(dV) < 1e-7f) {
                return;
            }
            const int gj = j + ng;
            const int gi = i + ng;
            const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), lm(gj, gi)));
            const bool has_land_tile = (f_land > Real(0.01));
            for (int e = 0; e < ne; ++e) {
                if (dT != 0.0f) {
                    t2m(e, gj, gi) += static_cast<Real>(dT);
                    if (has_land_tile) {
                        const Real t_soil_cap = (snow(e, gj, gi) > Real(5.0)) ? Real(phys::T0) : Real(340.0);
                        const Real t_skin_cap = (f_land > Real(0.99)) ? t_soil_cap : Real(340.0);
                        // Scale composite tskin by f_land so surface_column.hpp's 1/f_land inversion
                        // recovers exact +0.8*dT on the land sub-tile without coastal amplification
                        tskin(e, gj, gi) = Kokkos::max(
                            Real(200.0), Kokkos::min(t_skin_cap, tskin(e, gj, gi) + f_land * static_cast<Real>(0.8f * dT)));
                        tsoil(e, 0, gj, gi) = Kokkos::max(
                            Real(200.0), Kokkos::min(t_soil_cap, tsoil(e, 0, gj, gi) + static_cast<Real>(0.8f * dT)));
                    }
                }
                if (dQ != 0.0f) {
                    q2m(e, gj, gi) = Kokkos::max(Real(0.0), q2m(e, gj, gi) + static_cast<Real>(dQ));
                }
                if (dU != 0.0f) u10m(e, gj, gi) += static_cast<Real>(dU);
                if (dV != 0.0f) v10m(e, gj, gi) += static_cast<Real>(dV);
            }

            if (dT == 0.0f && dQ == 0.0f) return;

            const float z_sfc = static_cast<float>(z_w(0, gj, gi));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gj, gi, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;

            int k_hi = -1;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gi)) - z_sfc);
                if (z_agl > z_cut) break;
                k_hi = k;
            }
            if (k_hi < 0) return;

            // Top-down incremental hydrostatic pi_p rebalance in registers (0 Pa above k_hi+1, 100% spread-preserving)
            const int k_top = Kokkos::min(nz - 1, k_hi + 1);
            double thv_old_above = oi_eval_mean_thv(ne, inv_ne_d, k_top, gj, gi, thbar, thp, qv);
            if (k_top <= k_hi) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k_top, gj, gi)) - z_sfc);
                const float wz = Kokkos::exp(-(z_agl * z_agl) * inv_z2);
                const float pi_k = Kokkos::max(0.2f, static_cast<float>(pibar(k_top, gj, gi)));
                const Real dth = static_cast<Real>(wz * (dT / pi_k));
                const Real dqv = static_cast<Real>(wz * dQ);
                for (int e = 0; e < ne; ++e) {
                    if (dT != 0.0f) thp(e, k_top, gj, gi) += dth;
                    if (dQ != 0.0f) {
                        const Real q_old = qv(e, k_top, gj, gi);
                        Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                        if (dqv > Real(0.0)) {
                            const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k_top, gj, gi)) +
                                                                 static_cast<double>(pip(e, k_top, gj, gi)));
                            const double T_k  = (static_cast<double>(thbar(k_top, gj, gi)) +
                                                 static_cast<double>(thp(e, k_top, gj, gi))) * pi_a;
                            const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                            const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                            if (q_new > q_lim) q_new = q_lim;
                        }
                        qv(e, k_top, gj, gi) = q_new;
                    }
                }
            }
            double thv_new_above = (k_top <= k_hi)
                                       ? oi_eval_mean_thv(ne, inv_ne_d, k_top, gj, gi, thbar, thp, qv)
                                       : thv_old_above;
            double z_above = static_cast<double>(z_s(k_top, gj, gi));
            double dpi = 0.0;

            for (int k = k_top - 1; k >= 0; --k) {
                const double thv_old_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gi)) - z_sfc);
                const float wz = Kokkos::exp(-(z_agl * z_agl) * inv_z2);
                const float pi_k = Kokkos::max(0.2f, static_cast<float>(pibar(k, gj, gi)));
                const Real dth = static_cast<Real>(wz * (dT / pi_k));
                const Real dqv = static_cast<Real>(wz * dQ);
                for (int e = 0; e < ne; ++e) {
                    if (dT != 0.0f) thp(e, k, gj, gi) += dth;
                    if (dQ != 0.0f) {
                        const Real q_old = qv(e, k, gj, gi);
                        Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                        if (dqv > Real(0.0)) {
                            const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k, gj, gi)) +
                                                                 static_cast<double>(pip(e, k, gj, gi)));
                            const double T_k  = (static_cast<double>(thbar(k, gj, gi)) +
                                                 static_cast<double>(thp(e, k, gj, gi))) * pi_a;
                            const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                            const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                            if (q_new > q_lim) q_new = q_lim;
                        }
                        qv(e, k, gj, gi) = q_new;
                    }
                }
                const double thv_new_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                const double z_k = static_cast<double>(z_s(k, gj, gi));
                const double dz_m = z_above - z_k;
                const double thv_old_m = 0.5 * (thv_old_k + thv_old_above);
                const double thv_new_m = 0.5 * (thv_new_k + thv_new_above);
                dpi -= g_cp_d * (1.0 / thv_old_m - 1.0 / thv_new_m) * dz_m;
                const Real dpi_r = static_cast<Real>(dpi);
                for (int e = 0; e < ne; ++e) {
                    pip(e, k, gj, gi) += dpi_r;
                }
                thv_old_above = thv_old_k;
                thv_new_above = thv_new_k;
                z_above = z_k;
            }
        });
}

void oi_sfc_apply_uv_gpu(const Grid& grid, const ReferenceState& ref,
                         const View3D<float>& d_inc, State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float inv_ne_f = 1.0f / static_cast<float>(std::max(1, ne));

    auto z_s   = grid.z_s;
    auto z_w   = grid.z_w;
    auto thbar = ref.theta_bar;
    auto thp   = state.theta_p;
    auto lm    = state.sfc.land_mask;
    auto z0l   = state.sfc.z0_land;
    auto u     = state.u;
    auto v     = state.v;

    Kokkos::parallel_for(
        "oi.sfc_apply_u",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx + 1}),
        KOKKOS_LAMBDA(int j, int i) {
            const int il = Kokkos::max(0, i - 1);
            const int ir = Kokkos::min(nx - 1, i);
            const float dU = 0.5f * (d_inc(2, j, il) + d_inc(2, j, ir));
            if (Kokkos::abs(dU) < 1e-7f) return;
            const int gj = j + ng;
            const int gi = i + ng;
            const int gic = Kokkos::min(ng + nx - 1, Kokkos::max(ng, gi));
            const float z_sfc = static_cast<float>(z_w(0, gj, gic));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gj, gic, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gj, gic)) - z_sfc);
                if (z_agl > z_cut) break;
                const float sc = oi_most_wind_scale(gj, gic, z_agl, lm, z0l);
                const Real du_k = static_cast<Real>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc * dU);
                for (int e = 0; e < ne; ++e) u(e, k, gj, gi) += du_k;
            }
        });

    Kokkos::parallel_for(
        "oi.sfc_apply_v",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny + 1, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int jb = Kokkos::max(0, j - 1);
            const int jt = Kokkos::min(ny - 1, j);
            const float dV = 0.5f * (d_inc(3, jb, i) + d_inc(3, jt, i));
            if (Kokkos::abs(dV) < 1e-7f) return;
            const int gj = j + ng;
            const int gjc = Kokkos::min(ng + ny - 1, Kokkos::max(ng, gj));
            const int gi = i + ng;
            const float z_sfc = static_cast<float>(z_w(0, gjc, gi));
            const float z_pbl = oi_compute_zpbl_eff(nz, ne, gjc, gi, inv_ne_f, z_s, z_w, thbar, thp);
            const float inv_z2 = 1.0f / (z_pbl * z_pbl);
            const float z_cut  = 3.0f * z_pbl;
            for (int k = 0; k < nz; ++k) {
                const float z_agl = Kokkos::max(0.0f, static_cast<float>(z_s(k, gjc, gi)) - z_sfc);
                if (z_agl > z_cut) break;
                const float sc = oi_most_wind_scale(gjc, gi, z_agl, lm, z0l);
                const Real dv_k = static_cast<Real>(Kokkos::exp(-(z_agl * z_agl) * inv_z2) * sc * dV);
                for (int e = 0; e < ne; ++e) v(e, k, gj, gi) += dv_k;
            }
        });
}

void oi_ua_apply_scalars_and_hydrostatic_gpu(const Grid& grid, const ReferenceState& ref,
                                             int ntx, int nty, int tcx, int tcy,
                                             float r_cut2, float dz_cut,
                                             float inv_lh2, float inv_lz2,
                                             float z_sponge_cap, float weight_ua,
                                             const View1D<int>& d_off,
                                             const View1D<UaItemOI>& d_items,
                                             State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);
    const double inv_ne_d = 1.0 / static_cast<double>(std::max(1, ne));
    const double g_cp_d = double(phys::g) / double(phys::cp);
    const double p0_d = double(phys::p0);
    const double cp_rd_d = double(phys::cp) / double(phys::Rd);

    auto z_s   = grid.z_s;
    auto thbar = ref.theta_bar;
    auto pibar = ref.pi_bar;
    auto thp   = state.theta_p;
    auto pip   = state.pi_p;
    auto qv    = state.qv;

    Kokkos::parallel_for(
        "oi.ua_apply_scalars",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {ny, nx}),
        KOKKOS_LAMBDA(int j, int i) {
            const int gj = j + ng;
            const int gi = i + ng;
            double dpi = 0.0;
            bool any_mod = false;
            double thv_old_above = 0.0, thv_new_above = 0.0, z_above = 0.0;

            for (int k = nz - 1; k >= 0; --k) {
                const float dth_f = oi_gather_ua_cell(
                    0, k, j, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 8.0f,
                    z_s, d_off, d_items);
                const float dqv_f = oi_gather_ua_cell(
                    1, k, j, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 0.003f,
                    z_s, d_off, d_items);

                const bool k_mod = (dth_f != 0.0f || dqv_f != 0.0f);
                if (!any_mod && !k_mod) {
                    thv_old_above = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                    thv_new_above = thv_old_above;
                    z_above = static_cast<double>(z_s(k, gj, gi));
                    continue;
                }

                const double thv_old_k = oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv);
                if (k_mod) {
                    if (dth_f != 0.0f) {
                        const Real dth = static_cast<Real>(dth_f);
                        for (int e = 0; e < ne; ++e) thp(e, k, gj, gi) += dth;
                    }
                    if (dqv_f != 0.0f) {
                        const Real dqv = static_cast<Real>(dqv_f);
                        for (int e = 0; e < ne; ++e) {
                            const Real q_old = qv(e, k, gj, gi);
                            Real q_new = Kokkos::max(Real(0.0), q_old + dqv);
                            if (dqv > Real(0.0)) {
                                const double pi_a = Kokkos::max(0.2, static_cast<double>(pibar(k, gj, gi)) +
                                                                     static_cast<double>(pip(e, k, gj, gi)));
                                const double T_k  = (static_cast<double>(thbar(k, gj, gi)) +
                                                     static_cast<double>(thp(e, k, gj, gi))) * pi_a;
                                const double p_pa = p0_d * Kokkos::pow(pi_a, cp_rd_d);
                                const Real q_lim  = Kokkos::max(q_old, static_cast<Real>(0.94 * calc_qsat_eff_dev(T_k, p_pa)));
                                if (q_new > q_lim) q_new = q_lim;
                            }
                            qv(e, k, gj, gi) = q_new;
                        }
                    }
                }
                const double thv_new_k = k_mod
                                             ? oi_eval_mean_thv(ne, inv_ne_d, k, gj, gi, thbar, thp, qv)
                                             : thv_old_k;
                const double z_k = static_cast<double>(z_s(k, gj, gi));
                if (k < nz - 1) {
                    const double dz_m = z_above - z_k;
                    const double thv_old_m = 0.5 * (thv_old_k + thv_old_above);
                    const double thv_new_m = 0.5 * (thv_new_k + thv_new_above);
                    dpi -= g_cp_d * (1.0 / thv_old_m - 1.0 / thv_new_m) * dz_m;
                    const Real dpi_r = static_cast<Real>(dpi);
                    for (int e = 0; e < ne; ++e) {
                        pip(e, k, gj, gi) += dpi_r;
                    }
                }
                any_mod = true;
                thv_old_above = thv_old_k;
                thv_new_above = thv_new_k;
                z_above = z_k;
            }
        });
}

void oi_ua_apply_uv_gpu(const Grid& grid, bool has_ua_u, bool has_ua_v,
                        int ntx, int nty, int tcx, int tcy,
                        float r_cut2, float dz_cut,
                        float inv_lh2, float inv_lz2,
                        float z_sponge_cap, float weight_ua,
                        const View1D<int>& d_off,
                        const View1D<UaItemOI>& d_items,
                        State& state) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);

    auto z_s = grid.z_s;
    auto u   = state.u;
    auto v   = state.v;

    if (has_ua_u) {
        Kokkos::parallel_for(
            "oi.ua_apply_u",
            make_policy_3d({0, 0, 0}, {nz, ny, nx + 1}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int il = Kokkos::max(0, i - 1);
                const int ir = Kokkos::min(nx - 1, i);
                const float du_l = oi_gather_ua_cell(
                    2, k, j, il, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float du_r = (ir == il) ? du_l : oi_gather_ua_cell(
                    2, k, j, ir, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dU = 0.5f * (du_l + du_r);
                if (dU != 0.0f) {
                    const Real du_r_v = static_cast<Real>(dU);
                    for (int e = 0; e < ne; ++e) u(e, k, j + ng, i + ng) += du_r_v;
                }
            });
    }
    if (has_ua_v) {
        Kokkos::parallel_for(
            "oi.ua_apply_v",
            make_policy_3d({0, 0, 0}, {nz, ny + 1, nx}),
            KOKKOS_LAMBDA(int k, int j, int i) {
                const int jb = Kokkos::max(0, j - 1);
                const int jt = Kokkos::min(ny - 1, j);
                const float dv_b = oi_gather_ua_cell(
                    3, k, jb, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dv_t = (jt == jb) ? dv_b : oi_gather_ua_cell(
                    3, k, jt, i, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                    r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, 10.0f,
                    z_s, d_off, d_items);
                const float dV = 0.5f * (dv_b + dv_t);
                if (dV != 0.0f) {
                    const Real dv_r_v = static_cast<Real>(dV);
                    for (int e = 0; e < ne; ++e) v(e, k, j + ng, i + ng) += dv_r_v;
                }
            });
    }
}

void oi_ua_compute_residual_gpu(int n_ua, const Grid& grid,
                                int ntx, int nty, int tcx, int tcy,
                                float r_cut2, float dz_cut,
                                float inv_lh2, float inv_lz2,
                                float z_sponge_cap, float weight_ua,
                                const View1D<int>& d_off,
                                const View1D<UaItemOI>& d_items,
                                const View1D<UaItemOI>& d_res_out) {
    const int nz = grid.cfg.nz;
    const int ng = grid.cfg.ng;
    const float dx_f = static_cast<float>(grid.cfg.dx);
    const float dy_f = static_cast<float>(grid.cfg.dy);
    auto z_s = grid.z_s;

    Kokkos::parallel_for(
        "oi.ua_residual",
        Kokkos::RangePolicy<ExecSpace>(0, n_ua),
        KOKKOS_LAMBDA(int m) {
            UaItemOI it = d_items(m);
            const int gj = it.j0 + ng;
            const int gi = it.i0 + ng;
            int best_k = 0;
            float best_dz = 1.0e9f;
            for (int k = 0; k < nz; ++k) {
                const float dz = Kokkos::abs(static_cast<float>(z_s(k, gj, gi)) - it.z_msl);
                if (dz < best_dz) { best_dz = dz; best_k = k; }
            }
            const float max_inc = (it.vidx == 0) ? 8.0f : ((it.vidx == 1) ? 0.003f : 10.0f);
            const float inc1 = oi_gather_ua_cell(
                it.vidx, best_k, it.j0, it.i0, ng, ntx, nty, tcx, tcy, dx_f, dy_f,
                r_cut2, dz_cut, inv_lh2, inv_lz2, z_sponge_cap, weight_ua, max_inc,
                z_s, d_off, d_items);
            it.innov -= inc1;
            d_res_out(m) = it;
        });
}

template <typename ItemT>
void build_oi_tile_csr(const std::vector<ItemT>& items,
                       int ntx, int nty, int tcx, int tcy,
                       View1D<int>& d_off_out,
                       View1D<ItemT>& d_sorted_out) {
    const int n_buckets = 4 * ntx * nty;
    std::vector<int> counts(static_cast<size_t>(n_buckets), 0);
    for (const auto& it : items) {
        const int tx = std::max(0, std::min(ntx - 1, it.i0 / tcx));
        const int ty = std::max(0, std::min(nty - 1, it.j0 / tcy));
        const int b = (it.vidx * nty + ty) * ntx + tx;
        counts[static_cast<size_t>(b)] += 1;
    }
    View1D<int> d_off("oi.tile_off", n_buckets + 1);
    auto h_off = Kokkos::create_mirror_view(d_off);
    h_off(0) = 0;
    for (int b = 0; b < n_buckets; ++b) {
        h_off(b + 1) = h_off(b) + counts[static_cast<size_t>(b)];
    }
    std::vector<int> cursor(static_cast<size_t>(n_buckets), 0);
    for (int b = 0; b < n_buckets; ++b) cursor[static_cast<size_t>(b)] = h_off(b);

    View1D<ItemT> d_sorted("oi.tile_items", items.size());
    auto h_sorted = Kokkos::create_mirror_view(d_sorted);
    for (const auto& it : items) {
        const int tx = std::max(0, std::min(ntx - 1, it.i0 / tcx));
        const int ty = std::max(0, std::min(nty - 1, it.j0 / tcy));
        const int b = (it.vidx * nty + ty) * ntx + tx;
        h_sorted(cursor[static_cast<size_t>(b)]++) = it;
    }
    Kokkos::deep_copy(d_off, h_off);
    Kokkos::deep_copy(d_sorted, h_sorted);
    d_off_out = d_off;
    d_sorted_out = d_sorted;
}

}  // namespace

int apply_surface_obs_oi(const Grid& grid,
                         const ReferenceState& ref,
                         const std::vector<da::Observation>& obs,
                         State& state) {
    if (obs.empty()) return 0;
    const auto t0 = std::chrono::steady_clock::now();

    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    constexpr double kLhSfcPass1  = 80000.0;   // H4 Pass 1: 80 km synoptic Barnes radius
    constexpr double kWgtSfcPass1 = 0.45;
    constexpr double kLhSfcPass2  = 20000.0;   // H4 Pass 2: 20 km mesoscale residual Barnes radius
    constexpr double kWgtSfcPass2 = 0.364;     // Single-station gain 1-(1-0.45)*(1-0.364)=0.6502
    constexpr double kLhUaPass1   = 240000.0;  // 240 km synoptic Pass 1 bridging 300 km RAOB spacing
    constexpr double kWgtUaPass1  = 0.45;
    constexpr double kLhUaPass2   = 100000.0;  // 100 km mesoscale residual Pass 2 (combined gain 0.6502)
    constexpr double kWgtUaPass2  = 0.364;
    constexpr double kDhScale     = 400.0;     // 400 m elevation-barrier penalty scale
    constexpr double kZuaScale    = 1500.0;    // 1500 m vertical correlation for AMDAR/RAOB

    const float z_sponge_cap = std::min(22000.0f, static_cast<float>(0.72 * grid.cfg.z_top));

    // 1. Evaluate obs innovations directly on GPU (zero 20 GB state D2H copies!)
    const int n_obs = static_cast<int>(obs.size());
    View1D<RawObsOI> d_raw("oi.raw_obs", n_obs);
    auto h_raw = Kokkos::create_mirror_view(d_raw);
    for (int m = 0; m < n_obs; ++m) {
        h_raw(m) = RawObsOI{
            static_cast<float>(obs[static_cast<size_t>(m)].x_m),
            static_cast<float>(obs[static_cast<size_t>(m)].y_m),
            static_cast<float>(obs[static_cast<size_t>(m)].z_m),
            static_cast<float>(obs[static_cast<size_t>(m)].value),
            static_cast<float>(obs[static_cast<size_t>(m)].land_mask),
            obs[static_cast<size_t>(m)].type,
        };
    }
    Kokkos::deep_copy(d_raw, h_raw);

    View1D<EvalObsOI> d_eval("oi.eval_obs", n_obs);
    oi_eval_innovations_gpu(n_obs, grid, ref, state, z_sponge_cap, d_raw, d_eval);
    auto h_eval = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_eval);

    std::vector<SfcItemOI> sfc_items;
    std::vector<UaItemOI> ua_items;
    sfc_items.reserve(static_cast<size_t>(n_obs));

    int n_t = 0, n_q = 0, n_uv = 0, n_rej = 0;
    double sum_dt2 = 0.0, sum_duv2 = 0.0;
    int cnt_dt = 0, cnt_duv = 0;
    bool has_ua_scalar = false, has_ua_u = false, has_ua_v = false;

    for (int m = 0; m < n_obs; ++m) {
        const EvalObsOI& ev = h_eval(m);
        if (ev.status == -1) {
            ++n_rej;
        } else if (ev.status == 1) {
            sfc_items.push_back(SfcItemOI{ev.i0, ev.j0, ev.vidx, ev.h_m, ev.lm, ev.innov});
            if (ev.vidx == 0) { ++n_t; sum_dt2 += static_cast<double>(ev.dt_stat) * ev.dt_stat; ++cnt_dt; }
            else if (ev.vidx == 1) { ++n_q; }
            else { ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv; }
        } else if (ev.status == 2) {
            ua_items.push_back(UaItemOI{ev.i0, ev.j0, ev.vidx, ev.z_msl, ev.innov});
            if (ev.vidx == 0) {
                ++n_t;
                if (ev.dt_stat != 0.0f) { sum_dt2 += static_cast<double>(ev.dt_stat) * ev.dt_stat; ++cnt_dt; }
                has_ua_scalar = true;
            } else if (ev.vidx == 1) {
                ++n_q;
                has_ua_scalar = true;
            } else if (ev.vidx == 2) {
                ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv;
                has_ua_u = true;
            } else {
                ++n_uv; sum_duv2 += static_cast<double>(ev.innov) * ev.innov; ++cnt_duv;
                has_ua_v = true;
            }
        }
    }

    const int n_used = static_cast<int>(sfc_items.size() + ua_items.size());
    if (n_used == 0) return 0;

    const float dx_f = static_cast<float>(dx);
    const float dy_f = static_cast<float>(dy);

    // 2. GPU 2-Pass Spatial-Tiled Surface Barnes/OI (80 km synoptic + 20 km mesoscale residual)
    //    + in-place spread-preserving top-down hydrostatic pi_p rebalance
    if (!sfc_items.empty()) {
        const float inv_dh2 = static_cast<float>(1.0 / (kDhScale * kDhScale));
        View3D<float> d_inc("oi.sfc_inc", 4, ny, nx);

        // Pass 1: 80 km synoptic pass
        {
            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass1 * kLhSfcPass1));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass1);
            const int tcx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int tcy = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));
            const int ntx = (nx + tcx - 1) / tcx;
            const int nty = (ny + tcy - 1) / tcy;
            View1D<int> d_off;
            View1D<SfcItemOI> d_sorted;
            build_oi_tile_csr(sfc_items, ntx, nty, tcx, tcy, d_off, d_sorted);
            oi_sfc_barnes_gather_gpu(
                ny, nx, ng, ntx, nty, tcx, tcy, dx_f, dy_f, r_cut * r_cut,
                inv_lh2, inv_dh2, static_cast<float>(kWgtSfcPass1), /*add_to_existing=*/false,
                grid.h_topo, state.sfc.land_mask, d_off, d_sorted, d_inc);
        }

        // Pass 2: 20 km mesoscale residual pass
        {
            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass2 * kLhSfcPass2));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass2);
            const int tcx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int tcy = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));
            const int ntx = (nx + tcx - 1) / tcx;
            const int nty = (ny + tcy - 1) / tcy;
            View1D<int> d_off;
            View1D<SfcItemOI> d_sorted;
            build_oi_tile_csr(sfc_items, ntx, nty, tcx, tcy, d_off, d_sorted);
            oi_sfc_compute_residual_gpu(static_cast<int>(sfc_items.size()), d_inc, d_sorted);
            oi_sfc_barnes_gather_gpu(
                ny, nx, ng, ntx, nty, tcx, tcy, dx_f, dy_f, r_cut * r_cut,
                inv_lh2, inv_dh2, static_cast<float>(kWgtSfcPass2), /*add_to_existing=*/true,
                grid.h_topo, state.sfc.land_mask, d_off, d_sorted, d_inc);
        }

        oi_sfc_apply_scalars_and_hydrostatic_gpu(grid, ref, d_inc, state);
        oi_sfc_apply_uv_gpu(grid, ref, d_inc, state);
    }

    // 3. GPU 2-Pass Spatial-Tiled Upper-Air / AMDAR Barnes/OI (240 km synoptic -> 100 km residual)
    //    + Top-Down Hydrostatic Rebalance
    if (!ua_items.empty()) {
        const float inv_lz2 = static_cast<float>(1.0 / (kZuaScale * kZuaScale));
        const float dz_cut  = 2.5f * static_cast<float>(kZuaScale);

        // Pass 1: 240 km synoptic upper-air pass
        const float inv_lh2_p1 = static_cast<float>(1.0 / (kLhUaPass1 * kLhUaPass1));
        const float r_cut_p1   = static_cast<float>(2.5 * kLhUaPass1);
        const int tcx1 = std::max(1, static_cast<int>(std::ceil(r_cut_p1 / dx)));
        const int tcy1 = std::max(1, static_cast<int>(std::ceil(r_cut_p1 / dy)));
        const int ntx1 = (nx + tcx1 - 1) / tcx1;
        const int nty1 = (ny + tcy1 - 1) / tcy1;
        View1D<int> d_off1;
        View1D<UaItemOI> d_sorted1;
        build_oi_tile_csr(ua_items, ntx1, nty1, tcx1, tcy1, d_off1, d_sorted1);

        // Compute Pass-2 residuals from Pass-1 weights before mutating state
        const int n_ua = static_cast<int>(ua_items.size());
        View1D<UaItemOI> d_res("oi.ua_res", n_ua);
        oi_ua_compute_residual_gpu(
            n_ua, grid, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
            inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
            d_off1, d_sorted1, d_res);

        if (has_ua_scalar) {
            oi_ua_apply_scalars_and_hydrostatic_gpu(
                grid, ref, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
                inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
                d_off1, d_sorted1, state);
        }
        if (has_ua_u || has_ua_v) {
            oi_ua_apply_uv_gpu(
                grid, has_ua_u, has_ua_v, ntx1, nty1, tcx1, tcy1, r_cut_p1 * r_cut_p1, dz_cut,
                inv_lh2_p1, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass1),
                d_off1, d_sorted1, state);
        }

        // Pass 2: 100 km mesoscale residual pass (combined single-station gain = 0.6502)
        auto h_res = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, d_res);
        std::vector<UaItemOI> ua_res_items(static_cast<size_t>(n_ua));
        for (int m = 0; m < n_ua; ++m) ua_res_items[static_cast<size_t>(m)] = h_res(m);

        const float inv_lh2_p2 = static_cast<float>(1.0 / (kLhUaPass2 * kLhUaPass2));
        const float r_cut_p2   = static_cast<float>(2.5 * kLhUaPass2);
        const int tcx2 = std::max(1, static_cast<int>(std::ceil(r_cut_p2 / dx)));
        const int tcy2 = std::max(1, static_cast<int>(std::ceil(r_cut_p2 / dy)));
        const int ntx2 = (nx + tcx2 - 1) / tcx2;
        const int nty2 = (ny + tcy2 - 1) / tcy2;
        View1D<int> d_off2;
        View1D<UaItemOI> d_sorted2;
        build_oi_tile_csr(ua_res_items, ntx2, nty2, tcx2, tcy2, d_off2, d_sorted2);

        if (has_ua_scalar) {
            oi_ua_apply_scalars_and_hydrostatic_gpu(
                grid, ref, ntx2, nty2, tcx2, tcy2, r_cut_p2 * r_cut_p2, dz_cut,
                inv_lh2_p2, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass2),
                d_off2, d_sorted2, state);
        }
        if (has_ua_u || has_ua_v) {
            oi_ua_apply_uv_gpu(
                grid, has_ua_u, has_ua_v, ntx2, nty2, tcx2, tcy2, r_cut_p2 * r_cut_p2, dz_cut,
                inv_lh2_p2, inv_lz2, z_sponge_cap, static_cast<float>(kWgtUaPass2),
                d_off2, d_sorted2, state);
        }
    }

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
    Kokkos::fence();

    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double rms_dt  = (cnt_dt > 0) ? std::sqrt(sum_dt2 / cnt_dt) : 0.0;
    const double rms_duv = (cnt_duv > 0) ? std::sqrt(sum_duv2 / cnt_duv) : 0.0;
    std::cout << "[SurfaceOI] Assimilated " << n_used << " obs (T=" << n_t << ", Q=" << n_q
              << ", UV=" << n_uv << ", QC_rej=" << n_rej << ") in "
              << std::fixed << std::setprecision(2) << elapsed_s
              << " s | rms_dT=" << std::setprecision(3) << rms_dt
              << " K | rms_dUV=" << rms_duv << " m/s\n";
    return n_used;
}


}  // namespace echo::io
