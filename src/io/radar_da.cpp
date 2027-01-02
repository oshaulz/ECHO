#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "io/radar_p3_inverse.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <vector>

namespace echo::io {

using namespace detail;

bool load_goes_ir_and_echo_mask(const std::string& path,
                                const Grid& grid,
                                View2D<float>& goes_ir_bt_out,
                                View2D<uint8_t>& radar_echo_mask_out,
                                const std::string& fused_radar_path) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> lat_vec, lon_vec, goes_rad, dbz_rad;
    int ny_g = 0, nx_g = 0, nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_lat = false, has_lon = false, has_goes = false, has_dbz = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (!path.empty() && nc_open(path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
            has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                      read_var_float_opt(ncid, "latitude", lat_vec);
            has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                      read_var_float_opt(ncid, "longitude", lon_vec);
            has_goes = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_rad, ny_g, nx_g) ||
                       read_var_2d_or_3d_last(ncid, "ir_bt", goes_rad, ny_g, nx_g);
            has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                      read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                      read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
            nc_close(ncid);
        }
    }

    const int ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const double lx = nx * grid.cfg.dx, ly = ny * grid.cfg.dy;
    const bool primary_ok = has_lat && has_lon && (has_goes || has_dbz);

    // Helper: nearest index in monotone ascending or descending 1D coordinate vector
    auto find_nearest_1d = [](const std::vector<float>& vec, float v, float pad) -> int {
        const int n = static_cast<int>(vec.size());
        if (n < 2) return -1;
        const bool asc = (vec.front() < vec.back());
        const float vmin = asc ? vec.front() : vec.back();
        const float vmax = asc ? vec.back() : vec.front();
        if (v < vmin - pad || v > vmax + pad) return -1;
        int idx = 0;
        if (asc) {
            auto it = std::lower_bound(vec.begin(), vec.end(), v);
            idx = static_cast<int>(it - vec.begin());
            if (idx >= n) idx = n - 1;
            else if (idx > 0 && std::abs(vec[idx - 1] - v) < std::abs(vec[idx] - v)) --idx;
        } else {
            auto it = std::lower_bound(vec.begin(), vec.end(), v, std::greater<float>{});
            idx = static_cast<int>(it - vec.begin());
            if (idx >= n) idx = n - 1;
            else if (idx > 0 && std::abs(vec[idx - 1] - v) < std::abs(vec[idx] - v)) --idx;
        }
        return idx;
    };

    HostView2D<Real> h_lat_grid, h_lon_grid;
    auto ensure_grid_latlon = [&]() {
        if (h_lat_grid.size() == 0) {
            h_lat_grid = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
            h_lon_grid = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        }
    };

    bool any_echo_loaded = false;
    std::vector<uint8_t> mk_buf(static_cast<size_t>(ny) * static_cast<size_t>(nx), uint8_t(0));

    if (primary_ok) {
        const int ny_src = has_goes ? ny_g : ny_r;
        const int nx_src = has_goes ? nx_g : nx_r;
        const bool is_1d_ll = (lat_vec.size() == static_cast<size_t>(ny_src) &&
                               lon_vec.size() == static_cast<size_t>(nx_src));
        const bool is_2d_ll = (lat_vec.size() == static_cast<size_t>(ny_src) * static_cast<size_t>(nx_src) &&
                               lon_vec.size() == static_cast<size_t>(ny_src) * static_cast<size_t>(nx_src));
        if (is_1d_ll || is_2d_ll) {
            if (has_goes) {
                goes_ir_bt_out = View2D<float>("cloud.goes_bt", ny, nx);
                auto h_bt = Kokkos::create_mirror_view(goes_ir_bt_out);
                Kokkos::deep_copy(h_bt, -9999.0f);
                for (int j = 0; j < ny_g; ++j) {
                    for (int i = 0; i < nx_g; ++i) {
                        const size_t id2 = static_cast<size_t>(j) * nx_g + i;
                        const float bt = goes_rad[id2];
                        if (!std::isfinite(bt) || bt < 150.0f || bt > 340.0f) continue;
                        const double lat = is_2d_ll ? lat_vec[id2] : lat_vec[j];
                        const double lon = is_2d_ll ? lon_vec[id2] : lon_vec[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) h_bt(ej, ei) = bt;
                    }
                }
                // 1D lat/lon inverse gap-fill so LCC projection never leaves checkerboard holes in GOES-IR BT
                if (is_1d_ll && ny_g >= 2 && nx_g >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
                    const float dlon_pad = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            if (h_bt(ej, ei) > -9000.0f) continue;
                            const int jr = find_nearest_1d(lat_vec, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(lon_vec, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr < 0 || ir < 0) continue;
                            const float bt = goes_rad[static_cast<size_t>(jr) * nx_g + ir];
                            if (std::isfinite(bt) && bt >= 150.0f && bt <= 340.0f) h_bt(ej, ei) = bt;
                        }
                    }
                }
                Kokkos::deep_copy(goes_ir_bt_out, h_bt);
            }

            if (has_dbz && nz_r > 0 && ny_r == ny_src && nx_r == nx_src) {
                any_echo_loaded = true;
                std::vector<uint8_t> src_echo(static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r), uint8_t(0));
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        float col_max = -9999.0f;
                        for (int k = 0; k < nz_r; ++k) {
                            const float z = dbz_rad[(static_cast<size_t>(k) * ny_r + j) * nx_r + i];
                            if (std::isfinite(z) && z > col_max && z < 900.0f) col_max = z;
                        }
                        if (col_max < 10.0f) continue;
                        const size_t id2 = static_cast<size_t>(j) * nx_r + i;
                        src_echo[id2] = uint8_t(1);
                        const double lat = is_2d_ll ? lat_vec[id2] : lat_vec[j];
                        const double lon = is_2d_ll ? lon_vec[id2] : lon_vec[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) {
                            mk_buf[static_cast<size_t>(ej) * nx + ei] = uint8_t(1);
                        }
                    }
                }
                // 1D lat/lon inverse gap-fill so CloudDA never punches holes through MRMS storms
                if (is_1d_ll && ny_r >= 2 && nx_r >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
                    const float dlon_pad = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            const size_t cid = static_cast<size_t>(ej) * nx + ei;
                            if (mk_buf[cid] != 0) continue;
                            const int jr = find_nearest_1d(lat_vec, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(lon_vec, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr >= 0 && ir >= 0 && src_echo[static_cast<size_t>(jr) * nx_r + ir] != 0) {
                                mk_buf[cid] = uint8_t(1);
                            }
                        }
                    }
                }
            }
        }
    }

    // Optional union with fused_radar_path (Pass B CMRA / multi-radar analysis) echo mask
    if (!fused_radar_path.empty()) {
        std::vector<float> flat_v, flon_v, fdbz_v;
        int fnz = 0, fny = 0, fnx = 0;
        bool f_ok = false;
        {
            std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
            int ncid = -1;
            if (nc_open(fused_radar_path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
                const bool fl = read_var_float_opt(ncid, "lat", flat_v) ||
                                read_var_float_opt(ncid, "latitude", flat_v);
                const bool fn = read_var_float_opt(ncid, "lon", flon_v) ||
                                read_var_float_opt(ncid, "longitude", flon_v);
                const bool fd = read_var_3d_or_4d_last(ncid, "reflectivity", fdbz_v, fnz, fny, fnx) ||
                                read_var_3d_or_4d_last(ncid, "DBZH", fdbz_v, fnz, fny, fnx) ||
                                read_var_3d_or_4d_last(ncid, "dbz", fdbz_v, fnz, fny, fnx);
                nc_close(ncid);
                f_ok = fl && fn && fd && fnz > 0 && fny > 0 && fnx > 0;
            }
        }
        if (f_ok) {
            const bool f_1d = (flat_v.size() == static_cast<size_t>(fny) &&
                               flon_v.size() == static_cast<size_t>(fnx));
            const bool f_2d = (flat_v.size() == static_cast<size_t>(fny) * static_cast<size_t>(fnx) &&
                               flon_v.size() == static_cast<size_t>(fny) * static_cast<size_t>(fnx));
            if (f_1d || f_2d) {
                any_echo_loaded = true;
                std::vector<uint8_t> f_src(static_cast<size_t>(fny) * static_cast<size_t>(fnx), uint8_t(0));
                for (int j = 0; j < fny; ++j) {
                    for (int i = 0; i < fnx; ++i) {
                        float col_max = -9999.0f;
                        for (int k = 0; k < fnz; ++k) {
                            const float z = fdbz_v[(static_cast<size_t>(k) * fny + j) * fnx + i];
                            if (std::isfinite(z) && z > col_max && z < 900.0f) col_max = z;
                        }
                        if (col_max < 10.0f) continue;
                        const size_t id2 = static_cast<size_t>(j) * fnx + i;
                        f_src[id2] = uint8_t(1);
                        const double lat = f_2d ? flat_v[id2] : flat_v[j];
                        const double lon = f_2d ? flon_v[id2] : flon_v[i];
                        double xc = 0.0, yc = 0.0;
                        grid.proj.latlon_to_xy(lat, lon, xc, yc);
                        const int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
                        const int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
                        if (ei >= 0 && ei < nx && ej >= 0 && ej < ny) {
                            mk_buf[static_cast<size_t>(ej) * nx + ei] = uint8_t(1);
                        }
                    }
                }
                if (f_1d && fny >= 2 && fnx >= 2) {
                    ensure_grid_latlon();
                    const float dlat_pad = std::abs(flat_v[1] - flat_v[0]) * 1.5f;
                    const float dlon_pad = std::abs(flon_v[1] - flon_v[0]) * 1.5f;
                    for (int ej = 0; ej < ny; ++ej) {
                        for (int ei = 0; ei < nx; ++ei) {
                            const size_t cid = static_cast<size_t>(ej) * nx + ei;
                            if (mk_buf[cid] != 0) continue;
                            const int jr = find_nearest_1d(flat_v, static_cast<float>(h_lat_grid(ej + ng, ei + ng)), dlat_pad);
                            const int ir = find_nearest_1d(flon_v, static_cast<float>(h_lon_grid(ej + ng, ei + ng)), dlon_pad);
                            if (jr >= 0 && ir >= 0 && f_src[static_cast<size_t>(jr) * fnx + ir] != 0) {
                                mk_buf[cid] = uint8_t(1);
                            }
                        }
                    }
                }
            }
        }
    }

    if (any_echo_loaded) {
        radar_echo_mask_out = View2D<uint8_t>("cloud.echo_mask", ny, nx);
        auto h_mk = Kokkos::create_mirror_view(radar_echo_mask_out);
        Kokkos::deep_copy(h_mk, uint8_t(0));
        // 2-cell dilation around every assimilated storm cell so CloudDA never erodes storm edges
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                if (mk_buf[static_cast<size_t>(ej) * nx + ei] == 0) continue;
                const int j0 = std::max(0, ej - 2), j1 = std::min(ny - 1, ej + 2);
                const int i0 = std::max(0, ei - 2), i1 = std::min(nx - 1, ei + 2);
                for (int jj = j0; jj <= j1; ++jj) {
                    for (int ii = i0; ii <= i1; ++ii) {
                        h_mk(jj, ii) = uint8_t(1);
                    }
                }
            }
        }
        Kokkos::deep_copy(radar_echo_mask_out, h_mk);
    }

    return (has_goes || any_echo_loaded);
#else
    (void)path; (void)grid; (void)goes_ir_bt_out; (void)radar_echo_mask_out; (void)fused_radar_path;
    return false;
#endif
}

// ============================================================================
// Backend-Agnostic Fused Multi-Radar CF-1.10 NetCDF-4 Assimilation & Spin-Up
// ============================================================================
bool load_fused_radar_obs(const std::string& path,
                          const Grid& grid,
                          const FusedRadarConfig& rcfg,
                          std::vector<da::Observation>& obs_out) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> u_rad, v_rad, w_rad, sup_rad, dbz_rad;
    int nz_u = 0, ny_u = 0, nx_u = 0;
    int nz_v = 0, ny_v = 0, nx_v = 0;
    int nz_w = 0, ny_w = 0, nx_w = 0;
    int nz_s = 0, ny_s = 0, nx_s = 0;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    bool has_z = false, has_lat = false, has_lon = false;
    bool has_u = false, has_v = false, has_w = false, has_sup = false, has_dbz = false;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO IO] Failed to open fused radar file: " << path << "\n";
            return false;
        }

        has_z = read_var_float_opt(ncid, "z", z_vec) ||
                read_var_float_opt(ncid, "altitude", z_vec) ||
                read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);

        has_u   = read_var_3d_or_4d_last(ncid, "u", u_rad, nz_u, ny_u, nx_u);
        has_v   = read_var_3d_or_4d_last(ncid, "v", v_rad, nz_v, ny_v, nx_v);
        has_w   = read_var_3d_or_4d_last(ncid, "w", w_rad, nz_w, ny_w, nx_w);
        has_sup = read_var_3d_or_4d_last(ncid, "support_class", sup_rad, nz_s, ny_s, nx_s);
        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon) {
        std::cerr << "[ECHO IO] Fused radar file missing z/lat/lon coordinates: " << path << "\n";
        return false;
    }

    const int hs = std::max(1, rcfg.horiz_stride);
    const int vs = std::max(1, rcfg.vert_stride);
    const double lx = grid.cfg.nx * grid.cfg.dx;
    const double ly = grid.cfg.ny * grid.cfg.dy;

    auto get_latlon = [&](int ny, int nx, int j, int i, double& lat, double& lon) -> bool {
        const size_t n2_g = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        if (lat_vec.size() == n2_g && lon_vec.size() == n2_g) {
            size_t idx = static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
            lat = lat_vec[idx];
            lon = lon_vec[idx];
            return true;
        }
        if (lat_vec.size() == static_cast<size_t>(ny) && lon_vec.size() == static_cast<size_t>(nx)) {
            lat = lat_vec[j];
            lon = lon_vec[i];
            return true;
        }
        return false;
    };

    auto pixel_xy = [&](int ny, int nx, int j, int i, double& xm, double& ym, double& lon) -> bool {
        double lat = 0.0;
        if (!get_latlon(ny, nx, j, i, lat, lon)) return false;
        double xc = 0.0, yc = 0.0;
        grid.proj.latlon_to_xy(lat, lon, xc, yc);
        xm = xc + 0.5 * lx;
        ym = yc + 0.5 * ly;
        return (xm >= 0.0 && xm <= lx && ym >= 0.0 && ym <= ly);
    };

    // 1a. Box-averaged 3D fused-radar horizontal wind superobs (RadarU3D, RadarV3D)
    const bool uv_ok = rcfg.assimilate_uv && has_u && has_v &&
                       nz_u > 0 && ny_u > 0 && nx_u > 0 &&
                       nz_u == nz_v && ny_u == ny_v && nx_u == nx_v;
    if (uv_ok) {
        const bool has_sup_uv = (has_sup && nz_s == nz_u && ny_s == ny_u && nx_s == nx_u);
        for (int k = 0; k < nz_u; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_u; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_u);
                for (int i0 = 0; i0 < nx_u; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_u);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_val = 0, n_sup2 = 0;
                    double sum_xm = 0.0, sum_ym = 0.0;
                    double u0 = 0.0, v0 = 0.0, sum_du = 0.0, sum_du2 = 0.0, sum_dv = 0.0, sum_dv2 = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_u + j) * nx_u + i;
                            const int sup = has_sup_uv ? static_cast<int>(std::lround(sup_rad[id])) : 2;
                            if (sup <= 0 || !is_valid_radar_val(u_rad[id]) || !is_valid_radar_val(v_rad[id])) continue;
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_u, nx_u, j, i, xm, ym, lon)) continue;
                            double ug = static_cast<double>(u_rad[id]);
                            double vg = static_cast<double>(v_rad[id]);
                            if (grid.cfg.enable_map_factors) {
                                Real ur = Real(0.0), vr = Real(0.0);
                                grid.proj.earth_to_grid_wind(static_cast<Real>(ug), static_cast<Real>(vg), lon, ur, vr);
                                ug = static_cast<double>(ur);
                                vg = static_cast<double>(vr);
                            }
                            if (n_val == 0) { u0 = ug; v0 = vg; }
                            const double du = ug - u0, dv = vg - v0;
                            sum_du += du; sum_du2 += du * du;
                            sum_dv += dv; sum_dv2 += dv * dv;
                            sum_xm += xm; sum_ym += ym;
                            if (sup >= 2) ++n_sup2;
                            ++n_val;
                        }
                    }
                    if (n_val < min_val) continue;
                    const double inv_n = 1.0 / static_cast<double>(n_val);
                    const double u_bar = u0 + sum_du * inv_n;
                    const double v_bar = v0 + sum_dv * inv_n;
                    const double var_u = (n_val > 1) ? std::max(0.0, (sum_du2 - sum_du * sum_du * inv_n) / (n_val - 1)) : 0.0;
                    const double var_v = (n_val > 1) ? std::max(0.0, (sum_dv2 - sum_dv * sum_dv * inv_n) / (n_val - 1)) : 0.0;
                    const double sig_base = (2 * n_sup2 >= n_val) ? rcfg.sigma_uv_2plus : rcfg.sigma_uv_1dir;
                    const double sig_u = std::sqrt(sig_base * sig_base + var_u);
                    const double sig_v = std::sqrt(sig_base * sig_base + var_v);
                    const Real xm_bar = static_cast<Real>(sum_xm * inv_n);
                    const Real ym_bar = static_cast<Real>(sum_ym * inv_n);
                    obs_out.push_back(da::Observation{xm_bar, ym_bar, static_cast<Real>(zm),
                                                      static_cast<Real>(u_bar), static_cast<Real>(sig_u), Real(1.0),
                                                      static_cast<int>(da::ObsType::RadarU3D)});
                    obs_out.push_back(da::Observation{xm_bar, ym_bar, static_cast<Real>(zm),
                                                      static_cast<Real>(v_bar), static_cast<Real>(sig_v), Real(1.0),
                                                      static_cast<int>(da::ObsType::RadarV3D)});
                }
            }
        }
    }

    // 1b. Box-averaged 3D fused-radar vertical velocity superobs (W3D)
    if (rcfg.assimilate_w && has_w && nz_w > 0 && ny_w > 0 && nx_w > 0) {
        const bool has_sup_w = (has_sup && nz_s == nz_w && ny_s == ny_w && nx_s == nx_w);
        for (int k = 0; k < nz_w; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_w; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_w);
                for (int i0 = 0; i0 < nx_w; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_w);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_val = 0, n_sup2 = 0;
                    double sum_xm = 0.0, sum_ym = 0.0, w0 = 0.0, sum_dw = 0.0, sum_dw2 = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_w + j) * nx_w + i;
                            const int sup = has_sup_w ? static_cast<int>(std::lround(sup_rad[id])) : 2;
                            if (sup <= 0 || !is_valid_radar_val(w_rad[id])) continue;
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_w, nx_w, j, i, xm, ym, lon)) continue;
                            const double wg = static_cast<double>(w_rad[id]);
                            if (n_val == 0) w0 = wg;
                            const double dw = wg - w0;
                            sum_dw += dw; sum_dw2 += dw * dw;
                            sum_xm += xm; sum_ym += ym;
                            if (sup >= 2) ++n_sup2;
                            ++n_val;
                        }
                    }
                    if (n_val < min_val) continue;
                    const double inv_n = 1.0 / static_cast<double>(n_val);
                    const double w_bar = w0 + sum_dw * inv_n;
                    const double var_w = (n_val > 1) ? std::max(0.0, (sum_dw2 - sum_dw * sum_dw * inv_n) / (n_val - 1)) : 0.0;
                    const double sig_base = (2 * n_sup2 >= n_val) ? rcfg.sigma_w_2plus : rcfg.sigma_w_1dir;
                    const double sig_w = std::sqrt(sig_base * sig_base + var_w);
                    obs_out.push_back(da::Observation{static_cast<Real>(sum_xm * inv_n), static_cast<Real>(sum_ym * inv_n),
                                                      static_cast<Real>(zm), static_cast<Real>(w_bar),
                                                      static_cast<Real>(sig_w), Real(1.0),
                                                      static_cast<int>(da::ObsType::W3D)});
                }
            }
        }
    }

    // 2. Linear-Ze box-averaged reflectivity superobs (RadarDBZ) + sparse 0 dBZ no-precip superobs
    if (rcfg.assimilate_dbz && has_dbz && nz_r > 0 && ny_r > 0 && nx_r > 0) {
        const bool has_sup_r = (has_sup && nz_s == nz_r && ny_s == ny_r && nx_s == nx_r);
        const int clear_stride = std::max(hs, rcfg.clear_air_dbz_stride);
        const int r_clr = std::max(1, (clear_stride + hs - 1) / hs);
        for (int k = 0; k < nz_r; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            const double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j0 = 0; j0 < ny_r; j0 += hs) {
                const int j1 = std::min(j0 + hs, ny_r);
                for (int i0 = 0; i0 < nx_r; i0 += hs) {
                    const int i1 = std::min(i0 + hs, nx_r);
                    const int min_val = std::max(1, ((j1 - j0) * (i1 - i0) + 3) / 4);
                    int n_echo = 0, n_sup_cov = 0;
                    float max_box_dbz = -999.0f;
                    double sum_ze = 0.0, zd0 = 0.0, sum_dz = 0.0, sum_dz2 = 0.0;
                    double sum_xm_e = 0.0, sum_ym_e = 0.0, sum_xm_c = 0.0, sum_ym_c = 0.0;
                    for (int j = j0; j < j1; ++j) {
                        for (int i = i0; i < i1; ++i) {
                            double xm = 0.0, ym = 0.0, lon = 0.0;
                            if (!pixel_xy(ny_r, nx_r, j, i, xm, ym, lon)) continue;
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            const float zdbz = dbz_rad[id];
                            const bool valid_z = is_valid_radar_val(zdbz);
                            if (valid_z) max_box_dbz = std::max(max_box_dbz, zdbz);
                            if (has_sup_r && static_cast<int>(std::lround(sup_rad[id])) >= 1) {
                                sum_xm_c += xm; sum_ym_c += ym;
                                ++n_sup_cov;
                            }
                            if (valid_z && zdbz >= static_cast<float>(rcfg.min_dbz)) {
                                const double zd = static_cast<double>(zdbz);
                                if (n_echo == 0) zd0 = zd;
                                const double dz = zd - zd0;
                                sum_ze += std::pow(10.0, 0.1 * zd);
                                sum_dz += dz; sum_dz2 += dz * dz;
                                sum_xm_e += xm; sum_ym_e += ym;
                                ++n_echo;
                            }
                        }
                    }
                    if (n_echo >= min_val) {
                        const double inv_n = 1.0 / static_cast<double>(n_echo);
                        const double dbz_bar = 10.0 * std::log10(std::max(1.0e-6, sum_ze * inv_n));
                        const double var_z = (n_echo > 1) ? std::max(0.0, (sum_dz2 - sum_dz * sum_dz * inv_n) / (n_echo - 1)) : 0.0;
                        const double sig_z = std::sqrt(rcfg.sigma_dbz * rcfg.sigma_dbz + var_z);
                        obs_out.push_back(da::Observation{static_cast<Real>(sum_xm_e * inv_n), static_cast<Real>(sum_ym_e * inv_n),
                                                          static_cast<Real>(zm), static_cast<Real>(dbz_bar),
                                                          static_cast<Real>(sig_z), Real(1.0),
                                                          static_cast<int>(da::ObsType::RadarDBZ)});
                    } else if (rcfg.assimilate_clear_air_dbz && has_sup_r && n_echo == 0 &&
                               ((j0 / hs) % r_clr == 0) && ((i0 / hs) % r_clr == 0) &&
                               n_sup_cov >= min_val && max_box_dbz < 5.0f) {
                        const double inv_c = 1.0 / static_cast<double>(n_sup_cov);
                        obs_out.push_back(da::Observation{static_cast<Real>(sum_xm_c * inv_c), static_cast<Real>(sum_ym_c * inv_c),
                                                          static_cast<Real>(zm), Real(0.0),
                                                          static_cast<Real>(rcfg.sigma_clear_air_dbz), Real(1.0),
                                                          static_cast<int>(da::ObsType::RadarDBZ)});
                    }
                }
            }
        }
    }

    return true;
#else
    (void)path; (void)grid; (void)rcfg; (void)obs_out;
    return false;
#endif
}

bool apply_fused_radar_nudging(const std::string& path,
                               const Grid& grid,
                               const ReferenceState& ref,
                               const FusedRadarConfig& rcfg,
                               State& state) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> dbz_rad, zdr_rad, kdp_rad, rhohv_rad, goes_bt;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    int nz_d = 0, ny_d = 0, nx_d = 0;
    bool has_z = false, has_lat = false, has_lon = false;
    bool has_dbz = false, has_zdr = false, has_kdp = false, has_rhohv = false, has_goes = false;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;

        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) || read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) || read_var_float_opt(ncid, "longitude", lon_vec);

        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        has_zdr   = read_var_3d_or_4d_last(ncid, "zdr", zdr_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_kdp   = read_var_3d_or_4d_last(ncid, "kdp", kdp_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_rhohv = read_var_3d_or_4d_last(ncid, "rhohv", rhohv_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        int ny_g = 0, nx_g = 0;
        has_goes  = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_bt, ny_g, nx_g) ||
                    read_var_2d_or_3d_last(ncid, "goes_bt", goes_bt, ny_g, nx_g) ||
                    read_var_2d_or_3d_last(ncid, "ir_bt", goes_bt, ny_g, nx_g);
        has_goes  = has_goes && (ny_g == ny_r && nx_g == nx_r);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon || !has_dbz || nz_r <= 0 || ny_r <= 0 || nx_r <= 0) return false;
    has_goes = has_goes && (goes_bt.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    // Bin radar reflectivity, optional dual-pol, and MRMS+GOES clear-air mask onto ECHO's interior (nz, ny, nx) grid
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const double lx = nx * grid.cfg.dx;
    const double ly = ny * grid.cfg.dy;
    const Real w_nudge = static_cast<Real>(std::max(0.0, std::min(1.0, rcfg.nudge_weight)));

    auto h_zs    = grid.host_z_s();
    auto h_zw    = grid.host_z_w();
    auto h_thbar = ref.host_theta_bar();
    auto h_pibar = ref.host_pi_bar();
    auto h_rho   = ref.host_rho_bar();

    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_nc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
    auto h_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_nr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nr);
    auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    auto h_qir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni);
    const bool has_2cat      = state.has_p3_2cat();
    const bool has_3mom      = state.has_p3_3mom();
    const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
    HostView4D<StorageReal> h_qi2, h_qir2, h_bir2, h_ni2, h_zi1, h_zi2;
    if (has_2cat) {
        h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
        h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir2);
        h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir2);
        h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni2);
    }
    if (has_3mom) {
        h_zi1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi1);
    }
    if (has_3mom_cat2) {
        h_zi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi2);
    }

    // Map each radar cell onto nearest ECHO cell (keeping max reflectivity per cell).
    // e_dbz_raw tracks EVERY valid MRMS measurement (-150 < dbz < 900, including clear-air -99 dBZ)
    // for gentle two-sided hydrometeor damping inside confirmed MRMS coverage.
    const size_t n2_echo = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const size_t n_echo  = static_cast<size_t>(nz) * n2_echo;
    std::vector<float> e_dbz(n_echo, -9999.0f);
    std::vector<float> e_dbz_raw(n_echo, -9999.0f);
    std::vector<float> e_zdr(has_zdr ? n_echo : 0, 0.0f);
    std::vector<float> e_kdp(has_kdp ? n_echo : 0, 0.0f);
    std::vector<float> e_rho(has_rhohv ? n_echo : 0, 0.98f);

    // 2D column coverage & clear-air confirmation masks:
    //   dbz > -50         => precipitation echo present
    //   -150 < dbz <= -50 => valid MRMS clear-air coverage (convention: -99.0f)
    //   dbz <= -900       => outside MRMS coverage (-999.0f / -9999.0f)
    std::vector<uint8_t> col_mrms_cov(n2_echo, 0);
    std::vector<uint8_t> col_mrms_echo(n2_echo, 0);
    std::vector<float>   col_goes_bt(n2_echo, -9999.0f);
    // Track minimum valid MRMS radar beam height AGL per column so beam-overshot
    // low-level snowbands below the radar horizon are never wiped.
    std::vector<double>  col_mrms_zmin_agl(n2_echo, 1.0e9);

    const int nzr_eff = std::min(nz_r, static_cast<int>(z_vec.size()));
    double z_mrms_max = 0.0;
    for (int kr = 0; kr < nzr_eff; ++kr) {
        z_mrms_max = std::max(z_mrms_max, static_cast<double>(z_vec[kr]));
    }
    const bool is_1d_latlon = (lat_vec.size() == static_cast<size_t>(ny_r) &&
                               lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d_latlon = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                               lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));

    for (int j = 0; j < ny_r; ++j) {
        for (int i = 0; i < nx_r; ++i) {
            double lat = 0.0, lon = 0.0;
            if (is_2d_latlon) {
                size_t id2r = static_cast<size_t>(j) * nx_r + i;
                lat = lat_vec[id2r];
                lon = lon_vec[id2r];
            } else if (is_1d_latlon) {
                lat = lat_vec[j];
                lon = lon_vec[i];
            } else {
                continue;
            }
            double xc = 0.0, yc = 0.0;
            grid.proj.latlon_to_xy(lat, lon, xc, yc);
            int ei = static_cast<int>(std::floor((xc + 0.5 * lx) / grid.cfg.dx));
            int ej = static_cast<int>(std::floor((yc + 0.5 * ly) / grid.cfg.dy));
            if (ei < 0 || ei >= nx || ej < 0 || ej >= ny) continue;

            const size_t cid = static_cast<size_t>(ej) * nx + ei;
            if (has_goes) {
                float bt = goes_bt[static_cast<size_t>(j) * nx_r + i];
                if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                    if (col_goes_bt[cid] < 0.0f || bt < col_goes_bt[cid]) {
                        col_goes_bt[cid] = bt;
                    }
                }
            }

            Real z_sfc = h_zw(0, ej + ng, ei + ng);
            for (int kr = 0; kr < nzr_eff; ++kr) {
                size_t rid = (static_cast<size_t>(kr) * ny_r + j) * nx_r + i;
                float zdbz = dbz_rad[rid];
                if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                col_mrms_cov[cid] = 1;
                const double z_bin_agl = std::max(0.0, static_cast<double>(z_vec[kr]) - static_cast<double>(z_sfc));
                if (z_bin_agl < col_mrms_zmin_agl[cid]) col_mrms_zmin_agl[cid] = z_bin_agl;
                if (zdbz > -50.0f) {
                    col_mrms_echo[cid] = 1;
                }
                // MRMS 3D reflectivity levels z_vec[kr] are altitude MSL; skip underground radar bins
                if (z_vec[kr] < static_cast<double>(z_sfc) + 50.0) continue;

                // Find nearest ECHO vertical level in true MSL height h_zs
                int best_k = 0;
                double best_dz = 1.0e9;
                for (int ke = 0; ke < nz; ++ke) {
                    double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) - z_vec[kr]);
                    if (dz < best_dz) { best_dz = dz; best_k = ke; }
                }
                if (best_dz > 1200.0) continue;

                size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                if (zdbz > -150.0f && zdbz > e_dbz_raw[eid]) {
                    e_dbz_raw[eid] = zdbz;
                }
                if (zdbz < static_cast<float>(rcfg.min_dbz)) continue;
                if (zdbz > e_dbz[eid]) {
                    e_dbz[eid] = zdbz;
                    if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                    if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                    if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                }
            }
        }
    }

    // For 1D ascending rectilinear radar grids (e.g. MRMS 2 km), fill any unhit ECHO columns via nearest
    // radar pixel so clear-air masking has zero checkerboard gaps between 2 km lat/lon and LCC cells.
    if (is_1d_latlon && ny_r >= 2 && nx_r >= 2 &&
        lat_vec.front() < lat_vec.back() && lon_vec.front() < lon_vec.back()) {
        auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
        auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        const float dlat_max = std::abs(lat_vec[1] - lat_vec[0]) * 1.5f;
        const float dlon_max = std::abs(lon_vec[1] - lon_vec[0]) * 1.5f;
        for (int ej = 0; ej < ny; ++ej) {
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_mrms_cov[cid] != 0) continue;
                float la = static_cast<float>(h_lat(ej + ng, ei + ng));
                float lo = static_cast<float>(h_lon(ej + ng, ei + ng));
                if (la < lat_vec.front() - dlat_max || la > lat_vec.back() + dlat_max ||
                    lo < lon_vec.front() - dlon_max || lo > lon_vec.back() + dlon_max) {
                    continue;
                }
                auto it_y = std::lower_bound(lat_vec.begin(), lat_vec.end(), la);
                int jr = static_cast<int>(it_y - lat_vec.begin());
                if (jr >= ny_r) jr = ny_r - 1;
                else if (jr > 0 && std::abs(lat_vec[jr - 1] - la) < std::abs(lat_vec[jr] - la)) --jr;

                auto it_x = std::lower_bound(lon_vec.begin(), lon_vec.end(), lo);
                int ir = static_cast<int>(it_x - lon_vec.begin());
                if (ir >= nx_r) ir = nx_r - 1;
                else if (ir > 0 && std::abs(lon_vec[ir - 1] - lo) < std::abs(lon_vec[ir] - lo)) --ir;

                if (has_goes) {
                    float bt = goes_bt[static_cast<size_t>(jr) * nx_r + ir];
                    if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                        if (col_goes_bt[cid] < 0.0f || bt < col_goes_bt[cid]) {
                            col_goes_bt[cid] = bt;
                        }
                    }
                }
                const Real z_sfc = h_zw(0, ej + ng, ei + ng);
                for (int kr = 0; kr < nzr_eff; ++kr) {
                    const size_t rid = (static_cast<size_t>(kr) * ny_r + jr) * nx_r + ir;
                    float zdbz = dbz_rad[rid];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_mrms_cov[cid] = 1;
                    const double z_bin_agl = std::max(0.0, static_cast<double>(z_vec[kr]) - static_cast<double>(z_sfc));
                    if (z_bin_agl < col_mrms_zmin_agl[cid]) col_mrms_zmin_agl[cid] = z_bin_agl;
                    if (zdbz > -50.0f) {
                        col_mrms_echo[cid] = 1;
                    }
                    if (z_vec[kr] < static_cast<double>(z_sfc) + 50.0) continue;
                    int best_k = 0;
                    double best_dz = 1.0e9;
                    for (int ke = 0; ke < nz; ++ke) {
                        double dz = std::abs(static_cast<double>(h_zs(ke, ej + ng, ei + ng)) - z_vec[kr]);
                        if (dz < best_dz) { best_dz = dz; best_k = ke; }
                    }
                    if (best_dz <= 1200.0 && zdbz > -150.0f) {
                        const size_t eid = (static_cast<size_t>(best_k) * ny + ej) * nx + ei;
                        if (zdbz > e_dbz_raw[eid]) e_dbz_raw[eid] = zdbz;
                        if (zdbz >= static_cast<float>(rcfg.min_dbz) && zdbz > e_dbz[eid]) {
                            e_dbz[eid] = zdbz;
                            if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                            if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                            if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                        }
                    }
                }
            }
        }
    }

    // Vertically interpolate sparse MRMS levels (e.g. 10 heights) onto ALL interior ECHO k levels
    // between bracketing valid MRMS levels (linear in dBZ vs height z_s; preserves clear-air -99 outside echo).
    {
        const float min_dbz_f = static_cast<float>(rcfg.min_dbz);
        std::vector<int> hit_k;
        hit_k.reserve(static_cast<size_t>(nz));
        for (int ej = 0; ej < ny; ++ej) {
            const int gj = ej + ng;
            for (int ei = 0; ei < nx; ++ei) {
                const size_t cid = static_cast<size_t>(ej) * nx + ei;
                if (col_mrms_cov[cid] == 0) continue;
                const int gi = ei + ng;
                hit_k.clear();
                for (int ke = 0; ke < nz; ++ke) {
                    const size_t eid = (static_cast<size_t>(ke) * ny + ej) * nx + ei;
                    if (e_dbz_raw[eid] > -150.0f && e_dbz_raw[eid] < 900.0f) {
                        hit_k.push_back(ke);
                    }
                }
                if (hit_k.size() < 2u) continue;
                for (size_t idx = 0; idx + 1u < hit_k.size(); ++idx) {
                    const int ka = hit_k[idx];
                    const int kb = hit_k[idx + 1u];
                    if (kb <= ka + 1) continue;
                    const double za = static_cast<double>(h_zs(ka, gj, gi));
                    const double zb = static_cast<double>(h_zs(kb, gj, gi));
                    const double dz_ab = zb - za;
                    if (dz_ab <= 1.0 || dz_ab > 3500.0) continue;
                    const size_t eida = (static_cast<size_t>(ka) * ny + ej) * nx + ei;
                    const size_t eidb = (static_cast<size_t>(kb) * ny + ej) * nx + ei;
                    const float va = e_dbz_raw[eida];
                    const float vb = e_dbz_raw[eidb];
                    const bool echo_a = (va > -50.0f);
                    const bool echo_b = (vb > -50.0f);
                    for (int km = ka + 1; km < kb; ++km) {
                        const size_t eidm = (static_cast<size_t>(km) * ny + ej) * nx + ei;
                        if (echo_a && echo_b) {
                            const double zm = static_cast<double>(h_zs(km, gj, gi));
                            const float frac = static_cast<float>(std::max(0.0, std::min(1.0, (zm - za) / dz_ab)));
                            const float vm = (1.0f - frac) * va + frac * vb;
                            e_dbz_raw[eidm] = vm;
                            if (vm >= min_dbz_f) {
                                e_dbz[eidm] = vm;
                                if (has_zdr && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_zdr[eidm] = (1.0f - frac) * e_zdr[eida] + frac * e_zdr[eidb];
                                }
                                if (has_kdp && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_kdp[eidm] = (1.0f - frac) * e_kdp[eida] + frac * e_kdp[eidb];
                                }
                                if (has_rhohv && va >= min_dbz_f && vb >= min_dbz_f) {
                                    e_rho[eidm] = (1.0f - frac) * e_rho[eida] + frac * e_rho[eidb];
                                }
                            }
                        } else {
                            // Preserve confirmed clear-air (-99 dBZ) outside echo without creating false hydrometeors
                            e_dbz_raw[eidm] = -99.0f;
                        }
                    }
                }
            }
        }
    }

    // Helper: blended liquid/ice saturation mixing ratio (consistent with wet moistening below)
    auto calc_qsat_eff = [](double T_k, double p_pa) -> double {
        double tc = T_k - 273.15;
        double es_l = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
        double es_eff = es_l;
        if (T_k < 273.15) {
            double es_i = 611.2 * std::exp(21.875 * tc / std::max(30.0, T_k - 7.66));
            double fi = std::min(1.0, (273.15 - T_k) / 20.0);
            es_eff = (1.0 - fi) * es_l + fi * es_i;
        }
        return phys::eps_v * es_eff / std::max(100.0, p_pa - es_eff);
    };

    // Dual-pol aware exact P3 forward-inverse Z-q mapping (1-cat / 2-cat / 3M parity) +
    // gentle two-sided damping (w_down = 0.5) when dbz_mod > dbz_obs + 10 dBZ inside MRMS coverage
    auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
    const double w_nudge_d = static_cast<double>(w_nudge);
    const double w_down_d  = 0.5;
    const double inv_ne_f  = 1.0 / static_cast<double>(std::max(1, ne));
    size_t n_wet_cells = 0;
    size_t n_damped_cells = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                int gi = i + ng;
                size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                const float zdbz_raw = e_dbz_raw[eid];
                const float zdbz = e_dbz[eid];
                const bool is_wet = (zdbz >= static_cast<float>(rcfg.min_dbz));
                const bool is_mrms_cell = (zdbz_raw > -150.0f && zdbz_raw < 900.0f);
                if (!is_wet && !is_mrms_cell) continue;

                const double rho_a = std::max(0.1, static_cast<double>(h_rho(k, gj, gi)));
                const double pi_a  = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                const double p_pa  = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));

                if (is_wet) {
                    ++n_wet_cells;
                    const double ze = std::pow(10.0, 0.1 * static_cast<double>(zdbz));
                    double thp_m = 0.0, qv_m = 0.0;
                    for (int e = 0; e < ne; ++e) {
                        thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                        qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                    }
                    thp_m *= inv_ne_f;
                    qv_m  *= inv_ne_f;

                    for (int e = 0; e < ne; ++e) {
                        double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                        double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                        double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                        double qc_v  = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                        double nc_v  = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                        double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                        double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                        double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                        double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                        double zi1_v  = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                        double zi2_v  = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;

                        double dbz_mod = -30.0;
                        if (has_3mom) {
                            const double ql_v = qc_v + qr_v;
                            double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                            microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            if (has_2cat) {
                                ze_tot += has_3mom_cat2
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            }
                            dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                        } else {
                            dbz_mod = static_cast<double>(
                                has_2cat
                                    ? ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k))
                                    : ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(T_k)));
                        }

                        // Smooth rain-vs-ice partition across melting layer [271.15, 275.15 K]
                        // with Ze-conserving power split (f^(4/7)) and softened bright-band attenuation (0.35 max)
                        const double q_bg_tot = qr_v + qi_v + qi2_v;
                        const double w_nudge_eff =
                            (q_bg_tot < 1.0e-6 && w_nudge_d >= 0.64) ? std::max(w_nudge_d, 0.88) : w_nudge_d;

                        double f_rain = std::max(0.0, std::min(1.0, (T_k - 271.15) / 4.0));
                        const bool confirmed_heavy_rain =
                            (has_zdr && has_kdp && e_kdp[eid] > 0.5f && e_zdr[eid] > 0.8f && T_k > 268.0);
                        if (confirmed_heavy_rain) {
                            f_rain = std::max(f_rain, 0.85);
                        }
                        double bb_prox = 1.0 - std::min(1.0, std::abs(T_k - 273.15) / 2.0);
                        double ze_eff = confirmed_heavy_rain ? ze : (ze * (1.0 - 0.35 * bb_prox));

                        double qr_mp = 0.0, nr_mp = 0.0;
                        radar_p3::invert_ze_to_p3_rain(ze_eff, rho_a, qr_mp, nr_mp);
                        if (has_kdp && e_kdp[eid] > 0.3f && f_rain > 0.5) {
                            double qr_kdp = std::min(radar_p3::kQMaxHydrometeor,
                                                     1.4e-3 * std::pow(static_cast<double>(e_kdp[eid]), 0.85) / rho_a);
                            qr_mp = 0.5 * (qr_mp + qr_kdp);
                        }
                        const double f_rain_ze = (f_rain > 0.0) ? std::pow(f_rain, 4.0 / 7.0) : 0.0;
                        const double f_ice_ze  = (f_rain < 1.0) ? std::pow(1.0 - f_rain, 4.0 / 7.0) : 0.0;
                        double qr_tgt = f_rain_ze * qr_mp;

                        double f_rime = std::max(0.0, std::min(0.95, (static_cast<double>(zdbz) - 25.0) / 30.0));
                        double rho_rime = 300.0 + 500.0 * f_rime;
                        if (has_rhohv && e_rho[eid] < 0.94f && zdbz >= 45.0f) {
                            f_rime = std::max(f_rime, 0.85);
                            rho_rime = 800.0;
                        } else if (has_zdr && e_zdr[eid] > 0.5f && zdbz < 35.0f && T_k < 268.0) {
                            f_rime = std::min(f_rime, 0.15);
                            rho_rime = 120.0;
                        }
                        double qi_full = 0.0, ni_full = 0.0;
                        radar_p3::invert_ze_to_p3_ice(ze_eff, rho_a, f_rime, qi_full, ni_full,
                                                      rho_rime, T_k, qc_v + qr_v);
                        // Factor out the 3M cold-anvil reflectivity taper (T < -10 C) during inversion checks
                        // and cap cold-snow mass inflation to <= 1.25x while leaving warm/rimed cores intact.
                        if (qi_full > radar_p3::kQTiny && f_rain < 1.0) {
                            const double qi_init = qi_full;
                            const double dT_anvil = std::max(-40.0, std::min(0.0, T_k - 263.15));
                            const double t_fac_3m = (1.0 - f_rime) * std::exp(0.15 * dT_anvil) + f_rime;
                            const double qi_cold_cap = (T_k < 263.15 && f_rime < 0.5)
                                                           ? std::min(radar_p3::kQMaxHydrometeor, 1.25 * qi_init)
                                                           : radar_p3::kQMaxHydrometeor;
                            for (int ic = 0; ic < 2; ++ic) {
                                const double ni_chk  = radar_p3::diagnose_p3_ni(qi_full, rho_a, f_rime);
                                const double qir_chk = f_rime * qi_full;
                                const double bir_chk = qir_chk / std::max(50.0, rho_rime);
                                const double ze_chk_raw = has_3mom
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                          static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                          static_cast<Real>(ni_chk),
                                          static_cast<Real>(radar_p3::diagnose_p3_zi(qi_full, qir_chk, bir_chk, ni_chk, f_rime)),
                                          static_cast<Real>(T_k), static_cast<Real>(qc_v + qr_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                          static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                          static_cast<Real>(ni_chk), static_cast<Real>(T_k),
                                          static_cast<Real>(qc_v + qr_v));
                                const double ze_chk = has_3mom ? (ze_chk_raw / std::max(1.0e-3, t_fac_3m)) : ze_chk_raw;
                                if (ze_chk > 1.0e-3 && ze_chk < 0.96 * ze_eff) {
                                    const double scale_q_max = (w_nudge_d >= 0.64) ? 2.2 : 1.65;
                                    const double scale_q = std::min(scale_q_max, std::pow(ze_eff / ze_chk, 0.65));
                                    qi_full = std::min(qi_cold_cap, qi_full * scale_q);
                                } else {
                                    break;
                                }
                            }
                        }
                        double qi_tgt = f_ice_ze * qi_full;

                        radar_p3::nudge_p3_rain(qr_v, nr_v, qr_tgt, w_nudge_eff, rho_a);
                        if (has_2cat) {
                            radar_p3::nudge_p3_ice_2cat(qi_v, qir_v, bir_v, ni_v, zi1_v,
                                                        qi2_v, qir2_v, bir2_v, ni2_v, zi2_v,
                                                        qi_tgt, f_rime, rho_rime, w_nudge_eff, rho_a, has_3mom);
                        } else {
                            const double qi_pre = qi_v;
                            radar_p3::nudge_p3_ice(qi_v, qir_v, bir_v, ni_v, qi_tgt, f_rime, rho_rime, w_nudge_eff, rho_a);
                            if (has_3mom && qi_v > qi_pre) {
                                zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, f_rime);
                            }
                        }

                        // Gentle two-sided damping (w_down = 0.5) when model exceeds obs by > 10 dBZ
                        if (dbz_mod > static_cast<double>(zdbz) + 10.0) {
                            radar_p3::damp_p3_rain(qr_v, nr_v, qr_tgt, w_down_d, rho_a);
                            if (has_2cat) {
                                const double q_tot = qi_v + qi2_v;
                                if (q_tot > qi_tgt && q_tot > radar_p3::kQTiny) {
                                    const double frac1 = qi_v / q_tot;
                                    const double frac2 = qi2_v / q_tot;
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt * frac1, w_down_d, rho_a, has_3mom);
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_tgt * frac2, w_down_d, rho_a, has_3mom_cat2);
                                }
                            } else {
                                radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt, w_down_d, rho_a, has_3mom);
                            }
                            if (e == 0) ++n_damped_cells;
                        }

                        // Gate updraft qc seeding on under-developed background precip so mature
                        // warm-leg cores are not repeatedly re-seeded on top of existing cloud/hydrometeors.
                        if (q_bg_tot < 0.5 * (qr_tgt + qi_tgt)) {
                            radar_p3::seed_updraft_qc(qc_v, nc_v, qr_tgt, qi_tgt, static_cast<double>(zdbz),
                                                      T_k, z_agl, 0.0, w_nudge_eff);
                        }

                        h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                        h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                        h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                        h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                        h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                        h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                        h_qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc_v));
                        h_nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc_v));
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                            h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                            h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                            h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                        }
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                    }

                    // Aloft-only spread-preserving core moisture nudging (z_agl >= 600 m, dBZ >= 25 -> 0.96*qsat_eff)
                    // + stratiform shield qv floor (z_agl >= 1500 m, 15 <= dBZ < 28 -> 0.84..0.90*qsat_eff)
                    // scaled by rcfg.stratiform_qv_weight (default < 0 -> legacy w_nudge >= 0.75 ? 1 : 0).
                    const double T_m    = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m) * pi_a;
                    const double qsat_m = calc_qsat_eff(T_m, p_pa);
                    const double w_core_qv = (rcfg.core_qv_weight >= 0.0)
                                                 ? std::min(1.0, rcfg.core_qv_weight)
                                                 : w_nudge_d;
                    double dqv = radar_p3::compute_core_qv_increment(
                        qv_m, qsat_m, z_agl, static_cast<double>(zdbz), w_core_qv);
                    const double w_strat_qv = (rcfg.stratiform_qv_weight >= 0.0)
                                                  ? std::min(1.0, rcfg.stratiform_qv_weight)
                                                  : ((w_nudge_d >= 0.75) ? 1.0 : 0.0);
                    if (w_strat_qv > 0.0 && z_agl >= 1500.0 && zdbz >= 15.0f && zdbz < 28.0f) {
                        const double s_sh = std::max(0.0, std::min(1.0, (static_cast<double>(zdbz) - 15.0) / 13.0));
                        const double qv_strat_flr = (0.84 + 0.06 * s_sh) * qsat_m;
                        if (qv_m + dqv < qv_strat_flr) {
                            dqv = std::max(dqv, w_strat_qv * (qv_strat_flr - qv_m));
                        }
                    }
                    if (dqv > 0.0) {
                        const Real dqv_r = static_cast<Real>(dqv);
                        for (int e = 0; e < ne; ++e) h_qv(e, k, gj, gi) += dqv_r;
                    }
                } else {
                    // Valid MRMS pixel below min_dbz (weak echo or clear-air): gently damp spurious model storms (> dbz_obs + 10 dBZ)
                    const double dbz_obs_eff = std::max(0.0, static_cast<double>(zdbz_raw));
                    const size_t cid_d = static_cast<size_t>(j) * nx + i;
                    // Restored warm-clear IR gate (>= ts_col - 9.0 K; no upper bound so nocturnal
                    // inversion clear sky where GOES BT > T_skin is dried cleanly).
                    const float ts_col_d = static_cast<float>(h_tskin(0, gj, gi));
                    const bool ts_valid_d = std::isfinite(ts_col_d) && ts_col_d > 180.0f && ts_col_d < 340.0f;
                    const bool goes_warm_clr =
                        has_goes && (col_goes_bt[cid_d] > 160.0f) && (col_goes_bt[cid_d] < 340.0f) &&
                        (ts_valid_d ? (col_goes_bt[cid_d] >= ts_col_d - 9.0f)
                                    : (col_goes_bt[cid_d] >= 260.0f));
                    for (int e = 0; e < ne; ++e) {
                        double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                        double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                        double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                        double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                        double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                        double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                        double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                        if (qr_v <= radar_p3::kQTiny && qi_v <= radar_p3::kQTiny && qi2_v <= radar_p3::kQTiny) continue;
                        const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        double zi1_v = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                        double zi2_v = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                        double dbz_mod = -30.0;
                        if (has_3mom) {
                            const double ql_v = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi))) + qr_v;
                            double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                            microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            if (has_2cat) {
                                ze_tot += has_3mom_cat2
                                    ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                    : ensemble::compute_p3_ice_ze_mm6_m3(
                                          static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k), static_cast<Real>(ql_v));
                            }
                            dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                        } else {
                            dbz_mod = static_cast<double>(
                                has_2cat
                                    ? ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                          static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                          static_cast<Real>(T_k))
                                    : ensemble::compute_p3_reflectivity_dbz(
                                          static_cast<Real>(rho_a),
                                          static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                          static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                          static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                          static_cast<Real>(T_k)));
                        }
                        // Split-3: In !is_wet halo/clear-air cells, smoothly ramp downward damping
                        // over +3..+8 dBZ excess -> w_down = 0.55..0.85 (while keeping is_wet at +10 dBZ / 0.50).
                        // For cold-anvil unrimed cirrus (T < 253 K, !goes_warm_clr), cap qi to 12 dBZ equiv
                        // so cirrus SW/LW optics are preserved while >= 15 dBZ false alarms are eliminated.
                        const double exc_dbz = dbz_mod - dbz_obs_eff;
                        if (exc_dbz <= 3.0) continue;
                        const double f_halo = std::max(0.0, std::min(1.0, (exc_dbz - 3.0) / 5.0));
                        const double w_down_halo = 0.55 + 0.30 * f_halo;
                        radar_p3::damp_p3_rain(qr_v, nr_v, 0.0, w_down_halo, rho_a);
                        const bool damp_qi1_full = (goes_warm_clr || T_k >= 268.15);
                        const bool damp_qi2_full = has_2cat && (goes_warm_clr || T_k >= 263.15 || qir2_v > 0.15 * qi2_v);
                        if (damp_qi1_full) {
                            radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, 0.0, w_down_halo, rho_a, has_3mom);
                        } else if (qi_v > radar_p3::kQTiny) {
                            // Cold GOES cloud confirmed: strip excess rime (graupel reflectivity) and cap
                            // unrimed cloud ice to 12 dBZ without punching circular NEXRAD holes in IR13.
                            // Preserve existing cirrus ni (never crash high-ni cirrus to snow kN0Snow=4e6).
                            if (qir_v > 0.05 * qi_v) {
                                const double keep_r = 1.0 - w_down_halo;
                                qir_v = std::max(0.0, qir_v * keep_r);
                                bir_v = std::max(0.0, bir_v * keep_r);
                                const double fr_new = std::max(0.0, std::min(1.0, qir_v / qi_v));
                                ni_v = std::max(ni_v, radar_p3::diagnose_p3_ni(qi_v, rho_a, fr_new));
                                if (has_3mom) zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, fr_new);
                            }
                            if (dbz_mod > 14.0) {
                                double qi_cap = 0.0, ni_cap = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                if (qi_v > qi_cap) {
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_cap, 0.80, rho_a, has_3mom);
                                }
                            }
                        }
                        if (has_2cat) {
                            if (damp_qi2_full) {
                                radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, 0.0, w_down_halo, rho_a, has_3mom_cat2);
                            } else if (dbz_mod > 14.0 && qi2_v > radar_p3::kQTiny) {
                                double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                if (qi2_v > qi_cap2) {
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_cap2, 0.80, rho_a, has_3mom_cat2);
                                }
                            }
                        }
                        h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                        h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                        h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                        h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                        h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                        h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                            h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                            h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                            h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                        }
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                        if (e == 0) ++n_damped_cells;
                    }
                }
            }
        }
    }

    // MRMS + GOES clear-air drying: strictly gated to confirmed MRMS clear-air (-150 < dbz <= -50,
    // NEVER -9999 no-coverage).
    //   - Warm GOES IR (bt >= T_skin - 10 K): zero all hydrometeors & cap qv aloft (z_agl >= clear_air_z_min_m).
    //   - Cold GOES cirrus (bt < T_skin - 10 K): remove sub-anvil precipitation (qr + rimed qi/qi2)
    //     while preserving unrimed high cirrus qi above T < 253 K, cloud water qc, and qv!
    const double z_clear_top = (z_mrms_max > 500.0) ? (z_mrms_max + 2000.0) : 12000.0;
    const double z_clear_min = std::max(0.0, rcfg.clear_air_z_min_m);
    const double rh_clear_cap = std::max(0.5, std::min(1.0, rcfg.clear_air_qv_cap_rh));
    size_t n_mrms_cov_cols = 0;
    size_t n_clear_cols    = 0;
    size_t n_subanvil_cols = 0;
    for (int j = 0; j < ny; ++j) {
        int gj = j + ng;
        for (int i = 0; i < nx; ++i) {
            int gi = i + ng;
            const size_t cid = static_cast<size_t>(j) * nx + i;
            if (col_mrms_cov[cid] == 0) continue;
            ++n_mrms_cov_cols;
            if (col_mrms_echo[cid] != 0) continue;
            const float ts_col = static_cast<float>(h_tskin(0, gj, gi));
            const bool ts_valid = std::isfinite(ts_col) && ts_col > 180.0f && ts_col < 340.0f;
            const bool goes_valid_c = has_goes && (col_goes_bt[cid] > 160.0f) && (col_goes_bt[cid] < 340.0f);
            if (!goes_valid_c) continue;
            // Restored warm-clear IR gate (>= ts_col - 9.0 K; no upper bound so nocturnal
            // inversion clear sky is dried cleanly).
            const bool warm_clear = ts_valid
                ? (col_goes_bt[cid] >= ts_col - 9.0f)
                : (col_goes_bt[cid] >= 260.0f);
            const double z_beam_floor = (col_mrms_zmin_agl[cid] < 1.0e8)
                                            ? std::max(0.0, col_mrms_zmin_agl[cid] - 250.0)
                                            : 0.0;
            const Real z_sfc = h_zw(0, gj, gi);

            if (warm_clear) {
                ++n_clear_cols;
                for (int k = 0; k < nz; ++k) {
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - z_sfc);
                    if (z_agl > z_clear_top) break;
                    double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                    double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                    for (int e = 0; e < ne; ++e) {
                        h_qc(e, k, gj, gi)  = StorageReal(0.0f);
                        h_nc(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qr(e, k, gj, gi)  = StorageReal(0.0f);
                        h_nr(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                        h_qir(e, k, gj, gi) = StorageReal(0.0f);
                        h_bir(e, k, gj, gi) = StorageReal(0.0f);
                        h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                        if (has_2cat) {
                            h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                            h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                            h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                            h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                        }
                        if (z_agl >= z_clear_min) {
                            double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                            Real q_cap = static_cast<Real>(rh_clear_cap * calc_qsat_eff(T_k, p_pa));
                            if (h_qv(e, k, gj, gi) > q_cap) {
                                h_qv(e, k, gj, gi) = q_cap;
                            }
                        }
                    }
                }
            } else {
                // Cold GOES cirrus (bt < T_skin - 10 K) over MRMS-confirmed clear air (-150 < dbz <= -50):
                // strip sub-anvil precip (qr + rimed qi/qi2) while preserving high unrimed cirrus (T < 253 K) & qc/qv!
                ++n_subanvil_cols;
                for (int k = 0; k < nz; ++k) {
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - z_sfc);
                    if (z_agl > z_clear_top) break;
                    const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                    const bool below_high_beam = (z_beam_floor > 1500.0 && z_agl < z_beam_floor);
                    // Respect far-range / terrain radar horizon for BOTH warm rain and snow:
                    // an overshooting NEXRAD beam at 5-7 km MSL cannot observe low-level maritime
                    // frontal rain (0-3 km) any more than it can observe low-level snow.
                    if (below_high_beam) continue;
                    for (int e = 0; e < ne; ++e) {
                        const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        const double qr_pre = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                        h_qr(e, k, gj, gi) = StorageReal(0.0f);
                        h_nr(e, k, gj, gi) = StorageReal(0.0f);
                        // Where low-level radar confirms clear air above the PBL (z_agl >= 800 m) and
                        // the model had warm false rain (T >= 268.15 K, qr > 1e-5), gently attenuate warm qc
                        // and cap qv at 0.92 * qsat to prevent immediate false-rain re-nucleation.
                        if (T_k >= 268.15 && qr_pre > 1.0e-5 && z_agl >= std::max(800.0, z_clear_min)) {
                            const double qc_pre = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                            if (qc_pre > 0.0) {
                                h_qc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * qc_pre));
                                const double nc_pre = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                if (nc_pre > 0.0) {
                                    h_nc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * nc_pre));
                                }
                            }
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            const Real q_cap = static_cast<Real>(0.92 * calc_qsat_eff(T_k, p_pa));
                            if (h_qv(e, k, gj, gi) > q_cap) {
                                h_qv(e, k, gj, gi) = q_cap;
                            }
                        }
                        const double qi1_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                        const double qir1_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                        if (qi1_v > radar_p3::kQTiny && T_k >= 268.15) {
                            // Melting-zone sub-anvil ice (T >= -5 C): strip precipitating ice; qc remains intact.
                            h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                            h_qir(e, k, gj, gi) = StorageReal(0.0f);
                            h_bir(e, k, gj, gi) = StorageReal(0.0f);
                            h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                            if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                        } else if (qi1_v > radar_p3::kQTiny) {
                            // Confirmed cold GOES frontal/anvil cloud over MRMS clear air (T < -5 C):
                            // derime precipitating graupel (qir > 5% qi -> 0) and cap unrimed cloud ice
                            // to 12 dBZ equiv while preserving existing cirrus ni (optical depth & fallspeed).
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                            double qi_cap = 0.0, ni_cap = 0.0;
                            radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                            const bool needs_derime = (qir1_v > 0.05 * qi1_v);
                            const bool needs_cap    = (qi1_v > qi_cap);
                            if (needs_derime || needs_cap) {
                                double q1  = qi1_v;
                                double qr1 = 0.0;
                                double b1  = 0.0;
                                const double ni1_old = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double n1  = std::max(ni1_old, radar_p3::diagnose_p3_ni(q1, rho_a, 0.0));
                                double z1  = has_3mom ? radar_p3::diagnose_p3_zi(q1, qr1, b1, n1, 0.0) : 0.0;
                                if (needs_cap) {
                                    radar_p3::damp_p3_ice(q1, qr1, b1, n1, z1, qi_cap, 1.0, rho_a, has_3mom);
                                }
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(q1));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qr1));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(b1));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(n1));
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(z1));
                            }
                        }
                        if (has_2cat) {
                            const double qi2_v  = static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi)));
                            const double qir2_v = static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi)));
                            if (qi2_v > radar_p3::kQTiny && (T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                            } else if (qi2_v > radar_p3::kQTiny) {
                                const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                                const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                if (qi2_v > qi_cap2) {
                                    double q2 = qi2_v, qr2 = qir2_v;
                                    double b2 = static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi)));
                                    double n2 = static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi)));
                                    double z2 = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                    radar_p3::damp_p3_ice(q2, qr2, b2, n2, z2, qi_cap2, 1.0, rho_a, has_3mom_cat2);
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(q2));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qr2));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(b2));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(n2));
                                    if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(z2));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (n_clear_cols > 0 || n_wet_cells > 0 || n_damped_cells > 0 || n_subanvil_cols > 0) {
        std::cout << "[ECHO RadarSpin] Wet echo cells=" << n_wet_cells
                  << ", damped cells=" << n_damped_cells
                  << ", MRMS-covered cols=" << n_mrms_cov_cols
                  << ", clear-air dried cols=" << n_clear_cols
                  << ", sub-anvil precip cleared cols=" << n_subanvil_cols
                  << " (qv cap " << static_cast<int>(std::lround(rh_clear_cap * 100.0))
                  << "% for z_agl >= " << static_cast<int>(std::lround(z_clear_min)) << " m)\n";
    }

    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.nc, h_nc);
    Kokkos::deep_copy(state.qr, h_qr);
    Kokkos::deep_copy(state.nr, h_nr);
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.qir, h_qir);
    Kokkos::deep_copy(state.bir, h_bir);
    Kokkos::deep_copy(state.ni, h_ni);
    if (has_2cat) {
        Kokkos::deep_copy(state.qi2, h_qi2);
        Kokkos::deep_copy(state.qir2, h_qir2);
        Kokkos::deep_copy(state.bir2, h_bir2);
        Kokkos::deep_copy(state.ni2, h_ni2);
    }
    if (has_3mom) {
        Kokkos::deep_copy(state.zi1, h_zi1);
    }
    if (has_3mom_cat2) {
        Kokkos::deep_copy(state.zi2, h_zi2);
    }
    bc::fill_moisture_halos(state, grid.cfg);
    return true;
#else
    (void)path; (void)grid; (void)ref; (void)rcfg; (void)state;
    return false;
#endif
}

// ============================================================================
// Full 3D Gridded DA (4D Multi-Radar Wind + Dual-Pol P3 + Updraft Balance + Helmholtz)
// ============================================================================
bool apply_gridded_radar_da(const std::string& path,
                            const Grid& grid,
                            const ReferenceState& ref,
                            const GriddedDAConfig& gcfg,
                            State& state,
                            const ffsl::Ffsl3DHelmholtz* helm,
                            GriddedDAStats* stats_out,
                            const ffsl::FfslView3D<double>* ext_rhs,
                            const ffsl::FfslView3D<double>* ext_dphi) {
    GriddedDAStats st{};
    if (stats_out) *stats_out = st;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::vector<float> z_vec, lat_vec, lon_vec;
    std::vector<float> u_rad, v_rad, w_rad, sup_rad;
    std::vector<float> dbz_rad, zdr_rad, kdp_rad, rhohv_rad;
    std::vector<float> zdr_col_rad, goes_rad;

    int nz_u = 0, ny_u = 0, nx_u = 0;
    int nz_v = 0, ny_v = 0, nx_v = 0;
    int nz_w = 0, ny_w = 0, nx_w = 0;
    int nz_s = 0, ny_s = 0, nx_s = 0;
    int nz_r = 0, ny_r = 0, nx_r = 0;
    int nz_d = 0, ny_d = 0, nx_d = 0;
    int ny_zc = 0, nx_zc = 0;
    int ny_gb = 0, nx_gb = 0;

    bool has_z = false, has_lat = false, has_lon = false;
    bool has_u = false, has_v = false, has_w = false, has_sup = false;
    bool has_dbz = false, has_zdr = false, has_kdp = false, has_rhohv = false;
    bool has_zdr_col = false, has_goes = false;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO GriddedDA] Failed to open file: " << path << "\n";
            return false;
        }

        has_z   = read_var_float_opt(ncid, "z", z_vec) ||
                  read_var_float_opt(ncid, "altitude", z_vec) ||
                  read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) ||
                  read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) ||
                  read_var_float_opt(ncid, "longitude", lon_vec);

        has_u = read_var_3d_or_4d_last(ncid, "u", u_rad, nz_u, ny_u, nx_u) ||
                read_var_3d_or_4d_last(ncid, "U", u_rad, nz_u, ny_u, nx_u) ||
                read_var_3d_or_4d_last(ncid, "eastward_wind", u_rad, nz_u, ny_u, nx_u);
        has_v = read_var_3d_or_4d_last(ncid, "v", v_rad, nz_v, ny_v, nx_v) ||
                read_var_3d_or_4d_last(ncid, "V", v_rad, nz_v, ny_v, nx_v) ||
                read_var_3d_or_4d_last(ncid, "northward_wind", v_rad, nz_v, ny_v, nx_v);
        has_w = read_var_3d_or_4d_last(ncid, "w", w_rad, nz_w, ny_w, nx_w) ||
                read_var_3d_or_4d_last(ncid, "W", w_rad, nz_w, ny_w, nx_w) ||
                read_var_3d_or_4d_last(ncid, "upward_air_velocity", w_rad, nz_w, ny_w, nx_w);
        has_sup = read_var_3d_or_4d_last(ncid, "support_class", sup_rad, nz_s, ny_s, nx_s) ||
                  read_var_3d_or_4d_last(ncid, "radar_support", sup_rad, nz_s, ny_s, nx_s);

        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        if (has_dbz) {
            has_zdr   = read_var_3d_or_4d_last(ncid, "zdr", zdr_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
            has_kdp   = read_var_3d_or_4d_last(ncid, "kdp", kdp_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
            has_rhohv = read_var_3d_or_4d_last(ncid, "rhohv", rhohv_rad, nz_d, ny_d, nx_d) &&
                        (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        }

        has_zdr_col = read_var_2d_or_3d_last(ncid, "zdr_col_depth", zdr_col_rad, ny_zc, nx_zc) ||
                      read_var_2d_or_3d_last(ncid, "ZDR_COL_DEPTH", zdr_col_rad, ny_zc, nx_zc);
        has_goes    = read_var_2d_or_3d_last(ncid, "goes_ir_bt", goes_rad, ny_gb, nx_gb) ||
                      read_var_2d_or_3d_last(ncid, "goes_bt", goes_rad, ny_gb, nx_gb) ||
                      read_var_2d_or_3d_last(ncid, "ir_bt", goes_rad, ny_gb, nx_gb);
        nc_close(ncid);
    }

    if (!has_z || !has_lat || !has_lon || z_vec.empty()) {
        std::cerr << "[ECHO GriddedDA] Missing z/lat/lon coordinates in: " << path << "\n";
        return false;
    }

    const bool uv_avail = has_u && has_v && nz_u > 0 && ny_u > 0 && nx_u > 0 &&
                          nz_u == nz_v && ny_u == ny_v && nx_u == nx_v;
    const bool w_avail  = has_w && nz_w > 0 && ny_w > 0 && nx_w > 0;
    const bool r_avail  = has_dbz && nz_r > 0 && ny_r > 0 && nx_r > 0;
    if (!uv_avail && !w_avail && !r_avail) {
        std::cerr << "[ECHO GriddedDA] No u/v/w or reflectivity fields found in: " << path << "\n";
        return false;
    }

    // Determine primary horizontal/vertical radar grid dimensions
    int nz_g = 0, ny_g = 0, nx_g = 0;
    if (uv_avail) {
        nz_g = nz_u; ny_g = ny_u; nx_g = nx_u;
    } else if (w_avail) {
        nz_g = nz_w; ny_g = ny_w; nx_g = nx_w;
    } else {
        nz_g = nz_r; ny_g = ny_r; nx_g = nx_r;
    }
    const int nz_eff = std::min(nz_g, static_cast<int>(z_vec.size()));
    if (nz_eff <= 0 || ny_g < 2 || nx_g < 2) return false;

    const bool uv_on_grid  = uv_avail && (nz_u >= nz_eff && ny_u == ny_g && nx_u == nx_g);
    const bool w_on_grid   = w_avail  && (nz_w >= nz_eff && ny_w == ny_g && nx_w == nx_g);
    const bool sup_on_grid = has_sup  && (nz_s >= nz_eff && ny_s == ny_g && nx_s == nx_g);
    const bool dbz_on_grid = r_avail  && (nz_r >= nz_eff && ny_r == ny_g && nx_r == nx_g);
    const bool zdr_col_ok  = has_zdr_col && (ny_zc == ny_g && nx_zc == nx_g);
    const bool goes_ok     = has_goes    && (ny_gb == ny_g && nx_gb == nx_g);

    // Sort radar z indices ascending (handles both ascending and descending z coordinates cleanly)
    std::vector<int> z_ord(nz_eff);
    std::iota(z_ord.begin(), z_ord.end(), 0);
    std::sort(z_ord.begin(), z_ord.end(), [&](int a, int b) { return z_vec[a] < z_vec[b]; });

    // Build exact inverse-bilinear horizontal quad map from radar (lat, lon) onto ECHO (ny, nx)
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const size_t n2_echo = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const size_t n3_echo = static_cast<size_t>(nz) * n2_echo;

    std::vector<RadarHorizCellMap> cell_map;
    build_radar_horiz_map(grid, ny_g, nx_g, lat_vec, lon_vec, cell_map);

    auto h_zs    = grid.host_z_s();
    auto h_zw    = grid.host_z_w();
    auto h_lon   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    auto h_thbar = ref.host_theta_bar();
    auto h_pibar = ref.host_pi_bar();
    auto h_rho   = ref.host_rho_bar();

    // Helper: radar support class at (kr, j, i) -> {0, 1, 2}
    auto get_rad_sup = [&](int kr, int jr, int ir) -> int {
        const size_t rid = (static_cast<size_t>(kr) * ny_g + jr) * nx_g + ir;
        if (sup_on_grid) {
            const float sv = sup_rad[rid];
            if (!std::isfinite(sv) || sv <= 0.0f) return 0;
            return std::min(2, static_cast<int>(std::lround(sv)));
        }
        // Backend without support_class: default to 2 wherever wind is valid
        if (uv_on_grid && is_valid_wind_val(u_rad[rid]) && is_valid_wind_val(v_rad[rid])) return 2;
        if (w_on_grid && is_valid_wind_val(w_rad[rid])) return 2;
        return 0;
    };

    // Helper: masked bilinear horizontal sample of (u, v) at radar level kr
    // Strict zero-bleed rule: if nearest radar corner has support_class == 0, returns invalid!
    auto sample_uv_horiz = [&](int kr, const RadarHorizCellMap& cm,
                               double& u_out, double& v_out, int& sup_out) -> bool {
        if (!uv_on_grid || !cm.valid) return false;
        const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
        const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
        const double bw[4] = {
            (1.0 - cm.tx) * (1.0 - cm.ty),
            cm.tx * (1.0 - cm.ty),
            (1.0 - cm.tx) * cm.ty,
            cm.tx * cm.ty
        };
        const int near_q = ((cm.ty >= 0.5) ? 2 : 0) + ((cm.tx >= 0.5) ? 1 : 0);
        const int sup_near = get_rad_sup(kr, cj[near_q], ci[near_q]);
        if (sup_near <= 0) return false;

        double wsum = 0.0, usum = 0.0, vsum = 0.0;
        for (int q = 0; q < 4; ++q) {
            if (bw[q] <= 0.0) continue;
            if (get_rad_sup(kr, cj[q], ci[q]) <= 0) continue;
            const size_t rid = (static_cast<size_t>(kr) * ny_g + cj[q]) * nx_g + ci[q];
            if (!is_valid_wind_val(u_rad[rid]) || !is_valid_wind_val(v_rad[rid])) continue;
            wsum += bw[q];
            usum += bw[q] * static_cast<double>(u_rad[rid]);
            vsum += bw[q] * static_cast<double>(v_rad[rid]);
        }
        if (wsum <= 1.0e-12) return false;
        u_out = usum / wsum;
        v_out = vsum / wsum;
        sup_out = sup_near;
        return true;
    };

    // Helper: masked bilinear horizontal sample of w at radar level kr
    auto sample_w_horiz = [&](int kr, const RadarHorizCellMap& cm,
                              double& w_out, int& sup_out) -> bool {
        if (!w_on_grid || !cm.valid) return false;
        const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
        const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
        const double bw[4] = {
            (1.0 - cm.tx) * (1.0 - cm.ty),
            cm.tx * (1.0 - cm.ty),
            (1.0 - cm.tx) * cm.ty,
            cm.tx * cm.ty
        };
        const int near_q = ((cm.ty >= 0.5) ? 2 : 0) + ((cm.tx >= 0.5) ? 1 : 0);
        const int sup_near = get_rad_sup(kr, cj[near_q], ci[near_q]);
        if (sup_near <= 0) return false;

        double wsum = 0.0, vsum = 0.0;
        for (int q = 0; q < 4; ++q) {
            if (bw[q] <= 0.0) continue;
            if (get_rad_sup(kr, cj[q], ci[q]) <= 0) continue;
            const size_t rid = (static_cast<size_t>(kr) * ny_g + cj[q]) * nx_g + ci[q];
            if (!is_valid_wind_val(w_rad[rid])) continue;
            wsum += bw[q];
            vsum += bw[q] * static_cast<double>(w_rad[rid]);
        }
        if (wsum <= 1.0e-12) return false;
        w_out = vsum / wsum;
        sup_out = sup_near;
        return true;
    };

    // Exact flat-MSL -> ECHO SLEVE vertical bracket lookup
    const double z_rad_min = static_cast<double>(z_vec[z_ord.front()]);
    const double z_rad_max = static_cast<double>(z_vec[z_ord.back()]);
    auto find_z_bracket = [&](double z_e, int& idx_lo, int& idx_hi, double& az) -> bool {
        if (nz_eff == 1) {
            if (std::abs(z_e - z_rad_min) > 500.0) return false;
            idx_lo = idx_hi = z_ord[0];
            az = 0.0;
            return true;
        }
        if (z_e < z_rad_min - 1.0e-3 || z_e > z_rad_max + 1.0e-3) return false;
        const double zc = std::max(z_rad_min, std::min(z_rad_max, z_e));
        int lo = 0, hi = nz_eff - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) / 2;
            if (static_cast<double>(z_vec[z_ord[mid]]) <= zc) lo = mid;
            else hi = mid;
        }
        idx_lo = z_ord[lo];
        idx_hi = z_ord[hi];
        const double z0 = static_cast<double>(z_vec[idx_lo]);
        const double z1 = static_cast<double>(z_vec[idx_hi]);
        az = (z1 > z0 + 1.0e-6) ? std::max(0.0, std::min(1.0, (zc - z0) / (z1 - z0))) : 0.0;
        return true;
    };

    // ------------------------------------------------------------------------
    // Interpolate 3D (u, v) on ECHO scalar levels z_s, w on half-levels z_w
    //          (plus w_ana_s on scalar levels for updraft-core balance), with strict
    //          subterranean (z_msl < h_topo) and support_class == 0 masking.
    // ------------------------------------------------------------------------
    std::vector<double> u_ana_s(n3_echo, 0.0), v_ana_s(n3_echo, 0.0), w_ana_s(n3_echo, 0.0);
    std::vector<uint8_t> sup_uv_s(n3_echo, 0);
    std::vector<uint8_t> sup_ws_s(n3_echo, 0);

    const size_t n3_w = static_cast<size_t>(nz + 1) * n2_echo;
    std::vector<double> w_ana_w(n3_w, 0.0);
    std::vector<uint8_t> sup_w_w(n3_w, 0);

    if (uv_on_grid || w_on_grid) {
        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                const int gi = i + ng;
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;

                const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                const double lon_deg = static_cast<double>(h_lon(gj, gi));

                // Scalar levels k = 0 .. nz - 1 -> (u, v) and scalar w_ana_s
                for (int k = 0; k < nz; ++k) {
                    const double z_e = static_cast<double>(h_zs(k, gj, gi));
                    if (z_e <= h_topo + 1.0e-3) continue;
                    int klo = 0, khi = 0;
                    double az = 0.0;
                    if (!find_z_bracket(z_e, klo, khi, az)) continue;
                    const bool lo_above = static_cast<double>(z_vec[klo]) >= h_topo - 1.0e-3;
                    const bool hi_above = static_cast<double>(z_vec[khi]) >= h_topo - 1.0e-3;
                    const bool near_hi = (az >= 0.5);
                    const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;

                    if (uv_on_grid) {
                        double ulo = 0.0, vlo = 0.0, uhi = 0.0, vhi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_uv_horiz(klo, cm, ulo, vlo, slo);
                        const bool ok_hi = hi_above && sample_uv_horiz(khi, cm, uhi, vhi, shi);
                        bool ok = false;
                        double ue = 0.0, vn = 0.0;
                        int eff_s = 0;
                        if (near_hi && ok_hi) {
                            ok = true;
                            eff_s = shi;
                            ue = ok_lo ? ((1.0 - az) * ulo + az * uhi) : uhi;
                            vn = ok_lo ? ((1.0 - az) * vlo + az * vhi) : vhi;
                        } else if (!near_hi && ok_lo) {
                            ok = true;
                            eff_s = slo;
                            ue = ok_hi ? ((1.0 - az) * ulo + az * uhi) : ulo;
                            vn = ok_hi ? ((1.0 - az) * vlo + az * vhi) : vlo;
                        }
                        if (ok && eff_s > 0) {
                            double ug = ue, vg = vn;
                            if (grid.cfg.enable_map_factors) {
                                grid.proj.earth_to_grid_wind(ue, vn, lon_deg, ug, vg);
                            }
                            u_ana_s[eid] = ug;
                            v_ana_s[eid] = vg;
                            sup_uv_s[eid] = static_cast<uint8_t>(eff_s);
                        }
                    }

                    if (w_on_grid) {
                        double wlo = 0.0, whi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_w_horiz(klo, cm, wlo, slo);
                        const bool ok_hi = hi_above && sample_w_horiz(khi, cm, whi, shi);
                        if (near_hi && ok_hi && shi > 0) {
                            w_ana_s[eid] = ok_lo ? ((1.0 - az) * wlo + az * whi) : whi;
                            sup_ws_s[eid] = static_cast<uint8_t>(shi);
                        } else if (!near_hi && ok_lo && slo > 0) {
                            w_ana_s[eid] = ok_hi ? ((1.0 - az) * wlo + az * whi) : wlo;
                            sup_ws_s[eid] = static_cast<uint8_t>(slo);
                        }
                    }
                }

                // Vertical velocity half-levels k = 1 .. nz - 1 (k = 0 ground BC and k = nz rigid lid untouched)
                if (w_on_grid) {
                    for (int k = 1; k < nz; ++k) {
                        const double z_e = static_cast<double>(h_zw(k, gj, gi));
                        if (z_e <= h_topo + 1.0e-3) continue;
                        int klo = 0, khi = 0;
                        double az = 0.0;
                        if (!find_z_bracket(z_e, klo, khi, az)) continue;
                        const bool lo_above = static_cast<double>(z_vec[klo]) >= h_topo - 1.0e-3;
                        const bool hi_above = static_cast<double>(z_vec[khi]) >= h_topo - 1.0e-3;
                        const bool near_hi = (az >= 0.5);

                        double wlo = 0.0, whi = 0.0;
                        int slo = 0, shi = 0;
                        const bool ok_lo = lo_above && sample_w_horiz(klo, cm, wlo, slo);
                        const bool ok_hi = hi_above && sample_w_horiz(khi, cm, whi, shi);
                        const size_t wid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        if (near_hi && ok_hi && shi > 0) {
                            w_ana_w[wid] = ok_lo ? ((1.0 - az) * wlo + az * whi) : whi;
                            sup_w_w[wid] = static_cast<uint8_t>(shi);
                        } else if (!near_hi && ok_lo && slo > 0) {
                            w_ana_w[wid] = ok_hi ? ((1.0 - az) * wlo + az * whi) : wlo;
                            sup_w_w[wid] = static_cast<uint8_t>(slo);
                        }
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Compute smooth cosine edge taper (2-3 cells inside support > 0)
    //          and combine with support-class weights.
    // ------------------------------------------------------------------------
    std::vector<double> taper_uv_s(n3_echo, 0.0);
    std::vector<double> weight_uv_s(n3_echo, 0.0);
    std::vector<double> taper_ws_s(n3_echo, 0.0);
    std::vector<double> weight_w_w(n3_w, 0.0);

    const double w_uv_2 = std::max(0.0, std::min(1.0, gcfg.w_uv_2plus));
    const double w_uv_1 = std::max(0.0, std::min(1.0, gcfg.w_uv_1dir));
    const double w_w_2  = std::max(0.0, std::min(1.0, gcfg.w_w_2plus));
    const double w_w_1  = std::max(0.0, std::min(1.0, gcfg.w_w_1dir));

    if (uv_on_grid) {
        for (int k = 0; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_uv_s.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          taper_uv_s.data() + off);
            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t id = static_cast<size_t>(j) * nx + i;
                    const uint8_t s = sup_uv_s[off + id];
                    if (s == 0) continue;
                    // Strict PBL z_agl wind floor ramp: 0 below 400 m AGL, linear 400..800 m, 1.0 above 800 m
                    // so radar winds never overwrite k=0 surface winds!
                    const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));
                    const double w_z_floor = std::max(0.0, std::min(1.0, (z_agl - 400.0) / 400.0));
                    if (s >= 2) {
                        weight_uv_s[off + id] = taper_uv_s[off + id] * w_uv_2 * w_z_floor;
                        ++st.n_sup2_cells;
                        if (weight_uv_s[off + id] > 0.0) ++st.n_uv_cells;
                    } else if (s == 1) {
                        weight_uv_s[off + id] = taper_uv_s[off + id] * w_uv_1 * w_z_floor;
                        ++st.n_sup1_cells;
                        if (weight_uv_s[off + id] > 0.0) ++st.n_uv_cells;
                    }
                }
            }
        }
    }

    if (w_on_grid) {
        for (int k = 0; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_ws_s.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          taper_ws_s.data() + off);
        }
        std::vector<double> tmp_taper(n2_echo, 0.0);
        for (int k = 1; k < nz; ++k) {
            const size_t off = static_cast<size_t>(k) * n2_echo;
            compute_support_edge_taper_2d(sup_w_w.data() + off, ny, nx, gcfg.edge_taper_cells,
                                          tmp_taper.data());
            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t id = static_cast<size_t>(j) * nx + i;
                    const uint8_t s = sup_w_w[off + id];
                    if (s == 0) continue;
                    const double z_agl_w = static_cast<double>(h_zw(k, gj, gi) - h_zw(0, gj, gi));
                    const double w_z_floor = std::max(0.0, std::min(1.0, (z_agl_w - 400.0) / 400.0));
                    if (s >= 2) {
                        weight_w_w[off + id] = tmp_taper[id] * w_w_2 * w_z_floor;
                        if (weight_w_w[off + id] > 0.0) ++st.n_w_levels;
                    } else if (s == 1) {
                        weight_w_w[off + id] = tmp_taper[id] * w_w_1 * w_z_floor;
                        if (weight_w_w[off + id] > 0.0) ++st.n_w_levels;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Map optional reflectivity, dual-pol, ZDR column depth, GOES IR
    //          onto ECHO interior grid for dual-pol P3 nudging & updraft balance.
    // ------------------------------------------------------------------------
    std::vector<float> e_dbz(dbz_on_grid ? n3_echo : 0, -9999.0f);
    std::vector<float> e_dbz_raw(dbz_on_grid ? n3_echo : 0, -9999.0f);
    std::vector<float> e_zdr((dbz_on_grid && has_zdr) ? n3_echo : 0, 0.0f);
    std::vector<float> e_kdp((dbz_on_grid && has_kdp) ? n3_echo : 0, 0.0f);
    std::vector<float> e_rho((dbz_on_grid && has_rhohv) ? n3_echo : 0, 0.98f);
    std::vector<uint8_t> col_cov(dbz_on_grid ? n2_echo : 0, 0);
    std::vector<uint8_t> col_echo(dbz_on_grid ? n2_echo : 0, 0);
    std::vector<float> col_zdr_col(n2_echo, -9999.0f);
    std::vector<float> col_goes_bt(n2_echo, -9999.0f);

    // 2D fields (zdr_col_depth, goes_ir_bt) via exact HorizCellMap
    if (zdr_col_ok || goes_ok) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;
                const int cj[4] = {cm.jr, cm.jr, cm.jr + 1, cm.jr + 1};
                const int ci[4] = {cm.ir, cm.ir + 1, cm.ir, cm.ir + 1};
                const double bw[4] = {
                    (1.0 - cm.tx) * (1.0 - cm.ty),
                    cm.tx * (1.0 - cm.ty),
                    (1.0 - cm.tx) * cm.ty,
                    cm.tx * cm.ty
                };
                if (zdr_col_ok) {
                    double wsum = 0.0, vsum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const float v = zdr_col_rad[static_cast<size_t>(cj[q]) * nx_g + ci[q]];
                        if (is_valid_meters_val(v)) {
                            wsum += bw[q];
                            vsum += bw[q] * static_cast<double>(v);
                        }
                    }
                    if (wsum > 1.0e-12) col_zdr_col[cid] = static_cast<float>(vsum / wsum);
                }
                if (goes_ok) {
                    double wsum = 0.0, vsum = 0.0;
                    for (int q = 0; q < 4; ++q) {
                        const float bt = goes_rad[static_cast<size_t>(cj[q]) * nx_g + ci[q]];
                        if (std::isfinite(bt) && bt > 160.0f && bt < 340.0f) {
                            wsum += bw[q];
                            vsum += bw[q] * static_cast<double>(bt);
                        }
                    }
                    if (wsum > 1.0e-12) col_goes_bt[cid] = static_cast<float>(vsum / wsum);
                }
            }
        }
    }

    // 3D reflectivity & dual-pol onto ECHO scalar grid (nearest-valid corner via HorizCellMap
    // so coarse radar -> fine ECHO has zero gaps, preserving sharp storm edges & -9999 nulls)
    if (dbz_on_grid) {
        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                const int gi = i + ng;
                const size_t cid = static_cast<size_t>(j) * nx + i;
                const RadarHorizCellMap& cm = cell_map[cid];
                if (!cm.valid) continue;

                const int jn = cm.jr + ((cm.ty >= 0.5) ? 1 : 0);
                const int in = cm.ir + ((cm.tx >= 0.5) ? 1 : 0);
                const double h_topo = static_cast<double>(h_zw(0, gj, gi));

                for (int kr_i = 0; kr_i < nz_eff; ++kr_i) {
                    const int kr = z_ord[kr_i];
                    const float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_g + jn) * nx_g + in];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_cov[cid] = 1;
                    if (zdbz > -50.0f) col_echo[cid] = 1;
                }

                for (int k = 0; k < nz; ++k) {
                    const double z_e = static_cast<double>(h_zs(k, gj, gi));
                    if (z_e <= h_topo + 50.0) continue;
                    int klo = 0, khi = 0;
                    double az = 0.0;
                    if (!find_z_bracket(z_e, klo, khi, az)) continue;
                    const int kn = (az >= 0.5) ? khi : klo;
                    if (static_cast<double>(z_vec[kn]) < h_topo - 1.0e-3) continue;
                    if (std::abs(static_cast<double>(z_vec[kn]) - z_e) > 1200.0) continue;

                    const size_t rid = (static_cast<size_t>(kn) * ny_g + jn) * nx_g + in;
                    const float zdbz = dbz_rad[rid];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                    if (zdbz > -150.0f) e_dbz_raw[eid] = zdbz;
                    if (zdbz < static_cast<float>(gcfg.min_dbz)) continue;

                    e_dbz[eid] = zdbz;
                    if (has_zdr && is_valid_radar_val(zdr_rad[rid]))     e_zdr[eid] = zdr_rad[rid];
                    if (has_kdp && is_valid_radar_val(kdp_rad[rid]))     e_kdp[eid] = kdp_rad[rid];
                    if (has_rhohv && is_valid_radar_val(rhohv_rad[rid])) e_rho[eid] = rhohv_rad[rid];
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Apply C-grid staggered (u, v, w) mean increments (exact spread preservation
    //          for n_ens >= 2, bit-exact sup==0 invariance before Helmholtz projection)
    // ------------------------------------------------------------------------
    const bool any_wind = (st.n_uv_cells > 0 || st.n_w_levels > 0);
    if (any_wind) {
        auto h_u = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
        auto h_v = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
        auto h_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);

        const double max_duv = std::max(0.0, gcfg.max_duv_ms);
        const double max_dw  = std::max(0.0, gcfg.max_dw_ms);
        const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
        const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
        const double inv_ne = 1.0 / static_cast<double>(std::max(1, ne));

        // Project ONLY the DA wind increment (du, dv, dw) when Helmholtz is active
        // (for both n_ens == 1 and n_ens >= 2: 100% spread preservation + zero background PBL recoil!).
        const bool do_helm = (helm != nullptr && gcfg.enable_helmholtz_project);
        const int ny_tot = grid.cfg.ny_tot();
        const int nx_tot = grid.cfg.nx_tot();
        HostView3D<Real> h_du_raw, h_dv_raw, h_dw_raw;
        if (do_helm) {
            h_du_raw = HostView3D<Real>("gda.du_raw", nz, ny_tot, nx_tot + 1);
            h_dv_raw = HostView3D<Real>("gda.dv_raw", nz, ny_tot + 1, nx_tot);
            h_dw_raw = HostView3D<Real>("gda.dw_raw", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_du_raw, Real(0.0));
            Kokkos::deep_copy(h_dv_raw, Real(0.0));
            Kokkos::deep_copy(h_dw_raw, Real(0.0));
        }

        // U-faces: interior faces require BOTH adjacent cells supported -> bit-exact sup==0 invariance.
        // Confidence-weighted face average keeps sup>=2 multi-radar faces strictly obs-dominated,
        // while CMRA V3.1 guarded two-way prior blend operates STRICTLY on support_class == 1 gaps!
        const bool do_sup1_blend = gcfg.enable_sup1_prior_blend;
        const double sup1_alpha  = std::max(0.0, std::min(1.0, gcfg.sup1_prior_blend_alpha));
        const double sup1_guard  = std::max(1.0, gcfg.sup1_max_prior_diff_ms);
        if (st.n_uv_cells > 0) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i <= nx; ++i) {
                        const int gi = i + ng;
                        double wf = 0.0, ua = 0.0;
                        uint8_t sup_face = 0;
                        if (i > 0 && i < nx) {
                            const size_t idL = (static_cast<size_t>(k) * ny + j) * nx + (i - 1);
                            const size_t idR = idL + 1;
                            const double wL = weight_uv_s[idL], wR = weight_uv_s[idR];
                            if (wL > 0.0 && wR > 0.0) {
                                wf = 0.5 * (wL + wR);
                                ua = (wL * u_ana_s[idL] + wR * u_ana_s[idR]) / (wL + wR);
                                sup_face = std::max(sup_uv_s[idL], sup_uv_s[idR]);
                            }
                        } else if (per_x) {
                            const size_t idL = (static_cast<size_t>(k) * ny + j) * nx + (nx - 1);
                            const size_t idR = (static_cast<size_t>(k) * ny + j) * nx + 0;
                            const double wL = weight_uv_s[idL], wR = weight_uv_s[idR];
                            if (wL > 0.0 && wR > 0.0) {
                                wf = 0.5 * (wL + wR);
                                ua = (wL * u_ana_s[idL] + wR * u_ana_s[idR]) / (wL + wR);
                                sup_face = std::max(sup_uv_s[idL], sup_uv_s[idR]);
                            }
                        } else {
                            const int ci_b = (i == 0) ? 0 : (nx - 1);
                            const size_t idB = (static_cast<size_t>(k) * ny + j) * nx + ci_b;
                            if (weight_uv_s[idB] > 0.0) {
                                wf = weight_uv_s[idB];
                                ua = u_ana_s[idB];
                                sup_face = sup_uv_s[idB];
                            }
                        }
                        if (wf <= 0.0) continue;

                        double u_bg = 0.0;
                        for (int e = 0; e < ne; ++e) u_bg += static_cast<double>(h_u(e, k, gj, gi));
                        u_bg *= inv_ne;
                        double ua_eff = ua;
                        if (sup_face == 1 && do_sup1_blend) {
                            bool was_guarded = false;
                            ua_eff = ffsl::cmra_sup1_guarded_prior_blend(
                                ua, u_bg, sup_face, sup1_alpha, sup1_guard, &was_guarded);
                            ++st.n_sup1_prior_blended;
                            if (was_guarded) ++st.n_sup1_guarded;
                        }
                        const double innov = std::max(-max_duv, std::min(max_duv, ua_eff - u_bg));
                        const double du = wf * innov;
                        st.max_duv_applied = std::max(st.max_duv_applied, std::abs(du));
                        if (sup_face >= 2) st.max_duv_sup2 = std::max(st.max_duv_sup2, std::abs(du));
                        else if (sup_face == 1) st.max_duv_sup1 = std::max(st.max_duv_sup1, std::abs(du));

                        if (do_helm) {
                            h_du_raw(k, gj, gi) = static_cast<Real>(du);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_u(e, k, gj, gi) += static_cast<Real>(du);
                            }
                        }
                    }
                }
            }

            // V-faces: symmetric confidence-weighted C-grid staggering + guarded sup==1 prior blend
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j <= ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        double wf = 0.0, va = 0.0;
                        uint8_t sup_face = 0;
                        if (j > 0 && j < ny) {
                            const size_t idS = (static_cast<size_t>(k) * ny + (j - 1)) * nx + i;
                            const size_t idN = idS + static_cast<size_t>(nx);
                            const double wS = weight_uv_s[idS], wN = weight_uv_s[idN];
                            if (wS > 0.0 && wN > 0.0) {
                                wf = 0.5 * (wS + wN);
                                va = (wS * v_ana_s[idS] + wN * v_ana_s[idN]) / (wS + wN);
                                sup_face = std::max(sup_uv_s[idS], sup_uv_s[idN]);
                            }
                        } else if (per_y) {
                            const size_t idS = (static_cast<size_t>(k) * ny + (ny - 1)) * nx + i;
                            const size_t idN = (static_cast<size_t>(k) * ny + 0) * nx + i;
                            const double wS = weight_uv_s[idS], wN = weight_uv_s[idN];
                            if (wS > 0.0 && wN > 0.0) {
                                wf = 0.5 * (wS + wN);
                                va = (wS * v_ana_s[idS] + wN * v_ana_s[idN]) / (wS + wN);
                                sup_face = std::max(sup_uv_s[idS], sup_uv_s[idN]);
                            }
                        } else {
                            const int cj_b = (j == 0) ? 0 : (ny - 1);
                            const size_t idB = (static_cast<size_t>(k) * ny + cj_b) * nx + i;
                            if (weight_uv_s[idB] > 0.0) {
                                wf = weight_uv_s[idB];
                                va = v_ana_s[idB];
                                sup_face = sup_uv_s[idB];
                            }
                        }
                        if (wf <= 0.0) continue;

                        double v_bg = 0.0;
                        for (int e = 0; e < ne; ++e) v_bg += static_cast<double>(h_v(e, k, gj, gi));
                        v_bg *= inv_ne;
                        double va_eff = va;
                        if (sup_face == 1 && do_sup1_blend) {
                            bool was_guarded = false;
                            va_eff = ffsl::cmra_sup1_guarded_prior_blend(
                                va, v_bg, sup_face, sup1_alpha, sup1_guard, &was_guarded);
                            ++st.n_sup1_prior_blended;
                            if (was_guarded) ++st.n_sup1_guarded;
                        }
                        const double innov = std::max(-max_duv, std::min(max_duv, va_eff - v_bg));
                        const double dv = wf * innov;
                        st.max_duv_applied = std::max(st.max_duv_applied, std::abs(dv));
                        if (sup_face >= 2) st.max_duv_sup2 = std::max(st.max_duv_sup2, std::abs(dv));
                        else if (sup_face == 1) st.max_duv_sup1 = std::max(st.max_duv_sup1, std::abs(dv));

                        if (do_helm) {
                            h_dv_raw(k, gj, gi) = static_cast<Real>(dv);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_v(e, k, gj, gi) += static_cast<Real>(dv);
                            }
                        }
                    }
                }
            }
        }

        // W half-levels: strictly interior k = 1 .. nz - 1 (k=0 ground BC & k=nz rigid lid preserved)
        if (st.n_w_levels > 0) {
            for (int k = 1; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t wid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const double ww = weight_w_w[wid];
                        if (ww <= 0.0) continue;

                        double w_bg = 0.0;
                        for (int e = 0; e < ne; ++e) w_bg += static_cast<double>(h_w(e, k, gj, gi));
                        w_bg *= inv_ne;
                        const double innov = std::max(-max_dw, std::min(max_dw, w_ana_w[wid] - w_bg));
                        const double dw = ww * innov;
                        st.max_dw_applied = std::max(st.max_dw_applied, std::abs(dw));

                        if (do_helm) {
                            h_dw_raw(k, gj, gi) = static_cast<Real>(dw);
                        } else {
                            for (int e = 0; e < ne; ++e) {
                                h_w(e, k, gj, gi) += static_cast<Real>(dw);
                            }
                        }
                    }
                }
            }
        }

        // SLEVE Sturm-Liouville Helmholtz continuity projection STRICTLY on DA wind increment (du, dv, dw)
        if (do_helm) {
            auto s_u0 = Kokkos::subview(state.u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_v0 = Kokkos::subview(state.v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            auto s_w0 = Kokkos::subview(state.w, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);

            // Save member 0 background into independent host buffers (h_u/h_v/h_w alias state on HostSpace!)
            HostView3D<Real> h_u0_bg("gda.u0_bg", nz, ny_tot, nx_tot + 1);
            HostView3D<Real> h_v0_bg("gda.v0_bg", nz, ny_tot + 1, nx_tot);
            HostView3D<Real> h_w0_bg("gda.w0_bg", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_u0_bg, s_u0);
            Kokkos::deep_copy(h_v0_bg, s_v0);
            Kokkos::deep_copy(h_w0_bg, s_w0);

            Kokkos::deep_copy(s_u0, h_du_raw);
            Kokkos::deep_copy(s_v0, h_dv_raw);
            Kokkos::deep_copy(s_w0, h_dw_raw);

            Grid grid_m1 = grid;
            grid_m1.cfg.n_ens = 1;
            auto pst = ffsl::sturm_liouville_continuity_project(
                grid_m1, ref, *helm, state, gcfg.projection_dt_s, ext_rhs, ext_dphi);
            st.div_norm_before  = pst.div_norm_before;
            st.div_norm_after   = pst.div_norm_after;
            st.max_helm_rel_res = pst.max_helm_rel_res;
            st.max_slip_err     = pst.max_slip_err;

            HostView3D<Real> h_du_proj("gda.du_proj", nz, ny_tot, nx_tot + 1);
            HostView3D<Real> h_dv_proj("gda.dv_proj", nz, ny_tot + 1, nx_tot);
            HostView3D<Real> h_dw_proj("gda.dw_proj", nz + 1, ny_tot, nx_tot);
            Kokkos::deep_copy(h_du_proj, s_u0);
            Kokkos::deep_copy(h_dv_proj, s_v0);
            Kokkos::deep_copy(h_dw_proj, s_w0);

            // Restore member 0 original background before adding projected increment identically to all members
            for (int k = 0; k < nz; ++k)
                for (int gj = 0; gj < ny_tot; ++gj)
                    for (int gi = 0; gi <= nx_tot; ++gi)
                        h_u(0, k, gj, gi) = h_u0_bg(k, gj, gi);
            for (int k = 0; k < nz; ++k)
                for (int gj = 0; gj <= ny_tot; ++gj)
                    for (int gi = 0; gi < nx_tot; ++gi)
                        h_v(0, k, gj, gi) = h_v0_bg(k, gj, gi);
            for (int k = 0; k <= nz; ++k)
                for (int gj = 0; gj < ny_tot; ++gj)
                    for (int gi = 0; gi < nx_tot; ++gi)
                        h_w(0, k, gj, gi) = h_w0_bg(k, gj, gi);

            for (int k = 0; k < nz; ++k) {
                for (int gj = ng; gj < ng + ny; ++gj) {
                    for (int gi = ng; gi <= ng + nx; ++gi) {
                        const Real du_p = h_du_proj(k, gj, gi);
                        for (int e = 0; e < ne; ++e) h_u(e, k, gj, gi) += du_p;
                    }
                }
            }
            for (int k = 0; k < nz; ++k) {
                for (int gj = ng; gj <= ng + ny; ++gj) {
                    for (int gi = ng; gi < ng + nx; ++gi) {
                        const Real dv_p = h_dv_proj(k, gj, gi);
                        for (int e = 0; e < ne; ++e) h_v(e, k, gj, gi) += dv_p;
                    }
                }
            }
            for (int k = 0; k <= nz; ++k) {
                for (int gj = ng; gj < ng + ny; ++gj) {
                    for (int gi = ng; gi < ng + nx; ++gi) {
                        if (k == nz) {
                            for (int e = 0; e < ne; ++e) h_w(e, nz, gj, gi) = Real(0.0);
                        } else {
                            const Real dw_p = h_dw_proj(k, gj, gi);
                            for (int e = 0; e < ne; ++e) h_w(e, k, gj, gi) += dw_p;
                        }
                    }
                }
            }
            Kokkos::deep_copy(state.u, h_u);
            Kokkos::deep_copy(state.v, h_v);
            Kokkos::deep_copy(state.w, h_w);
            bc::fill_dynamics_halos(state, grid.cfg);
        } else {
            Kokkos::deep_copy(state.u, h_u);
            Kokkos::deep_copy(state.v, h_v);
            Kokkos::deep_copy(state.w, h_w);
            bc::fill_dynamics_halos(state, grid.cfg);
        }
    }

    // ------------------------------------------------------------------------
    // Dual-pol P3 hydrometeor nudging + Updraft-core thermodynamic balance
    //          (strictly aloft z_agl >= 800 m, sup >= 1,
    //           (zdr_col_depth >= 500 m && dBZ >= 25) || (w_ana >= 1.5 m/s && dBZ >= 20))
    //          + local incremental hydrostatic pi_p balance on modified columns only.
    // ------------------------------------------------------------------------
    const bool need_thermo = dbz_on_grid;
    bool any_moisture_changed = false;
    if (need_thermo) {
        auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
        auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
        auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
        auto h_nc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
        auto h_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
        auto h_nr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nr);
        auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
        auto h_qir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir);
        auto h_bir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir);
        auto h_ni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni);
        const bool has_2cat      = state.has_p3_2cat();
        const bool has_3mom      = state.has_p3_3mom();
        const bool has_3mom_cat2 = state.has_p3_3mom_cat2();
        HostView4D<StorageReal> h_qi2, h_qir2, h_bir2, h_ni2, h_zi1, h_zi2;
        if (has_2cat) {
            h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi2);
            h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir2);
            h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir2);
            h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni2);
        }
        if (has_3mom) h_zi1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi1);
        if (has_3mom_cat2) h_zi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.zi2);

        const double w_p3 = std::max(0.0, std::min(1.0, gcfg.p3_nudge_weight));
        const double w_down_d = 0.5;
        const double inv_ne = 1.0 / static_cast<double>(std::max(1, ne));
        bool any_thermo_changed = false;
        auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
        std::vector<double> col_zmin_agl(static_cast<size_t>(ny) * nx, 1.0e9);

        // 5a. Dual-pol aware exact P3 forward-inverse Z-q mapping (1-cat / 2-cat / 3M parity) +
        //     gentle two-sided damping (w_down = 0.5) when dbz_mod > dbz_obs + 10 dBZ + aloft core qv & qc seeding
        if (dbz_on_grid && w_p3 > 0.0) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t cid = static_cast<size_t>(j) * nx + i;
                        const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const float zdbz = e_dbz[eid];
                        const float zdbz_raw = e_dbz_raw[eid];
                        const bool is_wet = (zdbz >= static_cast<float>(gcfg.min_dbz));
                        const bool is_mrms_cell = (zdbz_raw > -150.0f && zdbz_raw < 900.0f);
                        if (!is_wet && !is_mrms_cell) continue;

                        const double rho_a = std::max(0.1, static_cast<double>(h_rho(k, gj, gi)));
                        const double pi_a  = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                        const double p_pa  = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                        const double z_agl = static_cast<double>(h_zs(k, gj, gi) - h_zw(0, gj, gi));
                        if (is_mrms_cell && z_agl < col_zmin_agl[cid]) {
                            col_zmin_agl[cid] = z_agl;
                        }

                        if (is_wet) {
                            ++st.n_wet_cells;
                            any_moisture_changed = true;
                            const double ze = std::pow(10.0, 0.1 * static_cast<double>(zdbz));
                            const double wa_cell = (w_on_grid && sup_ws_s[eid] >= 1) ? w_ana_s[eid] : 0.0;

                            double thp_m = 0.0, qv_m = 0.0;
                            for (int e = 0; e < ne; ++e) {
                                thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                                qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                            }
                            thp_m *= inv_ne;
                            qv_m  *= inv_ne;

                            for (int e = 0; e < ne; ++e) {
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                                double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                                double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double qc_v  = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                                double nc_v  = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                                double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                                double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                                double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                                double zi1_v  = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                                double zi2_v  = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;

                                double dbz_mod = -30.0;
                                if (has_3mom) {
                                    const double ql_v = qc_v + qr_v;
                                    double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                        static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                        static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    if (has_2cat) {
                                        ze_tot += has_3mom_cat2
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    }
                                    dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                                } else {
                                    dbz_mod = static_cast<double>(
                                        has_2cat
                                            ? ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k))
                                            : ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(T_k)));
                                }

                                double f_rain = std::max(0.0, std::min(1.0, (T_k - 271.15) / 4.0));
                                const bool confirmed_heavy_rain =
                                    (has_zdr && has_kdp && e_kdp[eid] > 0.5f && e_zdr[eid] > 0.8f && T_k > 268.0);
                                if (confirmed_heavy_rain) f_rain = std::max(f_rain, 0.85);
                                const double bb_prox = 1.0 - std::min(1.0, std::abs(T_k - 273.15) / 2.0);
                                const double ze_eff = confirmed_heavy_rain ? ze : (ze * (1.0 - 0.35 * bb_prox));

                                double qr_mp = 0.0, nr_mp = 0.0;
                                radar_p3::invert_ze_to_p3_rain(ze_eff, rho_a, qr_mp, nr_mp);
                                if (has_kdp && e_kdp[eid] > 0.3f && f_rain > 0.5) {
                                    double qr_kdp = std::min(radar_p3::kQMaxHydrometeor,
                                                             1.4e-3 * std::pow(static_cast<double>(e_kdp[eid]), 0.85) / rho_a);
                                    qr_mp = 0.5 * (qr_mp + qr_kdp);
                                }
                                const double f_rain_ze = (f_rain > 0.0) ? std::pow(f_rain, 4.0 / 7.0) : 0.0;
                                const double f_ice_ze  = (f_rain < 1.0) ? std::pow(1.0 - f_rain, 4.0 / 7.0) : 0.0;
                                const double qr_tgt = f_rain_ze * qr_mp;

                                double f_rime = std::max(0.0, std::min(0.95, (static_cast<double>(zdbz) - 25.0) / 30.0));
                                double rho_rime = 300.0 + 500.0 * f_rime;
                                if (has_rhohv && e_rho[eid] < 0.94f && zdbz >= 45.0f) {
                                    f_rime = std::max(f_rime, 0.85);
                                    rho_rime = 800.0;
                                } else if (has_zdr && e_zdr[eid] > 0.5f && zdbz < 35.0f && T_k < 268.0) {
                                    f_rime = std::min(f_rime, 0.15);
                                    rho_rime = 120.0;
                                }
                                double qi_full = 0.0, ni_full = 0.0;
                                radar_p3::invert_ze_to_p3_ice(ze_eff, rho_a, f_rime, qi_full, ni_full,
                                                              rho_rime, T_k, qc_v + qr_v);
                                if (qi_full > radar_p3::kQTiny && f_rain < 1.0) {
                                    const double qi_init = qi_full;
                                    const double dT_anvil = std::max(-40.0, std::min(0.0, T_k - 263.15));
                                    const double t_fac_3m = (1.0 - f_rime) * std::exp(0.15 * dT_anvil) + f_rime;
                                    const double qi_cold_cap = (T_k < 263.15 && f_rime < 0.5)
                                                                   ? std::min(radar_p3::kQMaxHydrometeor, 1.25 * qi_init)
                                                                   : radar_p3::kQMaxHydrometeor;
                                    for (int ic = 0; ic < 2; ++ic) {
                                        const double ni_chk  = radar_p3::diagnose_p3_ni(qi_full, rho_a, f_rime);
                                        const double qir_chk = f_rime * qi_full;
                                        const double bir_chk = qir_chk / std::max(50.0, rho_rime);
                                        const double ze_chk_raw = has_3mom
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                                  static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                                  static_cast<Real>(ni_chk),
                                                  static_cast<Real>(radar_p3::diagnose_p3_zi(qi_full, qir_chk, bir_chk, ni_chk, f_rime)),
                                                  static_cast<Real>(T_k), static_cast<Real>(qc_v + qr_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi_full),
                                                  static_cast<Real>(qir_chk), static_cast<Real>(bir_chk),
                                                  static_cast<Real>(ni_chk), static_cast<Real>(T_k),
                                                  static_cast<Real>(qc_v + qr_v));
                                        const double ze_chk = has_3mom ? (ze_chk_raw / std::max(1.0e-3, t_fac_3m)) : ze_chk_raw;
                                        if (ze_chk > 1.0e-3 && ze_chk < 0.96 * ze_eff) {
                                            const double scale_q = std::min(2.2, std::pow(ze_eff / ze_chk, 0.65));
                                            qi_full = std::min(qi_cold_cap, qi_full * scale_q);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                const double qi_tgt = f_ice_ze * qi_full;

                                radar_p3::nudge_p3_rain(qr_v, nr_v, qr_tgt, w_p3, rho_a);
                                if (has_2cat) {
                                    radar_p3::nudge_p3_ice_2cat(qi_v, qir_v, bir_v, ni_v, zi1_v,
                                                                qi2_v, qir2_v, bir2_v, ni2_v, zi2_v,
                                                                qi_tgt, f_rime, rho_rime, w_p3, rho_a, has_3mom);
                                } else {
                                    const double qi_pre = qi_v;
                                    radar_p3::nudge_p3_ice(qi_v, qir_v, bir_v, ni_v, qi_tgt, f_rime, rho_rime, w_p3, rho_a);
                                    if (has_3mom && qi_v > qi_pre) {
                                        zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, f_rime);
                                    }
                                }

                                if (dbz_mod > static_cast<double>(zdbz) + 10.0) {
                                    radar_p3::damp_p3_rain(qr_v, nr_v, qr_tgt, w_down_d, rho_a);
                                    if (has_2cat) {
                                        const double q_tot = qi_v + qi2_v;
                                        if (q_tot > qi_tgt && q_tot > radar_p3::kQTiny) {
                                            const double frac1 = qi_v / q_tot;
                                            const double frac2 = qi2_v / q_tot;
                                            radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt * frac1, w_down_d, rho_a, has_3mom);
                                            radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, qi_tgt * frac2, w_down_d, rho_a, has_3mom_cat2);
                                        }
                                    } else {
                                        radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_tgt, w_down_d, rho_a, has_3mom);
                                    }
                                }

                                radar_p3::seed_updraft_qc(qc_v, nc_v, qr_tgt, qi_tgt, static_cast<double>(zdbz),
                                                          T_k, z_agl, wa_cell, w_p3);

                                h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                                h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                                h_qc(e, k, gj, gi)  = StorageReal(static_cast<Real>(qc_v));
                                h_nc(e, k, gj, gi)  = StorageReal(static_cast<Real>(nc_v));
                                if (has_2cat) {
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                                }
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                            }

                            // Aloft-only spread-preserving mean-increment moistening (z_agl >= 600 m, dBZ >= 25 -> 0.96*qsat)
                            const double T_m = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m) * pi_a;
                            const double dqv = radar_p3::compute_core_qv_increment(
                                qv_m, calc_qsat_eff(T_m, p_pa), z_agl, static_cast<double>(zdbz), w_p3);
                            if (dqv > 0.0) {
                                const Real dqv_r = static_cast<Real>(dqv);
                                for (int e = 0; e < ne; ++e) h_qv(e, k, gj, gi) += dqv_r;
                            }
                        } else {
                            // Valid MRMS coverage below min_dbz: gentle two-sided damping when dbz_mod > dbz_obs + 10 dBZ
                            const double dbz_obs_eff = std::max(0.0, static_cast<double>(zdbz_raw));
                            for (int e = 0; e < ne; ++e) {
                                double qr_v  = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                double nr_v  = static_cast<double>(static_cast<float>(h_nr(e, k, gj, gi)));
                                double qi_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                double qir_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                double bir_v = static_cast<double>(static_cast<float>(h_bir(e, k, gj, gi)));
                                double ni_v  = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                double qi2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi))) : 0.0;
                                double qir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi))) : 0.0;
                                double bir2_v = has_2cat ? static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi))) : 0.0;
                                double ni2_v  = has_2cat ? static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi))) : 0.0;
                                if (qr_v <= radar_p3::kQTiny && qi_v <= radar_p3::kQTiny && qi2_v <= radar_p3::kQTiny) continue;
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                double zi1_v = has_3mom ? static_cast<double>(static_cast<float>(h_zi1(e, k, gj, gi))) : 0.0;
                                double zi2_v = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                double dbz_mod = -30.0;
                                if (has_3mom) {
                                    const double ql_v = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi))) + qr_v;
                                    double ze_tot = ensemble::compute_p3_rain_ze_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qr_v), static_cast<Real>(nr_v)) +
                                                    microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                        static_cast<Real>(rho_a), static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                        static_cast<Real>(bir_v), static_cast<Real>(ni_v), static_cast<Real>(zi1_v),
                                                        static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    if (has_2cat) {
                                        ze_tot += has_3mom_cat2
                                            ? microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v), static_cast<Real>(zi2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v))
                                            : ensemble::compute_p3_ice_ze_mm6_m3(
                                                  static_cast<Real>(rho_a), static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k), static_cast<Real>(ql_v));
                                    }
                                    dbz_mod = (ze_tot <= 1.0e-3) ? -30.0 : (10.0 * std::log10(ze_tot));
                                } else {
                                    dbz_mod = static_cast<double>(
                                        has_2cat
                                            ? ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(qi2_v), static_cast<Real>(qir2_v),
                                                  static_cast<Real>(bir2_v), static_cast<Real>(ni2_v),
                                                  static_cast<Real>(T_k))
                                            : ensemble::compute_p3_reflectivity_dbz(
                                                  static_cast<Real>(rho_a),
                                                  static_cast<Real>(qr_v), static_cast<Real>(nr_v),
                                                  static_cast<Real>(qi_v), static_cast<Real>(qir_v),
                                                  static_cast<Real>(bir_v), static_cast<Real>(ni_v),
                                                  static_cast<Real>(T_k)));
                                }
                                if (dbz_mod <= dbz_obs_eff + 10.0) continue;
                                const float ts_cell = static_cast<float>(h_tskin(0, gj, gi));
                                const float bt_thr_cell = (std::isfinite(ts_cell) && ts_cell > 180.0f && ts_cell < 340.0f)
                                                              ? (ts_cell - 9.0f) : 260.0f;
                                const bool goes_warm_clr = goes_ok &&
                                    (col_goes_bt[cid] > 160.0f && col_goes_bt[cid] < 340.0f) &&
                                    (col_goes_bt[cid] >= bt_thr_cell);
                                radar_p3::damp_p3_rain(qr_v, nr_v, 0.0, w_down_d, rho_a);
                                if (goes_warm_clr || T_k >= 268.15) {
                                    radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, 0.0, w_down_d, rho_a, has_3mom);
                                } else if (qi_v > radar_p3::kQTiny) {
                                    if (qir_v > 0.05 * qi_v) {
                                        const double keep_r = 1.0 - w_down_d;
                                        qir_v = std::max(0.0, qir_v * keep_r);
                                        bir_v = std::max(0.0, bir_v * keep_r);
                                        const double fr_new = std::max(0.0, std::min(1.0, qir_v / qi_v));
                                        ni_v = std::max(ni_v, radar_p3::diagnose_p3_ni(qi_v, rho_a, fr_new));
                                        if (has_3mom) zi1_v = radar_p3::diagnose_p3_zi(qi_v, qir_v, bir_v, ni_v, fr_new);
                                    }
                                    double qi_cap = 0.0, ni_cap = 0.0;
                                    radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                    if (qi_v > qi_cap) {
                                        radar_p3::damp_p3_ice(qi_v, qir_v, bir_v, ni_v, zi1_v, qi_cap, w_down_d, rho_a, has_3mom);
                                    }
                                }
                                if (has_2cat && (goes_warm_clr || T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                    radar_p3::damp_p3_ice(qi2_v, qir2_v, bir2_v, ni2_v, zi2_v, 0.0, w_down_d, rho_a, has_3mom_cat2);
                                }
                                any_moisture_changed = true;
                                h_qr(e, k, gj, gi)  = StorageReal(static_cast<Real>(qr_v));
                                h_nr(e, k, gj, gi)  = StorageReal(static_cast<Real>(nr_v));
                                h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi_v));
                                h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qir_v));
                                h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(bir_v));
                                h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni_v));
                                if (has_2cat) {
                                    h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(qi2_v));
                                    h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qir2_v));
                                    h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(bir2_v));
                                    h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(ni2_v));
                                }
                                if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(zi1_v));
                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(zi2_v));
                            }
                        }
                    }
                }
            }

            // Clear-air drying & sub-anvil precipitation removal when MRMS confirms clear air (-150 < dbz <= -50)
            if (goes_ok) {
                const double z_clear_top = (z_rad_max > 500.0) ? (z_rad_max + 2000.0) : 12000.0;
                const double z_clear_min = std::max(0.0, gcfg.clear_air_z_min_m);
                const double rh_clear_cap = std::max(0.5, std::min(1.0, gcfg.clear_air_qv_cap_rh));
                for (int j = 0; j < ny; ++j) {
                    const int gj = j + ng;
                    for (int i = 0; i < nx; ++i) {
                        const int gi = i + ng;
                        const size_t cid = static_cast<size_t>(j) * nx + i;
                        if (col_cov[cid] == 0 || col_echo[cid] != 0) continue;
                        const float ts_col = static_cast<float>(h_tskin(0, gj, gi));
                        const float bt_thresh = (std::isfinite(ts_col) && ts_col > 180.0f && ts_col < 340.0f)
                                                    ? (ts_col - 10.0f) : 260.0f;
                        if (col_goes_bt[cid] <= 160.0f || col_goes_bt[cid] >= 340.0f) continue;
                        const bool warm_clear = (col_goes_bt[cid] >= bt_thresh);
                        const double z_beam_floor = (col_zmin_agl[cid] < 1.0e8)
                                                        ? std::max(0.0, col_zmin_agl[cid] - 250.0)
                                                        : 0.0;
                        any_moisture_changed = true;
                        const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                        for (int k = 0; k < nz; ++k) {
                            const double z_agl = static_cast<double>(h_zs(k, gj, gi)) - h_topo;
                            if (z_agl > z_clear_top) break;
                            if (!warm_clear && z_beam_floor > 1500.0 && z_agl < z_beam_floor) continue;
                            const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                            const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                            for (int e = 0; e < ne; ++e) {
                                const double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                                if (warm_clear) {
                                    h_qc(e, k, gj, gi) = StorageReal(0.0f); h_nc(e, k, gj, gi) = StorageReal(0.0f);
                                    h_qr(e, k, gj, gi) = StorageReal(0.0f); h_nr(e, k, gj, gi) = StorageReal(0.0f);
                                    h_qi(e, k, gj, gi) = StorageReal(0.0f); h_qir(e, k, gj, gi) = StorageReal(0.0f);
                                    h_bir(e, k, gj, gi) = StorageReal(0.0f); h_ni(e, k, gj, gi) = StorageReal(0.0f);
                                    if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                                    if (has_2cat) {
                                        h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                        h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                        h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                        h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                        if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                                    }
                                    if (z_agl >= z_clear_min) {
                                        const Real q_cap = static_cast<Real>(rh_clear_cap * calc_qsat_eff(T_k, p_pa));
                                        if (h_qv(e, k, gj, gi) > q_cap) h_qv(e, k, gj, gi) = q_cap;
                                    }
                                } else {
                                    // Cold GOES cirrus over MRMS clear air: remove sub-anvil precip, preserve cold cloud ice & cirrus ni
                                    const double qr_pre = static_cast<double>(static_cast<float>(h_qr(e, k, gj, gi)));
                                    h_qr(e, k, gj, gi) = StorageReal(0.0f);
                                    h_nr(e, k, gj, gi) = StorageReal(0.0f);
                                    // Where low-level radar confirms clear air above the PBL (z_agl >= 800 m) and
                                    // the model had warm false rain (T >= 268.15 K, qr > 1e-5), gently attenuate warm qc
                                    // and cap qv at 0.92 * qsat to prevent immediate false-rain re-nucleation.
                                    if (T_k >= 268.15 && qr_pre > 1.0e-5 && z_agl >= std::max(800.0, z_clear_min)) {
                                        const double qc_pre = static_cast<double>(static_cast<float>(h_qc(e, k, gj, gi)));
                                        if (qc_pre > 0.0) {
                                            h_qc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * qc_pre));
                                            const double nc_pre = static_cast<double>(static_cast<float>(h_nc(e, k, gj, gi)));
                                            if (nc_pre > 0.0) {
                                                h_nc(e, k, gj, gi) = StorageReal(static_cast<Real>(0.35 * nc_pre));
                                            }
                                        }
                                        const Real q_cap = static_cast<Real>(0.92 * calc_qsat_eff(T_k, p_pa));
                                        if (h_qv(e, k, gj, gi) > q_cap) {
                                            h_qv(e, k, gj, gi) = q_cap;
                                        }
                                    }
                                    const double qi1_v  = static_cast<double>(static_cast<float>(h_qi(e, k, gj, gi)));
                                    const double qir1_v = static_cast<double>(static_cast<float>(h_qir(e, k, gj, gi)));
                                    if (qi1_v > radar_p3::kQTiny && T_k >= 268.15) {
                                        h_qi(e, k, gj, gi)  = StorageReal(0.0f);
                                        h_qir(e, k, gj, gi) = StorageReal(0.0f);
                                        h_bir(e, k, gj, gi) = StorageReal(0.0f);
                                        h_ni(e, k, gj, gi)  = StorageReal(0.0f);
                                        if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(0.0f);
                                    } else if (qi1_v > radar_p3::kQTiny) {
                                        const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                        double qi_cap = 0.0, ni_cap = 0.0;
                                        radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap, ni_cap, 300.0, T_k, 0.0);
                                        const bool needs_derime = (qir1_v > 0.05 * qi1_v);
                                        const bool needs_cap    = (qi1_v > qi_cap);
                                        if (needs_derime || needs_cap) {
                                            double q1  = qi1_v;
                                            double qr1 = 0.0;
                                            double b1  = 0.0;
                                            const double ni1_old = static_cast<double>(static_cast<float>(h_ni(e, k, gj, gi)));
                                            double n1  = std::max(ni1_old, radar_p3::diagnose_p3_ni(q1, rho_a, 0.0));
                                            double z1  = has_3mom ? radar_p3::diagnose_p3_zi(q1, qr1, b1, n1, 0.0) : 0.0;
                                            if (needs_cap) {
                                                radar_p3::damp_p3_ice(q1, qr1, b1, n1, z1, qi_cap, 1.0, rho_a, has_3mom);
                                            }
                                            h_qi(e, k, gj, gi)  = StorageReal(static_cast<Real>(q1));
                                            h_qir(e, k, gj, gi) = StorageReal(static_cast<Real>(qr1));
                                            h_bir(e, k, gj, gi) = StorageReal(static_cast<Real>(b1));
                                            h_ni(e, k, gj, gi)  = StorageReal(static_cast<Real>(n1));
                                            if (has_3mom) h_zi1(e, k, gj, gi) = StorageReal(static_cast<Real>(z1));
                                        }
                                    }
                                    if (has_2cat) {
                                        const double qi2_v  = static_cast<double>(static_cast<float>(h_qi2(e, k, gj, gi)));
                                        const double qir2_v = static_cast<double>(static_cast<float>(h_qir2(e, k, gj, gi)));
                                        if (qi2_v > radar_p3::kQTiny && (T_k >= 263.15 || qir2_v > 0.15 * qi2_v)) {
                                            h_qi2(e, k, gj, gi)  = StorageReal(0.0f);
                                            h_qir2(e, k, gj, gi) = StorageReal(0.0f);
                                            h_bir2(e, k, gj, gi) = StorageReal(0.0f);
                                            h_ni2(e, k, gj, gi)  = StorageReal(0.0f);
                                            if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(0.0f);
                                        } else if (qi2_v > radar_p3::kQTiny) {
                                            const double rho_a = std::max(0.05, p_pa / (phys::Rd * std::max(180.0, T_k)));
                                            double qi_cap2 = 0.0, ni_cap2 = 0.0;
                                            radar_p3::invert_dbz_to_p3_ice(12.0, rho_a, 0.0, qi_cap2, ni_cap2, 300.0, T_k, 0.0);
                                            if (qi2_v > qi_cap2) {
                                                double q2 = qi2_v, qr2 = qir2_v;
                                                double b2 = static_cast<double>(static_cast<float>(h_bir2(e, k, gj, gi)));
                                                double n2 = static_cast<double>(static_cast<float>(h_ni2(e, k, gj, gi)));
                                                double z2 = has_3mom_cat2 ? static_cast<double>(static_cast<float>(h_zi2(e, k, gj, gi))) : 0.0;
                                                radar_p3::damp_p3_ice(q2, qr2, b2, n2, z2, qi_cap2, 1.0, rho_a, has_3mom_cat2);
                                                h_qi2(e, k, gj, gi)  = StorageReal(static_cast<Real>(q2));
                                                h_qir2(e, k, gj, gi) = StorageReal(static_cast<Real>(qr2));
                                                h_bir2(e, k, gj, gi) = StorageReal(static_cast<Real>(b2));
                                                h_ni2(e, k, gj, gi)  = StorageReal(static_cast<Real>(n2));
                                                if (has_3mom_cat2) h_zi2(e, k, gj, gi) = StorageReal(static_cast<Real>(z2));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5b. Updraft-core thermodynamic balance: strictly aloft (z_agl >= 800 m, sup >= 1, zero downdrafts)
        //     triggered by (zdr_col_depth >= 500 m && dBZ >= 25) OR (w_ana >= 1.5 m/s && dBZ >= 20),
        //     so it works natively even when direct w nudging is off (w_w_2plus == 0, w_w_1dir == 0).
        const bool can_updraft = gcfg.enable_updraft_balance && dbz_on_grid &&
                                 ((zdr_col_ok && (uv_on_grid || w_on_grid)) || w_on_grid);
        if (can_updraft) {
            std::vector<double> col_dth(nz, 0.0);
            std::vector<double> col_dqv(nz, 0.0);
            std::vector<double> col_dpi(nz, 0.0);

            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t cid = static_cast<size_t>(j) * nx + i;
                    const double h_topo = static_cast<double>(h_zw(0, gj, gi));
                    const float zdr_col_m = col_zdr_col[cid];
                    const bool has_zdr_col_up = (zdr_col_ok && zdr_col_m >= static_cast<float>(gcfg.updraft_zdr_col_min_m));

                    bool col_mod = false;
                    std::fill(col_dth.begin(), col_dth.end(), 0.0);
                    std::fill(col_dqv.begin(), col_dqv.end(), 0.0);

                    for (int k = 0; k < nz; ++k) {
                        const double z_agl = static_cast<double>(h_zs(k, gj, gi)) - h_topo;
                        if (z_agl < gcfg.updraft_z_agl_min_m) continue;

                        const size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                        const uint8_t sup_k = std::max(sup_uv_s[eid], sup_ws_s[eid]);
                        if (sup_k < 1) continue;
                        const double tap_k = (sup_uv_s[eid] > 0) ? taper_uv_s[eid] : taper_ws_s[eid];
                        if (tap_k <= 0.0) continue;

                        const bool has_w_s = (w_on_grid && sup_ws_s[eid] >= 1);
                        const double wa = has_w_s ? w_ana_s[eid] : 0.0;
                        // Strictly zero downdraft touch
                        if (has_w_s && wa < 0.0) continue;

                        const float zdbz = e_dbz[eid];
                        const bool trig_zdr = has_zdr_col_up && (zdbz >= static_cast<float>(gcfg.updraft_zdr_dbz_min));
                        const bool trig_w   = has_w_s && (wa >= gcfg.updraft_w_min_ms) &&
                                              (zdbz >= static_cast<float>(gcfg.updraft_dbz_min));
                        if (!trig_zdr && !trig_w) continue;

                        const double sw_term  = trig_w ? std::max(0.0, wa / 8.0) : 0.0;
                        const double zdr_term = trig_zdr ? std::max(0.0, static_cast<double>(zdr_col_m) / 2000.0) : 0.0;
                        const double s_up     = std::max(0.0, std::min(1.0, std::max(sw_term, zdr_term)));
                        const double f_sup    = tap_k * ((sup_k >= 2) ? 1.0 : 0.5);
                        const double dtheta   = std::max(0.0, std::min(gcfg.updraft_max_dtheta_k,
                                                gcfg.updraft_max_dtheta_k * s_up * f_sup));

                        const double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                        const double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);

                        double thp_m = 0.0, qv_m = 0.0;
                        for (int e = 0; e < ne; ++e) {
                            thp_m += static_cast<double>(h_thp(e, k, gj, gi));
                            qv_m  += static_cast<double>(h_qv(e, k, gj, gi));
                        }
                        thp_m *= inv_ne;
                        qv_m  *= inv_ne;

                        const double T_new_m = (static_cast<double>(h_thbar(k, gj, gi)) + thp_m + dtheta) * pi_a;
                        const double q_tgt = std::max(0.0, std::min(1.0, gcfg.updraft_rh_target)) *
                                             calc_qsat_eff(T_new_m, p_pa);
                        const double dqv = std::max(0.0, q_tgt - qv_m) * f_sup;

                        if (dtheta > 0.0 || dqv > 0.0) {
                            for (int e = 0; e < ne; ++e) {
                                h_thp(e, k, gj, gi) += static_cast<Real>(dtheta);
                                h_qv(e, k, gj, gi)  += static_cast<Real>(dqv);
                            }
                            col_dth[k] = dtheta;
                            col_dqv[k] = dqv;
                            col_mod = true;
                            ++st.n_updraft_cells;
                            if (trig_zdr) ++st.n_zdr_col_updraft_cells;
                            st.max_dtheta_applied = std::max(st.max_dtheta_applied, dtheta);
                        }
                    }

                    // Incremental local hydrostatic Exner pressure rebalance on ONLY modified updraft columns
                    if (col_mod) {
                        any_thermo_changed = true;
                        any_moisture_changed = true;
                        if (gcfg.enable_hydrostatic_rebal && nz >= 2) {
                            const double g_cp = double(phys::g) / double(phys::cp);
                            auto eval_col_thv_old_new = [&](int kk, double& thv_old_out, double& thv_new_out) {
                                double thp_n = 0.0, qv_n = 0.0;
                                for (int e = 0; e < ne; ++e) {
                                    thp_n += static_cast<double>(h_thp(e, kk, gj, gi));
                                    qv_n  += std::max(0.0, static_cast<double>(h_qv(e, kk, gj, gi)));
                                }
                                thp_n *= inv_ne;
                                qv_n  *= inv_ne;
                                const double thb_k = static_cast<double>(h_thbar(kk, gj, gi));
                                const double thp_o = thp_n - col_dth[kk];
                                const double qv_o  = std::max(0.0, qv_n - col_dqv[kk]);
                                thv_new_out = std::max(100.0, (thb_k + thp_n) * (1.0 + phys::rv_rd_m1 * qv_n));
                                thv_old_out = std::max(100.0, (thb_k + thp_o) * (1.0 + phys::rv_rd_m1 * qv_o));
                            };
                            col_dpi[nz - 1] = 0.0;
                            double thv_old_hi = 0.0, thv_new_hi = 0.0;
                            eval_col_thv_old_new(nz - 1, thv_old_hi, thv_new_hi);
                            for (int k = nz - 2; k >= 0; --k) {
                                double thv_old_lo = 0.0, thv_new_lo = 0.0;
                                eval_col_thv_old_new(k, thv_old_lo, thv_new_lo);
                                const double dzm = static_cast<double>(h_zs(k + 1, gj, gi) - h_zs(k, gj, gi));
                                const double thv_old_m = std::max(100.0, 0.5 * (thv_old_lo + thv_old_hi));
                                const double thv_new_m = std::max(100.0, 0.5 * (thv_new_lo + thv_new_hi));
                                const double ddpi_dz = g_cp * (1.0 / thv_old_m - 1.0 / thv_new_m);
                                col_dpi[k] = col_dpi[k + 1] - ddpi_dz * dzm;
                                thv_old_hi = thv_old_lo;
                                thv_new_hi = thv_new_lo;
                            }
                            for (int k = 0; k < nz; ++k) {
                                const Real dp = static_cast<Real>(col_dpi[k]);
                                for (int e = 0; e < ne; ++e) h_pip(e, k, gj, gi) += dp;
                            }
                        }
                    }
                }
            }
        }

        if (any_thermo_changed) {
            Kokkos::deep_copy(state.theta_p, h_thp);
            Kokkos::deep_copy(state.pi_p, h_pip);
            bc::fill_scalar_halos(state.theta_p, grid.cfg);
            bc::fill_scalar_halos(state.pi_p, grid.cfg);
        }
        if (any_moisture_changed) {
            Kokkos::deep_copy(state.qv, h_qv);
            Kokkos::deep_copy(state.qc, h_qc);
            Kokkos::deep_copy(state.nc, h_nc);
            Kokkos::deep_copy(state.qr, h_qr);
            Kokkos::deep_copy(state.nr, h_nr);
            Kokkos::deep_copy(state.qi, h_qi);
            Kokkos::deep_copy(state.qir, h_qir);
            Kokkos::deep_copy(state.bir, h_bir);
            Kokkos::deep_copy(state.ni, h_ni);
            if (has_2cat) {
                Kokkos::deep_copy(state.qi2, h_qi2);
                Kokkos::deep_copy(state.qir2, h_qir2);
                Kokkos::deep_copy(state.bir2, h_bir2);
                Kokkos::deep_copy(state.ni2, h_ni2);
            }
            if (has_3mom) Kokkos::deep_copy(state.zi1, h_zi1);
            if (has_3mom_cat2) Kokkos::deep_copy(state.zi2, h_zi2);
            bc::fill_moisture_halos(state, grid.cfg);
        }
    }

    if (stats_out) *stats_out = st;
    return (st.n_uv_cells > 0 || st.n_w_levels > 0 || st.n_wet_cells > 0 ||
            st.n_updraft_cells > 0 || any_moisture_changed);
#else
    (void)path; (void)grid; (void)ref; (void)gcfg; (void)state; (void)helm;
    (void)stats_out; (void)ext_rhs; (void)ext_dphi;
    return false;
#endif
}


}  // namespace echo::io
