#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "dynamics/boundary.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <vector>

namespace echo::io {

using namespace detail;

namespace {

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
struct RawCompactLBC {
    int nz = 0, ny = 0, nx = 0, ny_syn = 0, nx_syn = 0, n_rim = 0;
    double sy = 0.0, sx = 0.0;
    std::vector<float> syn, west, east, south, north;

    static bool validate_buf(const std::vector<float>& buf, const char* label, int tidx) {
        for (size_t idx = 0; idx < buf.size(); ++idx) {
            const float v = buf[idx];
            if (!std::isfinite(v) || std::fabs(v) >= 1.0e10f) {
                std::cerr << "[ECHO IO] Corrupted/incomplete LBC variable '" << label
                          << "' at time slice " << tidx << " (value=" << v
                          << "; likely truncated NetCDF fill value — rebuild echo_lbc.nc)\n";
                return false;
            }
        }
        return true;
    }

    bool read(int ncid, int v_syn, int v_west, int v_east, int v_south, int v_north,
              int tidx, int nz_in, int ny_in, int nx_in, int nys, int nxs, int nrim,
              const char* var_name = "lbc") {
        if (v_syn < 0) return false;
        nz = nz_in; ny = ny_in; nx = nx_in; ny_syn = nys; nx_syn = nxs; n_rim = nrim;
        sy = (ny > 1 && ny_syn > 1) ? static_cast<double>(ny_syn - 1) / static_cast<double>(ny - 1) : 0.0;
        sx = (nx > 1 && nx_syn > 1) ? static_cast<double>(nx_syn - 1) / static_cast<double>(nx - 1) : 0.0;

        auto get4 = [&](int vid, size_t d1, size_t d2, std::vector<float>& buf, const char* part) -> bool {
            buf.resize(static_cast<size_t>(nz) * d1 * d2);
            size_t st[4] = {static_cast<size_t>(tidx), 0, 0, 0};
            size_t ct[4] = {1, static_cast<size_t>(nz), d1, d2};
            if (nc_get_vara_float(ncid, vid, st, ct, buf.data()) != NC_NOERR) return false;
            std::string lbl = std::string(var_name) + "_" + part;
            return validate_buf(buf, lbl.c_str(), tidx);
        };
        if (!get4(v_syn, static_cast<size_t>(ny_syn), static_cast<size_t>(nx_syn), syn, "syn")) return false;
        if (n_rim > 0) {
            if (v_west >= 0 && !get4(v_west, static_cast<size_t>(ny), static_cast<size_t>(n_rim), west, "west")) return false;
            if (v_east >= 0 && !get4(v_east, static_cast<size_t>(ny), static_cast<size_t>(n_rim), east, "east")) return false;
            if (v_south >= 0 && !get4(v_south, static_cast<size_t>(n_rim), static_cast<size_t>(nx), south, "south")) return false;
            if (v_north >= 0 && !get4(v_north, static_cast<size_t>(n_rim), static_cast<size_t>(nx), north, "north")) return false;
        }
        return true;
    }

    float sample(int k, int j0, int i0) const {
        const int j = std::max(0, std::min(ny - 1, j0));
        const int i = std::max(0, std::min(nx - 1, i0));
        const int nr = std::min(n_rim, std::min(ny, nx));
        if (nr > 0) {
            if (i < nr && !west.empty()) return west[(static_cast<size_t>(k) * ny + j) * n_rim + i];
            if (i >= nx - nr && !east.empty()) return east[(static_cast<size_t>(k) * ny + j) * n_rim + (i - (nx - nr))];
            if (j < nr && !south.empty()) return south[(static_cast<size_t>(k) * n_rim + j) * nx + i];
            if (j >= ny - nr && !north.empty()) return north[(static_cast<size_t>(k) * n_rim + (j - (ny - nr))) * nx + i];
        }
        const double fy = j * sy;
        const double fx = i * sx;
        const int js0 = std::min(ny_syn - 1, std::max(0, static_cast<int>(fy)));
        const int is0 = std::min(nx_syn - 1, std::max(0, static_cast<int>(fx)));
        const int js1 = std::min(ny_syn - 1, js0 + 1);
        const int is1 = std::min(nx_syn - 1, is0 + 1);
        const float wy = static_cast<float>(fy - js0);
        const float wx = static_cast<float>(fx - is0);
        const size_t ks = static_cast<size_t>(k) * ny_syn * nx_syn;
        const float f00 = syn[ks + static_cast<size_t>(js0) * nx_syn + is0];
        const float f01 = syn[ks + static_cast<size_t>(js0) * nx_syn + is1];
        const float f10 = syn[ks + static_cast<size_t>(js1) * nx_syn + is0];
        const float f11 = syn[ks + static_cast<size_t>(js1) * nx_syn + is1];
        return (f00 + wx * (f01 - f00)) * (1.0f - wy) + (f10 + wx * (f11 - f10)) * wy;
    }
};
#endif

}  // namespace

// ============================================================================
// Time-Varying Davies LBC Streamer (echo_lbc.nc)
// ============================================================================
LBCStreamer::~LBCStreamer() { close(); }

void LBCStreamer::cancel_prefetch_() {
    if (prefetch_thread_.joinable()) {
        prefetch_thread_.join();
    }
    prefetch_tidx_ = -1;
    prefetch_payload_ = HostSlicePayload{};
}

void LBCStreamer::close() {
    cancel_prefetch_();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ >= 0) {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        nc_close(ncid_);
        ncid_ = -1;
    }
#endif
    times_s_.clear();
    cached_idx_[0] = cached_idx_[1] = -1;
    is_compact_ = false;
    has_z0_eff_ = false;
    n_rim_ = 0;
    ny_syn_ = 0;
    nx_syn_ = 0;
    v_u_ = v_v_ = v_th_ = v_qv_ = v_pi_ = -1;
    cv_u_ = cv_v_ = cv_th_ = cv_qv_ = cv_pi_ = {};
}

bool LBCStreamer::open(const std::string& path, const Grid& grid, int davies_width) {
    close();
    (void)davies_width;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    {
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (nc_open(path.c_str(), NC_NOWRITE, &ncid_) != NC_NOERR) {
        std::cerr << "[ECHO IO] Failed to open LBC file: " << path << "\n";
        return false;
    }

    std::string fmt_attr;
    int d_t = -1, d_z = -1, d_y = -1, d_x = -1, d_ys = -1, d_xs = -1;
    size_t nt = 0, nz = 0, ny = 0, nx = 0;
    const bool has_compact =
        (get_att_string_opt(ncid_, "format", fmt_attr) && fmt_attr == "ECHO_COMPACT_LBC_V1") ||
        (nc_inq_dimid(ncid_, "y_syn", &d_ys) == NC_NOERR && nc_inq_dimid(ncid_, "x_syn", &d_xs) == NC_NOERR);

    if (has_compact) {
        size_t nys = 0, nxs = 0, nrim = 0;
        int d_rim = -1;
        if (nc_inq_dimid(ncid_, "time", &d_t) != NC_NOERR ||
            nc_inq_dimid(ncid_, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y_e", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x_e", &d_x) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y_syn", &d_ys) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x_syn", &d_xs) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_t, &nt) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_z, &nz) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_y, &ny) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_x, &nx) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_ys, &nys) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_xs, &nxs) != NC_NOERR) {
            std::cerr << "[ECHO IO] Compact LBC missing required dims in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_dimid(ncid_, "rim", &d_rim) == NC_NOERR) {
            nc_inq_dimlen(ncid_, d_rim, &nrim);
        }
        if (static_cast<int>(nz) != grid.cfg.nz || static_cast<int>(ny) != grid.cfg.ny ||
            static_cast<int>(nx) != grid.cfg.nx || nt == 0 || nys == 0 || nxs == 0) {
            std::cerr << "[ECHO IO] Compact LBC grid mismatch in " << path << "\n";
            close();
            return false;
        }
        is_compact_ = true;
        ny_syn_ = static_cast<int>(nys);
        nx_syn_ = static_cast<int>(nxs);
        n_rim_  = static_cast<int>(nrim);

        auto lookup_compact = [&](const std::string& base, CompactVarIds& out_ids, bool required) -> bool {
            if (nc_inq_varid(ncid_, (base + "_syn").c_str(), &out_ids.syn) != NC_NOERR) {
                out_ids = {};
                return !required;
            }
            if (n_rim_ > 0) {
                if (nc_inq_varid(ncid_, (base + "_west").c_str(), &out_ids.west) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_east").c_str(), &out_ids.east) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_south").c_str(), &out_ids.south) != NC_NOERR ||
                    nc_inq_varid(ncid_, (base + "_north").c_str(), &out_ids.north) != NC_NOERR) {
                    out_ids = {};
                    return !required;
                }
            }
            return true;
        };
        // Prefer perturbation theta_p = theta - theta_bar(z_s) in compact LBCs
        // to eliminate coarse-grid terrain interpolation bias; fall back to legacy total theta.
        lookup_compact("theta_p", cv_th_, false);
        th_is_pert_ = (cv_th_.syn >= 0);
        if (!lookup_compact("u", cv_u_, true) ||
            !lookup_compact("v", cv_v_, true) ||
            (!th_is_pert_ && !lookup_compact("theta", cv_th_, true)) ||
            !lookup_compact("qv", cv_qv_, true)) {
            std::cerr << "[ECHO IO] Compact LBC missing (u, v, theta/theta_p, qv) compact vars in " << path << "\n";
            close();
            return false;
        }
        lookup_compact("pi_p", cv_pi_, false);
    } else {
        if (nc_inq_dimid(ncid_, "time", &d_t) != NC_NOERR ||
            nc_inq_dimid(ncid_, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid_, "y", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid_, "x", &d_x) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_t, &nt) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_z, &nz) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_y, &ny) != NC_NOERR ||
            nc_inq_dimlen(ncid_, d_x, &nx) != NC_NOERR) {
            std::cerr << "[ECHO IO] LBC missing (time, z, y, x) dims in " << path << "\n";
            close();
            return false;
        }
        if (static_cast<int>(nz) != grid.cfg.nz || static_cast<int>(ny) != grid.cfg.ny ||
            static_cast<int>(nx) != grid.cfg.nx || nt == 0) {
            std::cerr << "[ECHO IO] LBC grid mismatch in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_varid(ncid_, "u", &v_u_) != NC_NOERR ||
            nc_inq_varid(ncid_, "v", &v_v_) != NC_NOERR ||
            nc_inq_varid(ncid_, "theta", &v_th_) != NC_NOERR ||
            nc_inq_varid(ncid_, "qv", &v_qv_) != NC_NOERR) {
            std::cerr << "[ECHO IO] LBC missing (u, v, theta, qv) in " << path << "\n";
            close();
            return false;
        }
        if (nc_inq_varid(ncid_, "pi_p", &v_pi_) != NC_NOERR) v_pi_ = -1;
    }

    int v_t = -1;
    if (nc_inq_varid(ncid_, "time_s", &v_t) != NC_NOERR &&
        nc_inq_varid(ncid_, "time", &v_t) != NC_NOERR) {
        close();
        return false;
    }
    times_s_.resize(nt);
    if (nc_get_var_double(ncid_, v_t, times_s_.data()) != NC_NOERR) {
        nc_close(ncid_);
        ncid_ = -1;
        return false;
    }
    } // unlock netcdf_io_mutex()

    cfg_      = grid.cfg;
    proj_     = grid.proj;
    h_lon_    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    h_zs_     = grid.host_z_s();
    h_zw_     = grid.host_z_w();
    has_z0_eff_ = false;

    const int rim_w = cfg_.ng + std::max({is_compact_ ? n_rim_ : 0, std::max(0, davies_width) + 6, 16});
    const int nys = is_compact_ ? ny_syn_ : std::max(2, (cfg_.ny + 7) / 8);
    const int nxs = is_compact_ ? nx_syn_ : std::max(2, (cfg_.nx + 7) / 8);
    const Real sy = (cfg_.ny > 1 && nys > 1)
                        ? static_cast<Real>(nys - 1) / static_cast<Real>(cfg_.ny - 1)
                        : Real(0.0);
    const Real sx = (cfg_.nx > 1 && nxs > 1)
                        ? static_cast<Real>(nxs - 1) / static_cast<Real>(cfg_.nx - 1)
                        : Real(0.0);
    const Real y0 = static_cast<Real>(cfg_.ng);
    const Real x0 = static_cast<Real>(cfg_.ng);

    for (int s = 0; s < 2; ++s) {
        u_buf_[s].allocate("lbc.u_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot() + 1,
                           rim_w, nys, nxs, y0, sy, x0 + Real(0.5), sx);
        v_buf_[s].allocate("lbc.v_b", cfg_.nz, cfg_.ny_tot() + 1, cfg_.nx_tot(),
                           rim_w, nys, nxs, y0 + Real(0.5), sy, x0, sx);
        thp_buf_[s].allocate("lbc.thp_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                             rim_w, nys, nxs, y0, sy, x0, sx);
        pip_buf_[s].allocate("lbc.pip_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                             rim_w, nys, nxs, y0, sy, x0, sx);
        qv_buf_[s].allocate("lbc.qv_b", cfg_.nz, cfg_.ny_tot(), cfg_.nx_tot(),
                            rim_w, nys, nxs, y0, sy, x0, sx);
        cached_idx_[s] = -1;
    }
    auto make_geom = [](const CompactLBCField& f) -> SlabGeom {
        return SlabGeom{f.ny, f.nx, f.n_rim_x, f.n_rim_y, f.ny_syn, f.nx_syn};
    };
    u_geom_      = make_geom(u_buf_[0]);
    v_geom_      = make_geom(v_buf_[0]);
    scalar_geom_ = make_geom(thp_buf_[0]);
    return true;
#else
    (void)path; (void)grid;
    return false;
#endif
}

bool LBCStreamer::load_slice_to_host_(int tidx, const ReferenceState::HostRefView& h_thb,
                                      HostSlicePayload& out) const {
    out = HostSlicePayload{};
    out.tidx = tidx;
    out.ok = false;
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ < 0 || tidx < 0 || tidx >= static_cast<int>(times_s_.size())) return false;
    const int nz = cfg_.nz;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;

    RawCompactLBC cu, cv, cth, cqv, cpi;
    std::vector<float> su, sv, sth, sqv, spi;
    bool has_pi = false;

    {
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (is_compact_) {
        if (!cu.read(ncid_, cv_u_.syn, cv_u_.west, cv_u_.east, cv_u_.south, cv_u_.north,
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "u") ||
            !cv.read(ncid_, cv_v_.syn, cv_v_.west, cv_v_.east, cv_v_.south, cv_v_.north,
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "v") ||
            !cth.read(ncid_, cv_th_.syn, cv_th_.west, cv_th_.east, cv_th_.south, cv_th_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, th_is_pert_ ? "theta_p" : "theta") ||
            !cqv.read(ncid_, cv_qv_.syn, cv_qv_.west, cv_qv_.east, cv_qv_.south, cv_qv_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "qv")) {
            return false;
        }
        if (cv_pi_.syn >= 0) {
            has_pi = cpi.read(ncid_, cv_pi_.syn, cv_pi_.west, cv_pi_.east, cv_pi_.south, cv_pi_.north,
                              tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_, "pi_p");
            if (!has_pi) return false;
        }
    } else {
        size_t n3 = static_cast<size_t>(nz) * ny * nx;
        size_t start[4] = {static_cast<size_t>(tidx), 0, 0, 0};
        size_t count[4] = {1, static_cast<size_t>(nz), static_cast<size_t>(ny), static_cast<size_t>(nx)};
        su.resize(n3);
        sv.resize(n3);
        sth.resize(n3);
        sqv.resize(n3);
        if (nc_get_vara_float(ncid_, v_u_, start, count, su.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_v_, start, count, sv.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_th_, start, count, sth.data()) != NC_NOERR ||
            nc_get_vara_float(ncid_, v_qv_, start, count, sqv.data()) != NC_NOERR) {
            return false;
        }
        if (!RawCompactLBC::validate_buf(su, "u", tidx) ||
            !RawCompactLBC::validate_buf(sv, "v", tidx) ||
            !RawCompactLBC::validate_buf(sth, "theta", tidx) ||
            !RawCompactLBC::validate_buf(sqv, "qv", tidx)) {
            return false;
        }
        if (v_pi_ >= 0) {
            spi.resize(n3);
            has_pi = (nc_get_vara_float(ncid_, v_pi_, start, count, spi.data()) == NC_NOERR);
            if (has_pi && !RawCompactLBC::validate_buf(spi, "pi_p", tidx)) {
                return false;
            }
        }
    }
    } // unlock netcdf_io_mutex()

    auto idx3 = [ny, nx](int k, int j0, int i0) -> size_t {
        int jj = std::max(0, std::min(ny - 1, j0));
        int ii = std::max(0, std::min(nx - 1, i0));
        return (static_cast<size_t>(k) * ny + jj) * nx + ii;
    };

    auto eval_uv = [&](int k, int j0, int i0, float& ug_out, float& vg_out) {
        const int jj = std::max(0, std::min(ny - 1, j0));
        const int ii = std::max(0, std::min(nx - 1, i0));
        float ue = is_compact_ ? cu.sample(k, jj, ii) : su[idx3(k, jj, ii)];
        float ve = is_compact_ ? cv.sample(k, jj, ii) : sv[idx3(k, jj, ii)];
        if (cfg_.enable_map_factors) {
            double lon_deg = static_cast<double>(h_lon_(jj + ng, ii + ng));
            proj_.earth_to_grid_wind(ue, ve, lon_deg, ug_out, vg_out);
        } else {
            ug_out = ue;
            vg_out = ve;
        }
        // MOST surface-layer log-profile anchoring for z_agl < 160 m (matches load_init_netcdf
        // so Davies LBCs never pull k=0..2 rim winds up toward 925 hPa free-atmosphere speeds)
        constexpr double z_blend_top = 160.0;
        if (has_z0_eff_ && k >= 0 && k < cfg_.nz) {
            const int gj = jj + ng;
            const int gi = ii + ng;
            double z_agl = std::max(5.0, static_cast<double>(h_zs_(k, gj, gi) - h_zw_(0, gj, gi)));
            if (z_agl < z_blend_top) {
                double z0_eff = std::max(1.0e-4, std::min(0.25 * z_agl, static_cast<double>(h_z0_eff_(gj, gi))));
                double taper = std::log(z_agl / z0_eff) / std::max(0.5, std::log(z_blend_top / z0_eff));
                taper = std::max(0.50, std::min(1.0, taper));
                ug_out *= static_cast<float>(taper);
                vg_out *= static_cast<float>(taper);
            }
        }
    };

    auto fill_slab = [&](const SlabGeom& geom, HostCompactSlab& dst, auto&& eval_fn) {
        dst.nz = nz;
        dst.ny = geom.ny;
        dst.nx = geom.nx;
        dst.n_rim_x = geom.n_rim_x;
        dst.n_rim_y = geom.n_rim_y;
        dst.ny_syn = geom.ny_syn;
        dst.nx_syn = geom.nx_syn;
        const int fny = dst.ny, fnx = dst.nx;
        const int nrx = dst.n_rim_x, nry = dst.n_rim_y;
        if (nrx > 0) {
            const size_t nw = static_cast<size_t>(nz) * fny * nrx;
            dst.west.resize(nw);
            dst.east.resize(nw);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < fny; ++j) {
                    const size_t base = (static_cast<size_t>(k) * fny + j) * nrx;
                    for (int r = 0; r < nrx; ++r) {
                        dst.west[base + r] = eval_fn(k, j, r);
                        dst.east[base + r] = eval_fn(k, j, fnx - nrx + r);
                    }
                }
            }
        }
        if (nry > 0) {
            const size_t ns = static_cast<size_t>(nz) * nry * fnx;
            dst.south.resize(ns);
            dst.north.resize(ns);
            for (int k = 0; k < nz; ++k) {
                for (int r = 0; r < nry; ++r) {
                    const size_t base = (static_cast<size_t>(k) * nry + r) * fnx;
                    for (int i = 0; i < fnx; ++i) {
                        dst.south[base + i] = eval_fn(k, r, i);
                        dst.north[base + i] = eval_fn(k, fny - nry + r, i);
                    }
                }
            }
        }
        dst.syn.resize(static_cast<size_t>(nz) * dst.ny_syn * dst.nx_syn);
        for (int k = 0; k < nz; ++k) {
            for (int js = 0; js < dst.ny_syn; ++js) {
                const int j = (dst.ny_syn > 1)
                                  ? std::min(fny - 1, ng + static_cast<int>((static_cast<int64_t>(js) * (ny - 1) + (dst.ny_syn - 1) / 2) / (dst.ny_syn - 1)))
                                  : ng;
                const size_t base = (static_cast<size_t>(k) * dst.ny_syn + js) * dst.nx_syn;
                for (int is = 0; is < dst.nx_syn; ++is) {
                    const int i = (dst.nx_syn > 1)
                                      ? std::min(fnx - 1, ng + static_cast<int>((static_cast<int64_t>(is) * (nx - 1) + (dst.nx_syn - 1) / 2) / (dst.nx_syn - 1)))
                                      : ng;
                    dst.syn[base + is] = eval_fn(k, j, i);
                }
            }
        }
    };

    fill_slab(u_geom_, out.u, [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng, i - ng - 1, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(u0) + static_cast<Real>(u1));
    });
    fill_slab(v_geom_, out.v, [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng - 1, i - ng, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(v0) + static_cast<Real>(v1));
    });
    fill_slab(scalar_geom_, out.thp, [&](int k, int j, int i) -> Real {
        if (is_compact_ && th_is_pert_) {
            return static_cast<Real>(cth.sample(k, j - ng, i - ng));
        }
        float th = is_compact_ ? cth.sample(k, j - ng, i - ng) : sth[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(th) - h_thb(k, j, i);
    });
    fill_slab(scalar_geom_, out.pip, [&](int k, int j, int i) -> Real {
        if (!has_pi) return Real(0.0);
        float p = is_compact_ ? cpi.sample(k, j - ng, i - ng) : spi[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(p);
    });
    fill_slab(scalar_geom_, out.qv, [&](int k, int j, int i) -> Real {
        float q = is_compact_ ? cqv.sample(k, j - ng, i - ng) : sqv[idx3(k, j - ng, i - ng)];
        return std::max(Real(0.0), static_cast<Real>(q));
    });

    out.ok = true;
    return true;
#else
    (void)tidx; (void)h_thb; (void)out;
    return false;
#endif
}

void LBCStreamer::upload_payload_to_slot_(const HostSlicePayload& p, int slot) {
    auto upload_slab = [](const HostCompactSlab& src, CompactLBCField& dst) {
        if (src.n_rim_x > 0) {
            auto hw = Kokkos::create_mirror_view(dst.west);
            auto he = Kokkos::create_mirror_view(dst.east);
            std::memcpy(hw.data(), src.west.data(), src.west.size() * sizeof(Real));
            std::memcpy(he.data(), src.east.data(), src.east.size() * sizeof(Real));
            Kokkos::deep_copy(dst.west, hw);
            Kokkos::deep_copy(dst.east, he);
        }
        if (src.n_rim_y > 0) {
            auto hs = Kokkos::create_mirror_view(dst.south);
            auto hn = Kokkos::create_mirror_view(dst.north);
            std::memcpy(hs.data(), src.south.data(), src.south.size() * sizeof(Real));
            std::memcpy(hn.data(), src.north.data(), src.north.size() * sizeof(Real));
            Kokkos::deep_copy(dst.south, hs);
            Kokkos::deep_copy(dst.north, hn);
        }
        auto hsyn = Kokkos::create_mirror_view(dst.syn);
        std::memcpy(hsyn.data(), src.syn.data(), src.syn.size() * sizeof(Real));
        Kokkos::deep_copy(dst.syn, hsyn);
    };
    upload_slab(p.u, u_buf_[slot]);
    upload_slab(p.v, v_buf_[slot]);
    upload_slab(p.thp, thp_buf_[slot]);
    upload_slab(p.pip, pip_buf_[slot]);
    upload_slab(p.qv, qv_buf_[slot]);
    cached_idx_[slot] = p.tidx;
}

void LBCStreamer::start_prefetch_(int tidx, const ReferenceState::HostRefView& h_thb) {
    if (tidx < 0 || tidx >= static_cast<int>(times_s_.size())) return;
    if (tidx == cached_idx_[0] || tidx == cached_idx_[1] || tidx == prefetch_tidx_) return;
    cancel_prefetch_();
    prefetch_tidx_ = tidx;
    prefetch_thread_ = std::thread([this, tidx, h_thb]() {
        load_slice_to_host_(tidx, h_thb, prefetch_payload_);
    });
}

bool LBCStreamer::read_time_slice(int tidx, int slot, const ReferenceState& ref) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (cached_idx_[slot] == tidx) return true;
    if (prefetch_tidx_ == tidx) {
        if (prefetch_thread_.joinable()) prefetch_thread_.join();
        prefetch_tidx_ = -1;
        if (prefetch_payload_.ok && prefetch_payload_.tidx == tidx) {
            upload_payload_to_slot_(prefetch_payload_, slot);
            prefetch_payload_ = HostSlicePayload{};
            return true;
        }
        prefetch_payload_ = HostSlicePayload{};
    } else if (prefetch_tidx_ != -1) {
        // Cache miss / time jump: join and discard stale in-flight prefetch before synchronous read
        cancel_prefetch_();
    }
    HostSlicePayload payload;
    if (!load_slice_to_host_(tidx, ref.host_theta_bar(), payload)) return false;
    upload_payload_to_slot_(payload, slot);
    return true;
#else
    (void)tidx; (void)slot; (void)ref;
    return false;
#endif
}

bool LBCStreamer::update(double sim_time_s, const ReferenceState& ref, State& state) {
    if (!is_open()) return false;
    if (!has_z0_eff_) {
        auto h_lm   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
        auto h_z0   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.z0_land);
        auto h_snow = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.snow_swe);
        const int nyt = cfg_.ny_tot();
        const int nxt = cfg_.nx_tot();
        h_z0_eff_ = HostView2D<Real>("lbc.z0_eff", nyt, nxt);
        for (int j = 0; j < nyt; ++j) {
            for (int i = 0; i < nxt; ++i) {
                double z0_eff = 0.0005;
                if (h_lm(j, i) > Real(0.5)) {
                    double z0_base = std::max(5.0e-4, static_cast<double>(h_z0(j, i)));
                    double f_sn = std::min(1.0, static_cast<double>(h_snow(0, j, i)) / 25.0);
                    double z0_sn = std::max(0.005, 0.55 * z0_base);
                    z0_eff = (1.0 - f_sn) * z0_base + f_sn * z0_sn;
                }
                h_z0_eff_(j, i) = static_cast<Real>(z0_eff);
            }
        }
        has_z0_eff_ = true;
    }
    const int nt = static_cast<int>(times_s_.size());
    int i0 = 0, i1 = 0;
    double alpha = 0.0;

    if (sim_time_s <= times_s_.front() || nt == 1) {
        i0 = i1 = 0;
        alpha = 0.0;
    } else if (sim_time_s >= times_s_.back()) {
        i0 = i1 = nt - 1;
        alpha = 0.0;
    } else {
        auto it = std::upper_bound(times_s_.begin(), times_s_.end(), sim_time_s);
        i1 = static_cast<int>(it - times_s_.begin());
        i0 = std::max(0, i1 - 1);
        double denom = std::max(1.0e-6, times_s_[i1] - times_s_[i0]);
        alpha = std::max(0.0, std::min(1.0, (sim_time_s - times_s_[i0]) / denom));
    }

    // O(1) device-handle swap when advancing past an LBC boundary (avoids re-reading i0 = old i1!)
    if (i0 != cached_idx_[0] && i0 == cached_idx_[1]) {
        std::swap(cached_idx_[0], cached_idx_[1]);
        std::swap(u_buf_[0], u_buf_[1]);
        std::swap(v_buf_[0], v_buf_[1]);
        std::swap(thp_buf_[0], thp_buf_[1]);
        std::swap(pip_buf_[0], pip_buf_[1]);
        std::swap(qv_buf_[0], qv_buf_[1]);
    } else if (i1 != i0 && i1 != cached_idx_[1] && i1 == cached_idx_[0]) {
        std::swap(cached_idx_[0], cached_idx_[1]);
        std::swap(u_buf_[0], u_buf_[1]);
        std::swap(v_buf_[0], v_buf_[1]);
        std::swap(thp_buf_[0], thp_buf_[1]);
        std::swap(pip_buf_[0], pip_buf_[1]);
        std::swap(qv_buf_[0], qv_buf_[1]);
    }

    if (!read_time_slice(i0, 0, ref)) return false;
    if (!read_time_slice(i1, 1, ref)) return false;

    // Asynchronously prefetch the next future slice (i1 + 1) off the main thread
    if (i1 + 1 < nt) {
        start_prefetch_(i1 + 1, ref.host_theta_bar());
    }

    const Real a1 = static_cast<Real>(alpha);
    const Real a0 = Real(1.0) - a1;

    state.lbc.u_tgt.linear_combine("lbc.u", u_buf_[0], u_buf_[1], a0, a1);
    state.lbc.v_tgt.linear_combine("lbc.v", v_buf_[0], v_buf_[1], a0, a1);
    state.lbc.w_tgt.set_constant(Real(0.0));
    state.lbc.theta_p_tgt.linear_combine("lbc.thp", thp_buf_[0], thp_buf_[1], a0, a1);
    state.lbc.pi_p_tgt.linear_combine("lbc.pip", pip_buf_[0], pip_buf_[1], a0, a1);
    state.lbc.qv_tgt.linear_combine("lbc.qv", qv_buf_[0], qv_buf_[1], a0, a1);

    state.lbc.active = true;
    return true;
}


}  // namespace echo::io
