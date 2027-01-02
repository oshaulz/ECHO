#include "io/real_case_io.hpp"
#include "io/real_case_io_internal.hpp"
#include "dynamics/boundary.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/surface/surface_column.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <vector>

namespace echo::io {

namespace detail {

// Process-wide mutex serializing all NetCDF-C / HDF5 calls (libhdf5 is typically built
// without --enable-threadsafe) while letting ForecastWriter overlap disk I/O with GPU steps.
std::recursive_mutex& netcdf_io_mutex() {
    static std::recursive_mutex mtx;
    return mtx;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool parse_obs_type(const std::string& tok, int& out_type) {
    std::string t = lower_copy(trim_copy(tok));
    if (t == "t2m" || t == "0")      { out_type = static_cast<int>(da::ObsType::T2m); return true; }
    if (t == "q2m" || t == "1")      { out_type = static_cast<int>(da::ObsType::Q2m); return true; }
    if (t == "u10m" || t == "2")     { out_type = static_cast<int>(da::ObsType::U10m); return true; }
    if (t == "v10m" || t == "3")     { out_type = static_cast<int>(da::ObsType::V10m); return true; }
    if (t == "theta3d" || t == "4")  { out_type = static_cast<int>(da::ObsType::Theta3D); return true; }
    if (t == "qv3d" || t == "5")     { out_type = static_cast<int>(da::ObsType::Qv3D); return true; }
    if (t == "u3d" || t == "6")      { out_type = static_cast<int>(da::ObsType::U3D); return true; }
    if (t == "v3d" || t == "7")      { out_type = static_cast<int>(da::ObsType::V3D); return true; }
    if (t == "radardbz" || t == "dbz" || t == "8") { out_type = static_cast<int>(da::ObsType::RadarDBZ); return true; }
    if (t == "w3d" || t == "9")      { out_type = static_cast<int>(da::ObsType::W3D); return true; }
    if (t == "t3d" || t == "temp3d" || t == "10") { out_type = static_cast<int>(da::ObsType::T3D); return true; }
    if (t == "psfc" || t == "p_sfc" || t == "ps" || t == "11") { out_type = static_cast<int>(da::ObsType::Psfc); return true; }
    if (t == "radaru3d" || t == "12") { out_type = static_cast<int>(da::ObsType::RadarU3D); return true; }
    if (t == "radarv3d" || t == "13") { out_type = static_cast<int>(da::ObsType::RadarV3D); return true; }
    if (t == "ceil" || t == "14")     { out_type = static_cast<int>(da::ObsType::Ceil); return true; }
    if (t == "clrsky" || t == "15")   { out_type = static_cast<int>(da::ObsType::ClrSky); return true; }
    if (t == "ipw" || t == "gps_ipw" || t == "gps-ipw" || t == "pwat" || t == "pw" || t == "16") {
        out_type = static_cast<int>(da::ObsType::IPW); return true;
    }
    if (t == "abi_wv62" || t == "wv62" || t == "abi8" || t == "17") {
        out_type = static_cast<int>(da::ObsType::ABI_WV62); return true;
    }
    if (t == "abi_wv69" || t == "wv69" || t == "abi9" || t == "18") {
        out_type = static_cast<int>(da::ObsType::ABI_WV69); return true;
    }
    if (t == "abi_wv73" || t == "wv73" || t == "abi10" || t == "19") {
        out_type = static_cast<int>(da::ObsType::ABI_WV73); return true;
    }
    if (t == "abi_ir103" || t == "ir103" || t == "abi13" || t == "20") {
        out_type = static_cast<int>(da::ObsType::ABI_IR103); return true;
    }
    if (t == "gpsro" || t == "gps_ro" || t == "gps-ro" || t == "ro" || t == "21") {
        out_type = static_cast<int>(da::ObsType::GPSRO); return true;
    }
    if (t == "mw_tb" || t == "mwtb" || t == "mw" || t == "atms" || t == "gmi" || t == "mhs" || t == "22") {
        out_type = static_cast<int>(da::ObsType::MW_TB); return true;
    }
    return false;
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)

bool get_att_double_opt(int ncid, const char* name, double& val) {
    double tmp = 0.0;
    if (nc_get_att_double(ncid, NC_GLOBAL, name, &tmp) == NC_NOERR) {
        val = tmp;
        return true;
    }
    return false;
}

bool get_att_string_opt(int ncid, const char* name, std::string& val) {
    size_t len = 0;
    if (nc_inq_attlen(ncid, NC_GLOBAL, name, &len) != NC_NOERR || len == 0) return false;
    std::string buf(len, '\0');
    if (nc_get_att_text(ncid, NC_GLOBAL, name, buf.data()) == NC_NOERR) {
        while (!buf.empty() && buf.back() == '\0') buf.pop_back();
        val = buf;
        return true;
    }
    return false;
}

bool read_var_float_opt(int ncid, const char* name, std::vector<float>& out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    size_t total = 1;
    for (int d = 0; d < ndims; ++d) {
        size_t len = 0;
        if (nc_inq_dimlen(ncid, dimids[d], &len) != NC_NOERR) return false;
        total *= len;
    }
    out.resize(total);
    return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
}

// Read the last time slice if 4D (time, z, y, x), or full 3D (z, y, x)
bool read_var_3d_or_4d_last(int ncid, const char* name, std::vector<float>& out,
                            int& nz_out, int& ny_out, int& nx_out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    if (ndims != 3 && ndims != 4) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    std::vector<size_t> dims(ndims);
    for (int d = 0; d < ndims; ++d) {
        if (nc_inq_dimlen(ncid, dimids[d], &dims[d]) != NC_NOERR) return false;
        if (dims[d] == 0) return false;
    }
    if (ndims == 3) {
        nz_out = static_cast<int>(dims[0]);
        ny_out = static_cast<int>(dims[1]);
        nx_out = static_cast<int>(dims[2]);
        out.resize(dims[0] * dims[1] * dims[2]);
        return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
    } else {
        nz_out = static_cast<int>(dims[1]);
        ny_out = static_cast<int>(dims[2]);
        nx_out = static_cast<int>(dims[3]);
        size_t start[4] = {dims[0] - 1, 0, 0, 0};
        size_t count[4] = {1, dims[1], dims[2], dims[3]};
        out.resize(dims[1] * dims[2] * dims[3]);
        return (nc_get_vara_float(ncid, varid, start, count, out.data()) == NC_NOERR);
    }
}

// Read the last time slice if 3D (time, y, x), or full 2D (y, x)
bool read_var_2d_or_3d_last(int ncid, const char* name, std::vector<float>& out,
                            int& ny_out, int& nx_out) {
    int varid = -1;
    if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
    int ndims = 0;
    if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR) return false;
    if (ndims != 2 && ndims != 3) return false;
    std::vector<int> dimids(ndims);
    if (nc_inq_vardimid(ncid, varid, dimids.data()) != NC_NOERR) return false;
    std::vector<size_t> dims(ndims);
    for (int d = 0; d < ndims; ++d) {
        if (nc_inq_dimlen(ncid, dimids[d], &dims[d]) != NC_NOERR) return false;
        if (dims[d] == 0) return false;
    }
    if (ndims == 2) {
        ny_out = static_cast<int>(dims[0]);
        nx_out = static_cast<int>(dims[1]);
        out.resize(dims[0] * dims[1]);
        return (nc_get_var_float(ncid, varid, out.data()) == NC_NOERR);
    } else {
        ny_out = static_cast<int>(dims[1]);
        nx_out = static_cast<int>(dims[2]);
        size_t start[3] = {dims[0] - 1, 0, 0};
        size_t count[3] = {1, dims[1], dims[2]};
        out.resize(dims[1] * dims[2]);
        return (nc_get_vara_float(ncid, varid, start, count, out.data()) == NC_NOERR);
    }
}

bool is_valid_radar_val(float v) {
    return std::isfinite(v) && v > -9000.0f && v < 9000.0f;
}

bool is_valid_wind_val(float v) {
    return std::isfinite(v) && v > -900.0f && v < 900.0f;
}

bool is_valid_meters_val(float v) {
    return std::isfinite(v) && v >= 0.0f && v < 30000.0f;
}

// Exact inverse-bilinear horizontal quad mapping from a 1D/2D radar (lat, lon) grid
// onto ECHO interior scalar cells (x_s, y_s) in ECHO's LCC projection.


void build_radar_horiz_map(const Grid& grid,
                           int ny_r, int nx_r,
                           const std::vector<float>& lat_vec,
                           const std::vector<float>& lon_vec,
                           std::vector<RadarHorizCellMap>& out_map) {
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    out_map.assign(static_cast<size_t>(ny) * static_cast<size_t>(nx), RadarHorizCellMap{});
    if (ny_r < 2 || nx_r < 2 || ny <= 0 || nx <= 0) return;

    const bool is_1d = (lat_vec.size() == static_cast<size_t>(ny_r) &&
                        lon_vec.size() == static_cast<size_t>(nx_r));
    const bool is_2d = (lat_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r) &&
                        lon_vec.size() == static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r));
    if (!is_1d && !is_2d) return;

    // Project all radar nodes into ECHO LCC (x, y) meters
    const size_t n2r = static_cast<size_t>(ny_r) * static_cast<size_t>(nx_r);
    std::vector<double> rx(n2r, 0.0), ry(n2r, 0.0);
    std::vector<uint8_t> rok(n2r, 0);
    for (int jr = 0; jr < ny_r; ++jr) {
        for (int ir = 0; ir < nx_r; ++ir) {
            const size_t rid = static_cast<size_t>(jr) * nx_r + ir;
            const double la = is_2d ? static_cast<double>(lat_vec[rid]) : static_cast<double>(lat_vec[jr]);
            const double lo = is_2d ? static_cast<double>(lon_vec[rid]) : static_cast<double>(lon_vec[ir]);
            if (!std::isfinite(la) || !std::isfinite(lo) || la < -89.9 || la > 89.9) continue;
            double x_m = 0.0, y_m = 0.0;
            grid.proj.latlon_to_xy(la, lo, x_m, y_m);
            if (std::isfinite(x_m) && std::isfinite(y_m)) {
                rx[rid] = x_m;
                ry[rid] = y_m;
                rok[rid] = 1;
            }
        }
    }

    // ECHO interior scalar coordinates (strictly ascending; handles both uniform & C^2 stretched grids)
    auto h_xs = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.x_s);
    auto h_ys = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.y_s);
    std::vector<double> xs_int(nx), ys_int(ny);
    for (int ei = 0; ei < nx; ++ei) xs_int[ei] = static_cast<double>(h_xs(ei + ng));
    for (int ej = 0; ej < ny; ++ej) ys_int[ej] = static_cast<double>(h_ys(ej + ng));

    // Exact quad-by-quad inverse bilinear solve via 2x2 Newton-Raphson
    for (int jr = 0; jr < ny_r - 1; ++jr) {
        for (int ir = 0; ir < nx_r - 1; ++ir) {
            const size_t id00 = static_cast<size_t>(jr) * nx_r + ir;
            const size_t id10 = id00 + 1;
            const size_t id01 = id00 + static_cast<size_t>(nx_r);
            const size_t id11 = id01 + 1;
            if (!rok[id00] || !rok[id10] || !rok[id01] || !rok[id11]) continue;

            const double x00 = rx[id00], y00 = ry[id00];
            const double x10 = rx[id10], y10 = ry[id10];
            const double x01 = rx[id01], y01 = ry[id01];
            const double x11 = rx[id11], y11 = ry[id11];

            const double xmin = std::min({x00, x10, x01, x11}) - 1.0;
            const double xmax = std::max({x00, x10, x01, x11}) + 1.0;
            const double ymin = std::min({y00, y10, y01, y11}) - 1.0;
            const double ymax = std::max({y00, y10, y01, y11}) + 1.0;
            if (xmax < xs_int.front() || xmin > xs_int.back() ||
                ymax < ys_int.front() || ymin > ys_int.back()) {
                continue;
            }

            const double diag = std::hypot(x11 - x00, y11 - y00);
            if (diag < 1.0e-3) continue;
            const double tol_m = std::max(1.0, 0.01 * diag);

            const int ei_lo = static_cast<int>(std::lower_bound(xs_int.begin(), xs_int.end(), xmin) - xs_int.begin());
            const int ei_hi = static_cast<int>(std::upper_bound(xs_int.begin(), xs_int.end(), xmax) - xs_int.begin());
            const int ej_lo = static_cast<int>(std::lower_bound(ys_int.begin(), ys_int.end(), ymin) - ys_int.begin());
            const int ej_hi = static_cast<int>(std::upper_bound(ys_int.begin(), ys_int.end(), ymax) - ys_int.begin());

            for (int ej = ej_lo; ej < ej_hi; ++ej) {
                const double ye = ys_int[ej];
                for (int ei = ei_lo; ei < ei_hi; ++ei) {
                    const double xe = xs_int[ei];
                    double s = 0.5, t = 0.5;
                    bool ok_nr = true;
                    for (int it = 0; it < 6; ++it) {
                        const double om_s = 1.0 - s;
                        const double om_t = 1.0 - t;
                        const double fx = om_s * om_t * x00 + s * om_t * x10 + om_s * t * x01 + s * t * x11 - xe;
                        const double fy = om_s * om_t * y00 + s * om_t * y10 + om_s * t * y01 + s * t * y11 - ye;
                        if (std::abs(fx) + std::abs(fy) < 1.0e-6) break;
                        const double dfx_ds = om_t * (x10 - x00) + t * (x11 - x01);
                        const double dfy_ds = om_t * (y10 - y00) + t * (y11 - y01);
                        const double dfx_dt = om_s * (x01 - x00) + s * (x11 - x10);
                        const double dfy_dt = om_s * (y01 - y00) + s * (y11 - y10);
                        const double det = dfx_ds * dfy_dt - dfx_dt * dfy_ds;
                        if (std::abs(det) < 1.0e-12) { ok_nr = false; break; }
                        const double ds = (fx * dfy_dt - fy * dfx_dt) / det;
                        const double dt = (dfx_ds * fy - dfy_ds * fx) / det;
                        s -= ds;
                        t -= dt;
                        if (std::abs(ds) + std::abs(dt) < 1.0e-9) break;
                    }
                    if (!ok_nr || !std::isfinite(s) || !std::isfinite(t)) continue;
                    if (s < -1.0e-4 || s > 1.0 + 1.0e-4 || t < -1.0e-4 || t > 1.0 + 1.0e-4) continue;

                    const double sc = std::max(0.0, std::min(1.0, s));
                    const double tc = std::max(0.0, std::min(1.0, t));
                    const double px = (1.0 - sc) * (1.0 - tc) * x00 + sc * (1.0 - tc) * x10 +
                                      (1.0 - sc) * tc * x01 + sc * tc * x11;
                    const double py = (1.0 - sc) * (1.0 - tc) * y00 + sc * (1.0 - tc) * y10 +
                                      (1.0 - sc) * tc * y01 + sc * tc * y11;
                    const double err = std::hypot(px - xe, py - ye);
                    if (err > tol_m) continue;

                    const size_t cid = static_cast<size_t>(ej) * nx + ei;
                    if (!out_map[cid].valid || err < out_map[cid].err_m) {
                        out_map[cid] = RadarHorizCellMap{jr, ir, sc, tc, err, true};
                    }
                }
            }
        }
    }
}

// Compute smooth cosine edge taper in [0, 1] for a 2D (ny, nx) support mask:
//   sup == 0 -> exact 0.0
//   sup > 0 within radius R of any sup == 0 interior cell -> 0.5*(1 - cos(pi*(d - 0.5)/(R + 0.5)))
//   sup > 0 strictly deeper than R cells from any sup == 0 -> 1.0
void compute_support_edge_taper_2d(const uint8_t* sup_2d, int ny, int nx, int radius,
                                   double* taper_out) {
    const int R = std::max(0, radius);
    const int R2 = R * R;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const size_t id = static_cast<size_t>(j) * nx + i;
            if (sup_2d[id] == 0) {
                taper_out[id] = 0.0;
                continue;
            }
            if (R <= 0) {
                taper_out[id] = 1.0;
                continue;
            }
            int min_d2 = R2 + 1;
            const int j0 = std::max(0, j - R);
            const int j1 = std::min(ny - 1, j + R);
            const int i0 = std::max(0, i - R);
            const int i1 = std::min(nx - 1, i + R);
            for (int jj = j0; jj <= j1; ++jj) {
                const int dj = jj - j;
                const int dj2 = dj * dj;
                if (dj2 >= min_d2) continue;
                const size_t row = static_cast<size_t>(jj) * nx;
                for (int ii = i0; ii <= i1; ++ii) {
                    if (sup_2d[row + ii] == 0) {
                        const int di = ii - i;
                        const int d2 = dj2 + di * di;
                        if (d2 < min_d2) min_d2 = d2;
                    }
                }
            }
            if (min_d2 > R2) {
                taper_out[id] = 1.0;
            } else {
                const double d = std::sqrt(static_cast<double>(min_d2));
                const double s = std::max(0.0, std::min(1.0, (d - 0.5) / (static_cast<double>(R) + 0.5)));
                taper_out[id] = 0.5 * (1.0 - std::cos(phys::pi_num * s));
            }
        }
    }
}

void put_text_att(int ncid, int varid, const char* name, const std::string& val) {
    nc_put_att_text(ncid, varid, name, val.size(), val.c_str());
}

// Fill padded 2D host view from interior (ny, nx) array with clamped edge halos
void copy_2d_with_halos(const std::vector<float>& src, int ny, int nx, int ng,
                        HostView2D<Real>& dst) {
    const int ny_tot = ny + 2 * ng;
    const int nx_tot = nx + 2 * ng;
    for (int j = 0; j < ny_tot; ++j) {
        int sj = std::max(0, std::min(ny - 1, j - ng));
        for (int i = 0; i < nx_tot; ++i) {
            int si = std::max(0, std::min(nx - 1, i - ng));
            dst(j, i) = static_cast<Real>(src[static_cast<size_t>(sj) * nx + si]);
        }
    }
}

#endif  // ECHO_HAS_NETCDF


}  // namespace detail

using namespace detail;

bool load_init_netcdf(const std::string& path,
                      int n_ens_override,
                      CaseMetadata& meta_out,
                      std::unique_ptr<Grid>& grid_out,
                      std::unique_ptr<ReferenceState>& ref_out,
                      std::unique_ptr<State>& state_out) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    CaseMetadata meta;
    std::vector<float> v_htopo, v_land, v_sst, v_ice, v_psfc;
    std::vector<float> v_z0, v_alb, v_emiss, v_beta, v_snow;
    std::vector<float> v_slx, v_sly, v_svf;
    std::vector<float> v_u, v_v, v_w, v_th, v_qv, v_pi, v_qc, v_qr, v_qi;
    std::vector<float> v_tsoil, v_qsoil, v_tskin, v_t2m, v_q2m, v_u10m, v_v10m;
    std::vector<float> v_th_ref, v_qv_ref;
    bool has_htopo = false, has_land = false, has_sst = false, has_ice = false;
    bool has_z0 = false, has_alb = false, has_emiss = false, has_beta = false, has_snow = false;
    bool has_slx = false, has_sly = false, has_svf = false;
    bool has_w = false, has_pi = false, has_psfc = false, has_qc = false, has_qr = false, has_qi = false;
    std::vector<float> v_gvf, v_soiltype, v_forest, v_urban, v_lakedep;
    std::vector<float> v_snow_depth, v_snow_cover, v_tsnow0, v_tsnow1, v_tlakeml, v_hice;
    bool has_tsoil = false, has_qsoil = false, has_tskin = false, has_t2m = false, has_q2m = false;
    bool has_u10m = false, has_v10m = false, has_thref = false, has_qvref = false;
    bool has_gvf = false, has_soiltype = false, has_forest = false, has_urban = false, has_lakedep = false;
    bool has_snow_depth = false, has_snow_cover = false, has_tsnow0 = false, has_tsnow1 = false;
    bool has_tlakeml = false, has_hice = false;
    std::vector<float> v_qsmoke;
    bool has_qsmoke = false;

    int nz = 0, ny = 0, nx = 0, ng = 0, ne = 1;
    size_t n2 = 0, n3 = 0, nsoil2 = 0;

    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) {
            std::cerr << "[ECHO IO] Failed to open init file: " << path << "\n";
            return false;
        }

        int d_z = -1, d_y = -1, d_x = -1;
        size_t nz_s = 0, ny_s = 0, nx_s = 0;
        if (nc_inq_dimid(ncid, "z", &d_z) != NC_NOERR ||
            nc_inq_dimid(ncid, "y", &d_y) != NC_NOERR ||
            nc_inq_dimid(ncid, "x", &d_x) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_z, &nz_s) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_y, &ny_s) != NC_NOERR ||
            nc_inq_dimlen(ncid, d_x, &nx_s) != NC_NOERR) {
            std::cerr << "[ECHO IO] Missing (z, y, x) dimensions in " << path << "\n";
            nc_close(ncid);
            return false;
        }
        if (nz_s == 0 || nz_s > 128 || ny_s == 0 || nx_s == 0) {
            std::cerr << "[ECHO IO] Invalid (z=" << nz_s << ", y=" << ny_s << ", x=" << nx_s
                      << ") dimensions in " << path << " (require 1 <= z <= 128, y >= 1, x >= 1)\n";
            nc_close(ncid);
            return false;
        }

        meta.grid_cfg = GridConfig::great_lakes_2km(n_ens_override > 0 ? n_ens_override : 1);
        meta.grid_cfg.nz = static_cast<int>(nz_s);
        meta.grid_cfg.ny = static_cast<int>(ny_s);
        meta.grid_cfg.nx = static_cast<int>(nx_s);
        meta.grid_cfg.n_ens = (n_ens_override > 0) ? n_ens_override : 1;
        meta.grid_cfg.bc_x = BoundaryType::Davies;
        meta.grid_cfg.bc_y = (meta.grid_cfg.ny > 1) ? BoundaryType::Davies : BoundaryType::Periodic;
        meta.grid_cfg.enable_coriolis = true;
        meta.grid_cfg.enable_map_factors = true;

        get_att_double_opt(ncid, "dx", meta.grid_cfg.dx);
        get_att_double_opt(ncid, "dy", meta.grid_cfg.dy);
        get_att_double_opt(ncid, "z_top", meta.grid_cfg.z_top);
        get_att_double_opt(ncid, "dz_stretch", meta.grid_cfg.dz_stretch);
        get_att_double_opt(ncid, "z_stretch", meta.grid_cfg.dz_stretch);
        get_att_double_opt(ncid, "ref_lat", meta.grid_cfg.ref_lat);
        get_att_double_opt(ncid, "ref_lon", meta.grid_cfg.ref_lon);
        get_att_double_opt(ncid, "truelat1", meta.grid_cfg.truelat1);
        get_att_double_opt(ncid, "truelat2", meta.grid_cfg.truelat2);
        get_att_double_opt(ncid, "day_of_year", meta.day_of_year);
        get_att_double_opt(ncid, "utc_hour", meta.utc_hour);
        get_att_double_opt(ncid, "p_sfc_ref", meta.p_sfc_ref);
        get_att_string_opt(ncid, "valid_time_utc", meta.valid_time_utc);
        get_att_string_opt(ncid, "source_model", meta.source_model);

        nz = meta.grid_cfg.nz;
        ny = meta.grid_cfg.ny;
        nx = meta.grid_cfg.nx;
        ng = meta.grid_cfg.ng;
        ne = meta.grid_cfg.n_ens;
        n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
        n3 = static_cast<size_t>(nz) * n2;
        nsoil2 = static_cast<size_t>(SurfaceState::N_SOIL) * n2;

        bool has_u  = read_var_float_opt(ncid, "u", v_u);
        bool has_v  = read_var_float_opt(ncid, "v", v_v);
        bool has_th = read_var_float_opt(ncid, "theta", v_th);
        bool has_qv = read_var_float_opt(ncid, "qv", v_qv);
        if (!has_u || !has_v || !has_th || !has_qv) {
            std::cerr << "[ECHO IO] Required 3D variables (u, v, theta, qv) missing in " << path << "\n";
            nc_close(ncid);
            return false;
        }
        if (v_u.size() != n3 || v_v.size() != n3 || v_th.size() != n3 || v_qv.size() != n3) {
            std::cerr << "[ECHO IO] Required 3D variable size mismatch in " << path
                      << " (expected " << n3 << ")\n";
            nc_close(ncid);
            return false;
        }

        has_htopo = read_var_float_opt(ncid, "h_topo", v_htopo);
        has_land  = read_var_float_opt(ncid, "land_mask", v_land);
        has_sst   = read_var_float_opt(ncid, "sst", v_sst);
        has_ice   = read_var_float_opt(ncid, "ice_frac", v_ice);
        has_z0    = read_var_float_opt(ncid, "z0_land", v_z0);
        has_alb   = read_var_float_opt(ncid, "albedo_land", v_alb);
        has_emiss = read_var_float_opt(ncid, "emiss_land", v_emiss);
        has_beta  = read_var_float_opt(ncid, "soil_avail", v_beta);
        has_slx   = read_var_float_opt(ncid, "slope_x", v_slx);
        has_sly   = read_var_float_opt(ncid, "slope_y", v_sly);
        has_svf   = read_var_float_opt(ncid, "sky_view", v_svf);
        has_gvf      = read_var_float_opt(ncid, "gvf", v_gvf);
        has_soiltype = read_var_float_opt(ncid, "soil_type", v_soiltype);
        has_forest   = read_var_float_opt(ncid, "forest_frac", v_forest);
        has_urban    = read_var_float_opt(ncid, "urban_frac", v_urban);
        has_lakedep  = read_var_float_opt(ncid, "lake_depth", v_lakedep);
        has_snow       = read_var_float_opt(ncid, "snow_swe", v_snow);
        has_snow_depth = read_var_float_opt(ncid, "snow_depth", v_snow_depth);
        has_snow_cover = read_var_float_opt(ncid, "snow_cover", v_snow_cover);
        has_tsnow0     = read_var_float_opt(ncid, "t_snow0", v_tsnow0);
        has_tsnow1     = read_var_float_opt(ncid, "t_snow1", v_tsnow1);
        has_tlakeml    = read_var_float_opt(ncid, "t_lake_ml", v_tlakeml);
        has_hice       = read_var_float_opt(ncid, "h_ice", v_hice);
        has_w     = read_var_float_opt(ncid, "w", v_w);
        has_pi    = read_var_float_opt(ncid, "pi_p", v_pi);
        has_psfc  = read_var_float_opt(ncid, "p_sfc", v_psfc);
        has_qc    = read_var_float_opt(ncid, "qc", v_qc);
        has_qr    = read_var_float_opt(ncid, "qr", v_qr);
        has_qi    = read_var_float_opt(ncid, "qi", v_qi);
        has_qsmoke = read_var_float_opt(ncid, "q_smoke", v_qsmoke);
        has_tsoil = read_var_float_opt(ncid, "t_soil", v_tsoil);
        has_qsoil = read_var_float_opt(ncid, "q_soil", v_qsoil);
        has_tskin = read_var_float_opt(ncid, "t_skin", v_tskin);
        has_t2m   = read_var_float_opt(ncid, "t2m", v_t2m);
        has_q2m   = read_var_float_opt(ncid, "q2m", v_q2m);
        has_u10m  = read_var_float_opt(ncid, "u10m", v_u10m);
        has_v10m  = read_var_float_opt(ncid, "v10m", v_v10m);
        has_thref = read_var_float_opt(ncid, "theta_ref", v_th_ref);
        has_qvref = read_var_float_opt(ncid, "qv_ref", v_qv_ref);
        nc_close(ncid);
    }

    // 1. Build Grid & SLEVE terrain metrics
    auto grid = std::make_unique<Grid>(meta.grid_cfg);
    if (has_htopo && v_htopo.size() == n2) {
        auto h_topo = Kokkos::create_mirror_view(grid->h_topo);
        copy_2d_with_halos(v_htopo, ny, nx, ng, h_topo);
        grid->set_terrain(h_topo);
    }

    // 2. Build 1D ReferenceState from theta_ref/qv_ref or horizontal domain mean of (theta, qv)
    auto h_zetas = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->zeta_s);
    std::vector<double> z_prof(nz), th_prof(nz), qv_prof(nz);
    for (int k = 0; k < nz; ++k) {
        z_prof[k] = static_cast<double>(h_zetas(k));
        if (has_thref && v_th_ref.size() == static_cast<size_t>(nz)) {
            th_prof[k] = static_cast<double>(v_th_ref[k]);
        } else {
            double s = 0.0;
            size_t base = static_cast<size_t>(k) * n2;
            for (size_t m = 0; m < n2; ++m) s += static_cast<double>(v_th[base + m]);
            th_prof[k] = s / static_cast<double>(n2);
        }
        if (has_qvref && v_qv_ref.size() == static_cast<size_t>(nz)) {
            qv_prof[k] = std::max(0.0, static_cast<double>(v_qv_ref[k]));
        } else {
            double s = 0.0;
            size_t base = static_cast<size_t>(k) * n2;
            for (size_t m = 0; m < n2; ++m) s += std::max(0.0, static_cast<double>(v_qv[base + m]));
            qv_prof[k] = s / static_cast<double>(n2);
        }
    }
    // Enforce slight monotone stability in reference profile (for clean hydrostatic base state)
    for (int k = 1; k < nz; ++k) {
        if (th_prof[k] < th_prof[k - 1] + 0.05) th_prof[k] = th_prof[k - 1] + 0.05;
    }

    auto interp_prof = [&](const std::vector<double>& vals, double z) -> double {
        if (z <= z_prof.front()) return vals.front();
        if (z >= z_prof.back())  return vals.back();
        auto it = std::upper_bound(z_prof.begin(), z_prof.end(), z);
        int hi = static_cast<int>(it - z_prof.begin());
        int lo = std::max(0, hi - 1);
        double w = (z - z_prof[lo]) / std::max(1.0e-6, z_prof[hi] - z_prof[lo]);
        return (1.0 - w) * vals[lo] + w * vals[hi];
    };

    auto ref = std::make_unique<ReferenceState>(*grid);
    ref->init_from_profile(
        *grid,
        [&](double z) { return interp_prof(th_prof, z); },
        [&](double z) { return interp_prof(qv_prof, z); },
        meta.p_sfc_ref);

    // 3. Allocate State and populate atmospheric + surface fields across all ensemble members
    auto state = std::make_unique<State>(meta.grid_cfg);
    auto h_thbar = ref->host_theta_bar();
    auto h_pibar = ref->host_pi_bar();
    auto h_dzs   = grid->host_dz_s();
    auto h_lat   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->lat);
    auto h_lon   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->lon);
    auto h_topo_ic = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->h_topo);

    // Rotate Earth-relative (East/North) 3D driver winds onto LCC grid-relative (x/y) axes
    if (meta.grid_cfg.enable_map_factors && v_u.size() == n3 && v_v.size() == n3) {
        for (int k = 0; k < nz; ++k) {
            for (int j0 = 0; j0 < ny; ++j0) {
                for (int i0 = 0; i0 < nx; ++i0) {
                    size_t id = (static_cast<size_t>(k) * ny + j0) * nx + i0;
                    double lon_deg = static_cast<double>(h_lon(j0 + ng, i0 + ng));
                    float ug = 0.0f, vg = 0.0f;
                    grid->proj.earth_to_grid_wind(v_u[id], v_v[id], lon_deg, ug, vg);
                    v_u[id] = ug;
                    v_v[id] = vg;
                }
            }
        }
    }

    auto h_u   = Kokkos::create_mirror_view(state->u);
    auto h_v   = Kokkos::create_mirror_view(state->v);
    auto h_w   = Kokkos::create_mirror_view(state->w);
    auto h_thp = Kokkos::create_mirror_view(state->theta_p);
    auto h_pip = Kokkos::create_mirror_view(state->pi_p);
    auto h_qv  = Kokkos::create_mirror_view(state->qv);
    auto h_qc  = Kokkos::create_mirror_view(state->qc);
    auto h_qr  = Kokkos::create_mirror_view(state->qr);
    auto h_qi  = Kokkos::create_mirror_view(state->qi);

    const int ny_tot = meta.grid_cfg.ny_tot();
    const int nx_tot = meta.grid_cfg.nx_tot();

    auto idx3 = [ny, nx](int k, int j, int i) -> size_t {
        int jj = std::max(0, std::min(ny - 1, j));
        int ii = std::max(0, std::min(nx - 1, i));
        return (static_cast<size_t>(k) * ny + jj) * nx + ii;
    };

    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny_tot; ++j) {
            int j0 = j - ng;
            for (int i = 0; i < nx_tot; ++i) {
                int i0 = i - ng;
                size_t id = idx3(k, j0, i0);
                Real th_val = static_cast<Real>(v_th[id]);
                Real thp_v  = th_val - h_thbar(k, j, i);
                Real qv_v   = std::max(Real(0.0), static_cast<Real>(v_qv[id]));
                Real pi_v   = (has_pi && v_pi.size() == v_th.size()) ? static_cast<Real>(v_pi[id]) : Real(0.0);
                if (!has_pi && k == 0 && has_psfc && v_psfc.size() == n2) {
                    int jj = std::max(0, std::min(ny - 1, j0));
                    int ii = std::max(0, std::min(nx - 1, i0));
                    double ps = static_cast<double>(v_psfc[static_cast<size_t>(jj) * nx + ii]);
                    if (ps > 30000.0 && ps < 120000.0) {
                        double pi_sfc = std::pow(ps / phys::p0, phys::Rd_cp);
                        double thv0 = static_cast<double>(th_val) * (1.0 + phys::rv_rd_m1 * static_cast<double>(qv_v));
                        double pi_c0 = pi_sfc - (phys::g / (phys::cp * std::max(150.0, thv0))) *
                                                (0.5 * static_cast<double>(h_dzs(0, j, i)));
                        pi_v = static_cast<Real>(pi_c0 - static_cast<double>(h_pibar(0, j, i)));
                    }
                }
                Real qc_v   = (has_qc && v_qc.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qc[id])) : Real(0.0);
                Real qr_v   = (has_qr && v_qr.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qr[id])) : Real(0.0);
                Real qi_v   = (has_qi && v_qi.size() == v_th.size()) ? std::max(Real(0.0), static_cast<Real>(v_qi[id])) : Real(0.0);
                for (int e = 0; e < ne; ++e) {
                    h_thp(e, k, j, i) = thp_v;
                    h_pip(e, k, j, i) = pi_v;
                    h_qv(e, k, j, i)  = qv_v;
                    h_qc(e, k, j, i)  = StorageReal(qc_v);
                    h_qr(e, k, j, i)  = StorageReal(qr_v);
                    h_qi(e, k, j, i)  = StorageReal(qi_v);
                }
            }
            // Staggered u-faces (nx_tot + 1)
            for (int i = 0; i <= nx_tot; ++i) {
                int i_l = i - ng - 1;
                int i_r = i - ng;
                Real u_f = Real(0.5) * (static_cast<Real>(v_u[idx3(k, j0, i_l)]) +
                                        static_cast<Real>(v_u[idx3(k, j0, i_r)]));
                for (int e = 0; e < ne; ++e) h_u(e, k, j, i) = u_f;
            }
        }
        // Staggered v-faces (ny_tot + 1)
        for (int j = 0; j <= ny_tot; ++j) {
            int j_s = j - ng - 1;
            int j_n = j - ng;
            for (int i = 0; i < nx_tot; ++i) {
                int i0 = i - ng;
                Real v_f = Real(0.5) * (static_cast<Real>(v_v[idx3(k, j_s, i0)]) +
                                        static_cast<Real>(v_v[idx3(k, j_n, i0)]));
                for (int e = 0; e < ne; ++e) h_v(e, k, j, i) = v_f;
            }
        }
    }

    // Optional staggered w (nz + 1)
    for (int e = 0; e < ne; ++e) {
        for (int k = 0; k <= nz; ++k) {
            for (int j = 0; j < ny_tot; ++j) {
                for (int i = 0; i < nx_tot; ++i) {
                    Real w_val = Real(0.0);
                    if (has_w && k > 0 && k < nz && v_w.size() == v_th.size()) {
                        w_val = Real(0.5) * (static_cast<Real>(v_w[idx3(k - 1, j - ng, i - ng)]) +
                                             static_cast<Real>(v_w[idx3(k, j - ng, i - ng)]));
                    }
                    h_w(e, k, j, i) = w_val;
                }
            }
        }
    }

    Kokkos::deep_copy(state->u, h_u);
    Kokkos::deep_copy(state->v, h_v);
    Kokkos::deep_copy(state->w, h_w);
    Kokkos::deep_copy(state->theta_p, h_thp);
    Kokkos::deep_copy(state->pi_p, h_pip);
    Kokkos::deep_copy(state->qv, h_qv);
    Kokkos::deep_copy(state->qc, h_qc);
    Kokkos::deep_copy(state->qr, h_qr);
    Kokkos::deep_copy(state->qi, h_qi);
    // Load optional wildfire smoke tracer q_smoke from echo_init.nc without zero-wiping
    if (has_qsmoke && v_qsmoke.size() == n3) {
        state->allocate_smoke();
        auto h_qsmk = Kokkos::create_mirror_view(state->q_smoke);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_tot; ++j) {
                const int j0 = j - ng;
                for (int i = 0; i < nx_tot; ++i) {
                    const int i0 = i - ng;
                    const float sv = std::max(0.0f, v_qsmoke[idx3(k, j0, i0)]);
                    const StorageReal sr(std::isfinite(sv) ? sv : 0.0f);
                    for (int e = 0; e < ne; ++e) h_qsmk(e, k, j, i) = sr;
                }
            }
        }
        Kokkos::deep_copy(state->q_smoke, h_qsmk);
    }

    // 4. Populate SurfaceState (geography, WCPS/GLERL 1 km SST & ice, 4-layer soil, snow, 2m/10m)
    auto copy_sfc2 = [&](const std::vector<float>& src, bool present, View2D<Real>& view) {
        if (!present || src.size() != n2) return;
        auto h = Kokkos::create_mirror_view(view);
        copy_2d_with_halos(src, ny, nx, ng, h);
        Kokkos::deep_copy(view, h);
    };
    copy_sfc2(v_land,  has_land,  state->sfc.land_mask);
    copy_sfc2(v_sst,   has_sst,   state->sfc.sst);
    copy_sfc2(v_ice,   has_ice,   state->sfc.ice_frac);
    copy_sfc2(v_z0,    has_z0,    state->sfc.z0_land);
    copy_sfc2(v_alb,   has_alb,   state->sfc.albedo_land);
    copy_sfc2(v_emiss, has_emiss, state->sfc.emiss_land);
    copy_sfc2(v_beta,  has_beta,  state->sfc.soil_avail);
    copy_sfc2(v_slx,     has_slx,     state->sfc.slope_x);
    copy_sfc2(v_sly,     has_sly,     state->sfc.slope_y);
    copy_sfc2(v_svf,     has_svf,     state->sfc.sky_view);
    copy_sfc2(v_gvf,     has_gvf,     state->sfc.gvf);
    copy_sfc2(v_forest,  has_forest,  state->sfc.forest_frac);
    copy_sfc2(v_urban,   has_urban,   state->sfc.urban_frac);
    copy_sfc2(v_lakedep, has_lakedep, state->sfc.lake_depth);
    if (has_soiltype && v_soiltype.size() == n2) {
        auto h_st = Kokkos::create_mirror_view(state->sfc.soil_type);
        for (int j = 0; j < ny_tot; ++j) {
            const int jj = std::max(0, std::min(ny - 1, j - ng));
            for (int i = 0; i < nx_tot; ++i) {
                const int ii = std::max(0, std::min(nx - 1, i - ng));
                const int st = static_cast<int>(std::lround(v_soiltype[static_cast<size_t>(jj) * nx + ii]));
                h_st(j, i) = std::max(0, std::min(12, st));
            }
        }
        Kokkos::deep_copy(state->sfc.soil_type, h_st);
    }

    auto h_land  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.land_mask);
    auto h_sst   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.sst);
    auto h_stype = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.soil_type);
    auto h_beta  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.soil_avail);
    auto h_z0_i  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.z0_land);
    auto h_alb_i = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.albedo_land);
    auto h_em_i  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.emiss_land);
    bool coastal_props_patched = false;
    for (int j = 0; j < ny_tot; ++j) {
        for (int i = 0; i < nx_tot; ++i) {
            // Ensure fractional coastal cells (land_mask > 0.01) have valid
            // land-tile properties while keeping pure open-water cells (land_mask == 0.0) 0-ULP untouched.
            if (h_land(j, i) > Real(0.01)) {
                if (h_stype(j, i) == 0) { h_stype(j, i) = 4; coastal_props_patched = true; }
                if (!std::isfinite(static_cast<double>(h_z0_i(j, i))) || h_z0_i(j, i) < Real(0.005)) {
                    h_z0_i(j, i) = Real(0.05);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_alb_i(j, i))) || h_alb_i(j, i) < Real(0.05)) {
                    h_alb_i(j, i) = Real(0.18);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_em_i(j, i))) || h_em_i(j, i) < Real(0.80)) {
                    h_em_i(j, i) = Real(0.96);
                    coastal_props_patched = true;
                }
                if (!std::isfinite(static_cast<double>(h_beta(j, i))) || h_beta(j, i) <= Real(0.0)) {
                    h_beta(j, i) = Real(0.45);
                    coastal_props_patched = true;
                }
            }
        }
    }
    if (coastal_props_patched) {
        Kokkos::deep_copy(state->sfc.soil_type,   h_stype);
        Kokkos::deep_copy(state->sfc.z0_land,     h_z0_i);
        Kokkos::deep_copy(state->sfc.albedo_land, h_alb_i);
        Kokkos::deep_copy(state->sfc.emiss_land,  h_em_i);
        Kokkos::deep_copy(state->sfc.soil_avail,  h_beta);
    }
    auto h_tsoil = Kokkos::create_mirror_view(state->sfc.t_soil);
    auto h_qsoil = Kokkos::create_mirror_view(state->sfc.q_soil);
    auto h_snow   = Kokkos::create_mirror_view(state->sfc.snow_swe);
    auto h_rhosn  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.rho_snow);
    auto h_tsnow0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.t_snow0);
    auto h_tsnow1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.t_snow1);
    auto h_lktml  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.lake_t_ml);
    auto h_lkhice = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.lake_h_ice);
    auto h_tskin  = Kokkos::create_mirror_view(state->sfc.t_skin);
    auto h_tice  = Kokkos::create_mirror_view(state->sfc.t_ice);
    auto h_t2m   = Kokkos::create_mirror_view(state->sfc.t2m);
    auto h_q2m   = Kokkos::create_mirror_view(state->sfc.q2m);
    auto h_u10m  = Kokkos::create_mirror_view(state->sfc.u10m);
    auto h_v10m  = Kokkos::create_mirror_view(state->sfc.v10m);

    for (int j = 0; j < ny_tot; ++j) {
        int j0 = std::max(0, std::min(ny - 1, j - ng));
        for (int i = 0; i < nx_tot; ++i) {
            int i0 = std::max(0, std::min(nx - 1, i - ng));
            size_t id2 = static_cast<size_t>(j0) * nx + i0;
            Real th_0   = h_thbar(0, j, i) + h_thp(0, 0, j, i);
            Real pi_0   = std::max(Real(0.2), h_pibar(0, j, i) + h_pip(0, 0, j, i));
            Real z1_agl = std::max(Real(5.0), Real(0.5) * h_dzs(0, j, i));
            Real t_air0 = th_0 * pi_0;
            // Hydrostatic lapse-adjusted sensible 2m temperature from z1 (~30 m AGL) -> 2 m AGL
            Real t_air2m = t_air0 + static_cast<Real>(phys::g / phys::cp) * std::max(Real(0.0), z1_agl - Real(2.0));
            const Real f_land = std::max(Real(0.0), std::min(Real(1.0), h_land(j, i)));
            const bool is_land       = (f_land > Real(0.5));
            const bool has_land_tile = (f_land > Real(0.01));
            const bool has_water_tile = (f_land < Real(0.99));
            const bool file_has_t2m = (has_t2m && v_t2m.size() == n2);
            Real t2_val = file_has_t2m ? static_cast<Real>(v_t2m[id2]) : t_air2m;
            // Guard against legacy echo_prep.py files that stored potential temp (theta[0] - 0.5)
            // in t2m over elevated land or raw SST over water without t_skin/t_soil
            if (file_has_t2m && !has_tskin && !has_tsoil) {
                if (is_land && std::abs(static_cast<double>(t2_val) - (static_cast<double>(th_0) - 0.5)) < 0.05 &&
                    std::abs(static_cast<double>(th_0) - static_cast<double>(t_air2m)) > 0.25) {
                    t2_val = t_air2m;
                } else if (!is_land && std::abs(static_cast<double>(t2_val) - static_cast<double>(h_sst(j, i))) < 0.02 &&
                           std::abs(static_cast<double>(h_sst(j, i)) - static_cast<double>(t_air2m)) > 1.0) {
                    t2_val = Real(0.65) * t_air2m + Real(0.35) * h_sst(j, i);
                }
            }
            Real q2_val = (has_q2m && v_q2m.size() == n2) ? static_cast<Real>(v_q2m[id2]) : h_qv(0, 0, j, i);
            bool use_file_uv10 = (has_u10m && has_v10m &&
                                  v_u10m.size() == n2 &&
                                  v_v10m.size() == n2);
            Real u10_v = use_file_uv10
                             ? static_cast<Real>(v_u10m[id2])
                             : Real(0.5) * (h_u(0, 0, j, i) + h_u(0, 0, j, i + 1));
            Real v10_v = use_file_uv10
                             ? static_cast<Real>(v_v10m[id2])
                             : Real(0.5) * (h_v(0, 0, j, i) + h_v(0, 0, j + 1, i));
            if (use_file_uv10 && meta.grid_cfg.enable_map_factors) {
                Real ug10 = Real(0.0), vg10 = Real(0.0);
                grid->proj.earth_to_grid_wind(u10_v, v10_v, static_cast<double>(h_lon(j, i)), ug10, vg10);
                u10_v = ug10;
                v10_v = vg10;
            }
            Real snow_v = (has_snow && v_snow.size() == n2) ? std::max(Real(0.0), static_cast<Real>(v_snow[id2])) : Real(0.0);
            const bool use_sndep = (has_snow_depth && v_snow_depth.size() == n2);
            const bool use_sncov = (has_snow_cover && v_snow_cover.size() == n2);
            const Real sndep_v   = use_sndep ? std::max(Real(0.0), static_cast<Real>(v_snow_depth[id2])) : Real(0.0);
            const Real sncov_v   = use_sncov ? std::max(Real(0.0), std::min(Real(1.0), static_cast<Real>(v_snow_cover[id2]))) : Real(0.0);
            if (has_land_tile) {
                if (use_sndep && snow_v <= Real(0.0) && sndep_v > Real(1.0e-4)) {
                    snow_v = sndep_v * Real(240.0);
                } else if (!has_snow && !use_sndep && use_sncov && sncov_v > Real(0.5)) {
                    snow_v = Real(25.0) * sncov_v;
                }
            }
            const bool set_rhosn = (has_land_tile && use_sndep && snow_v > Real(1.0e-3) && sndep_v > Real(1.0e-4));
            const Real rhosn_v   = set_rhosn
                ? std::max(Real(80.0), std::min(Real(450.0), snow_v / sndep_v))
                : Real(240.0);
            const bool set_tsn0 = (has_land_tile && has_tsnow0 && v_tsnow0.size() == n2 &&
                                   std::isfinite(v_tsnow0[id2]) && v_tsnow0[id2] > 150.0f && v_tsnow0[id2] < 320.0f);
            const bool set_tsn1 = (has_land_tile && has_tsnow1 && v_tsnow1.size() == n2 &&
                                   std::isfinite(v_tsnow1[id2]) && v_tsnow1[id2] > 150.0f && v_tsnow1[id2] < 320.0f);
            Real tsn0_v   = set_tsn0
                ? ((snow_v > Real(0.0)) ? std::min(Real(273.15), static_cast<Real>(v_tsnow0[id2]))
                                        : static_cast<Real>(v_tsnow0[id2]))
                : Real(-1.0);
            Real tsn1_v   = set_tsn1
                ? ((snow_v > Real(0.0)) ? std::min(Real(273.15), static_cast<Real>(v_tsnow1[id2]))
                                        : static_cast<Real>(v_tsnow1[id2]))
                : Real(-1.0);
            const bool set_lkml = (has_water_tile && has_tlakeml && v_tlakeml.size() == n2 &&
                                   std::isfinite(v_tlakeml[id2]) && v_tlakeml[id2] > 250.0f && v_tlakeml[id2] < 330.0f);
            const Real lkml_v   = set_lkml ? static_cast<Real>(v_tlakeml[id2]) : Real(-1.0);
            const bool set_hice = (has_water_tile && has_hice && v_hice.size() == n2 &&
                                   std::isfinite(v_hice[id2]) && v_hice[id2] >= 0.0f);
            const Real hice_v   = set_hice ? std::max(Real(0.0), std::min(Real(5.0), static_cast<Real>(v_hice[id2])))
                                           : Real(0.0);
            // Always initialize missing land skin/soil temperature from true sensible t_air2m (not potential temp!)
            Real tsk_v  = (has_tskin && v_tskin.size() == n2)
                              ? static_cast<Real>(v_tskin[id2])
                              : (has_land_tile
                                     ? (has_water_tile ? (f_land * t_air2m + (Real(1.0) - f_land) * h_sst(j, i)) : t_air2m)
                                     : h_sst(j, i));
            // Cold-start land t_skin consistency: if raw driver t_skin is anomalously colder than t2m
            // (< t2m - 1.5 K), blend halfway toward t2m before snow/soil equilibration & sync_surface_ic_diagnostics.
            if (!has_w && is_land && tsk_v < t2_val - Real(1.5)) {
                tsk_v = Real(0.5) * (tsk_v + t2_val);
            }
            // Symmetric cold-start t_snow0 consistency blend (strictly !has_w -> 0-ULP warm-start parity).
            if (!has_w && set_tsn0 && snow_v > Real(1.0)) {
                const Real t_sn_ref = std::min(Real(273.15), t2_val);
                if (tsn0_v < t_sn_ref - Real(1.5)) {
                    tsn0_v = std::min(Real(273.15), Real(0.5) * (tsn0_v + t_sn_ref));
                }
            }
            Real tice_v = std::min(Real(273.15), t_air2m);

            // Detect single-level soil temperature broadcast (e.g. GDPS shallow TSOIL replicated across all 4 depths)
            // on cold-start ICs only (!has_w); warm-start restarts always preserve exact 4-layer soil profiles.
            // Precompute order-safe ts1_eff BEFORE the s=0..3 loop respecting the 274.65 K zero-curtain buffer.
            bool single_lvl_soil = false;
            bool has_ts1_eff = false;
            Real ts1_eff = Real(273.15);
            if (!has_w && has_land_tile && has_tsoil && v_tsoil.size() == nsoil2) {
                const size_t sid1 = (static_cast<size_t>(1) * ny + j0) * nx + i0;
                const size_t sid2 = (static_cast<size_t>(2) * ny + j0) * nx + i0;
                const size_t sid3 = (static_cast<size_t>(3) * ny + j0) * nx + i0;
                single_lvl_soil = (std::abs(v_tsoil[sid1] - v_tsoil[sid2]) < 1.0e-3f &&
                                   std::abs(v_tsoil[sid2] - v_tsoil[sid3]) < 1.0e-3f);
                ts1_eff = static_cast<Real>(v_tsoil[sid1]);
                if (single_lvl_soil && ts1_eff < Real(274.65)) {
                    ts1_eff = Real(0.65) * ts1_eff + Real(0.35) * Real(274.65);
                }
                has_ts1_eff = true;
            }
            // Over snowpack, cap the snow-covered fraction of skin temperature at <= min(273.15 K, tsk_v)
            // (avoiding one-sided min(tsk_v, t2_val) cold bias and without overwriting land skin with lagged soil).
            Real tsk_init = tsk_v;
            Real f_sn_ic = Real(0.0);
            Real t_snow_top_ic = tsk_v;
            if (!has_w && has_land_tile && snow_v > Real(1.0)) {
                f_sn_ic = std::min(Real(1.0), snow_v / Real(25.0));
                t_snow_top_ic = std::min(Real(273.15), tsk_v);
                const Real f_sn_skin = f_land * f_sn_ic;
                tsk_init = (Real(1.0) - f_sn_skin) * tsk_v + f_sn_skin * t_snow_top_ic;
            }

            // Precompute per-column deep-soil thermal-damping climatology & diurnal/seasonal weight
            // for single_lvl_soil fallback (extends s=1..3 warm buffer above 274.65 K on snow-free land
            // while preserving exact 274.65 K zero-curtain buffer under snowpack and multi-level drivers).
            double deep_t_clim = 274.65;
            double deep_f_wbuf = 0.0;
            if (single_lvl_soil) {
                const double lat_deg  = static_cast<double>(h_lat(j, i));
                const double lon_deg  = static_cast<double>(h_lon(j, i));
                const double abs_lat  = std::abs(lat_deg);
                const double elev_m   = std::max(0.0, static_cast<double>(h_topo_ic(j, i)));
                const double doy_eff  = (lat_deg >= 0.0) ? meta.day_of_year
                                                         : std::fmod(meta.day_of_year + 182.5, 365.0);
                const double seas_cos = std::cos(2.0 * phys::pi_num * (doy_eff - 235.0) / 365.0);
                const double t_ann    = 301.5 - 0.62 * std::max(0.0, abs_lat - 15.0) - 0.0055 * elev_m;
                deep_t_clim = t_ann + (0.16 * std::max(0.0, abs_lat - 15.0)) * seas_cos;
                const double lst_h    = std::fmod(meta.utc_hour + lon_deg / 15.0 + 48.0, 24.0);
                const double f_cool   = std::max(0.0, std::min(1.0, (0.35 - seas_cos) / 0.55));
                const double f_night  = std::max(0.0, std::min(1.0,
                    0.5 * (1.0 - std::cos(2.0 * phys::pi_num * (lst_h - 14.5) / 24.0))));
                deep_f_wbuf = std::max(f_cool, 0.6 * f_night);
            }

            for (int e = 0; e < ne; ++e) {
                h_t2m(e, j, i)  = t2_val;
                h_q2m(e, j, i)  = std::max(Real(0.0), q2_val);
                h_u10m(e, j, i) = u10_v;
                h_v10m(e, j, i) = v10_v;
                h_snow(e, j, i) = snow_v;
                if (set_rhosn) h_rhosn(e, j, i)  = rhosn_v;
                if (set_tsn0)  h_tsnow0(e, j, i) = tsn0_v;
                if (set_tsn1)  h_tsnow1(e, j, i) = tsn1_v;
                if (set_lkml)  h_lktml(e, j, i)  = lkml_v;
                if (set_hice)  h_lkhice(e, j, i) = hice_v;
                h_tskin(e, j, i) = tsk_init;
                h_tice(e, j, i)  = tice_v;
                Real ts0_ref = tsk_init;
                const int st_loc = h_stype(j, i);
                Real wilt_loc = Real(0.10), fc_loc = Real(0.36);
                if (st_loc >= 1 && st_loc <= 12) {
                    const surface::UsdaSoilProps sp = surface::usda_soil_props(st_loc);
                    wilt_loc = sp.theta_wilt;
                    fc_loc   = sp.theta_fc;
                }
                const Real f_moist_aridity = has_beta
                    ? std::max(Real(0.0), std::min(Real(1.0), (h_beta(j, i) - Real(0.12)) / Real(0.28)))
                    : Real(1.0);
                const Real f_moist_eff = (snow_v > Real(0.0)) ? Real(1.0) : f_moist_aridity;
                const Real q_cold_floor = wilt_loc + Real(0.35) * f_moist_eff * (fc_loc - wilt_loc);
                const Real t_soil_fallback = (has_land_tile && has_water_tile) ? t2_val : tsk_init;
                for (int s = 0; s < SurfaceState::N_SOIL; ++s) {
                    size_t sid = (static_cast<size_t>(s) * ny + j0) * nx + i0;
                    Real ts_val = (has_tsoil && v_tsoil.size() == nsoil2)
                                      ? static_cast<Real>(v_tsoil[sid])
                                      : t_soil_fallback;
                    if (has_land_tile && (!std::isfinite(static_cast<double>(ts_val)) || ts_val < Real(180.0))) {
                        ts_val = t_soil_fallback;
                    }
                    if (single_lvl_soil) {
                        if (s == 0) {
                            // Equilibrate lagged coarse topsoil with cold-start skin on snow-free fraction,
                            // while preserving the ~0 C sub-snow geothermal soil buffer under snowpack.
                            const Real t_eq = (f_sn_ic > Real(0.0))
                                                  ? ((Real(1.0) - f_sn_ic) * t_soil_fallback + f_sn_ic * std::min(ts_val, Real(273.15)))
                                                  : t_soil_fallback;
                            ts_val = Real(0.45) * ts_val + Real(0.55) * t_eq;
                        } else {
                            // Physical zero-curtain & seasonal/diurnal thermal-damping buffer for
                            // single-level driver dumps (extended above 274.65 K on snow-free land so cold
                            // 00Z/03Z shallow topsoil is not replicated flat across 0.25-1.5 m depths).
                            const double ts_d     = static_cast<double>(ts_val);
                            const double t_sf_tgt = std::min(ts_d + 8.0,
                                std::max(274.65, std::max(deep_t_clim, ts_d + 4.8 * deep_f_wbuf)));
                            const double f_sn_d   = static_cast<double>(f_sn_ic);
                            const Real t_deep_ref = static_cast<Real>((1.0 - f_sn_d) * t_sf_tgt + f_sn_d * 274.65);
                            if (ts_val < t_deep_ref) {
                                const Real w_deep = Real(0.35) + Real(0.20) * static_cast<Real>(s - 1);
                                ts_val = (Real(1.0) - w_deep) * ts_val + w_deep * t_deep_ref;
                            }
                        }
                    }
                    // Over snowpack (cold-start only), heal crushed cached t_soil[0] (< min(273.15, ts1_eff) - 1 K)
                    // toward min(273.15, ts1_eff) (preserving genuine permafrost where ts1_eff itself is cold),
                    // and cap warm sub-snow soil (> 273.15 K) down to 273.15 K on the snow-covered fraction.
                    if (!has_w && s == 0 && has_land_tile && f_sn_ic > Real(0.0)) {
                        if (has_ts1_eff) {
                            const Real t_sub_ref = std::min(Real(273.15), ts1_eff);
                            if (ts_val < t_sub_ref - Real(1.0)) {
                                ts_val = (Real(1.0) - f_sn_ic) * ts_val + f_sn_ic * t_sub_ref;
                            }
                        }
                        if (ts_val > Real(273.15)) {
                            ts_val = (Real(1.0) - f_sn_ic) * ts_val + f_sn_ic * Real(273.15);
                        }
                    }
                    if (s == 0) ts0_ref = ts_val;
                    h_tsoil(e, s, j, i) = ts_val;
                    Real qs_val = (has_qsoil && v_qsoil.size() == nsoil2)
                                      ? static_cast<Real>(v_qsoil[sid])
                                      : Real(0.28);
                    if (has_land_tile && (!std::isfinite(static_cast<double>(qs_val)) || qs_val <= Real(0.0))) {
                        qs_val = (f_moist_eff > Real(0.0)) ? q_cold_floor : Real(0.24);
                    }
                    // Cold-start frozen/moist soil guard: when GDPS delivers liquid-only
                    // frozen soil crushed below/near wilting point (< 0.14) over cold or snow-covered land,
                    // floor to field-relevant moisture while leaving warm AND cold arid deserts untouched.
                    if (!has_w && has_land_tile && has_qsoil && v_qsoil.size() == nsoil2 &&
                        f_moist_eff > Real(0.0) && qs_val < Real(0.14) &&
                        (ts_val < Real(276.0) || ts0_ref < Real(276.0) || snow_v > Real(0.0))) {
                        qs_val = std::max(qs_val, q_cold_floor);
                    }
                    h_qsoil(e, s, j, i) = qs_val;
                }
                // Heal double-chilled t_snow1 after ts0_ref is computed (cold-start only -> 0-ULP warm-start parity).
                if (!has_w && set_tsn1 && snow_v > Real(1.0)) {
                    const Real t_sn0_ref = set_tsn0 ? tsn0_v : t_snow_top_ic;
                    const Real tsn1_floor = std::min(
                        Real(273.15), Real(0.5) * (t_sn0_ref + std::min(Real(273.15), ts0_ref)));
                    h_tsnow1(e, j, i) = std::max(tsn1_v, tsn1_floor);
                }
            }
        }
    }
    Kokkos::deep_copy(state->sfc.t_soil, h_tsoil);
    Kokkos::deep_copy(state->sfc.q_soil, h_qsoil);
    Kokkos::deep_copy(state->sfc.snow_swe, h_snow);
    if (has_snow_depth && v_snow_depth.size() == n2) Kokkos::deep_copy(state->sfc.rho_snow, h_rhosn);
    if (has_tsnow0     && v_tsnow0.size() == n2)     Kokkos::deep_copy(state->sfc.t_snow0, h_tsnow0);
    if (has_tsnow1     && v_tsnow1.size() == n2)     Kokkos::deep_copy(state->sfc.t_snow1, h_tsnow1);
    if (has_tlakeml    && v_tlakeml.size() == n2)    Kokkos::deep_copy(state->sfc.lake_t_ml, h_lktml);
    if (has_hice       && v_hice.size() == n2)       Kokkos::deep_copy(state->sfc.lake_h_ice, h_lkhice);
    Kokkos::deep_copy(state->sfc.t_skin, h_tskin);
    Kokkos::deep_copy(state->sfc.t_ice, h_tice);
    Kokkos::deep_copy(state->sfc.t2m, h_t2m);
    Kokkos::deep_copy(state->sfc.q2m, h_q2m);
    Kokkos::deep_copy(state->sfc.u10m, h_u10m);
    Kokkos::deep_copy(state->sfc.v10m, h_v10m);

    // 4b. Anchor cold-start NWP surface-layer winds (z_agl < 160 m) to the MOST log-layer profile
    // implied by driver 10 m winds (u10m/v10m). Prevents coarse free-atmosphere pressure-level
    // winds (970-985 hPa) from causing a +2 m/s land wind bias at t=0 and overwriting u10m/v10m!
    // Guarded by !has_w so warm-start restart files (which always include w) stay bit-exact.
    if (!has_w && has_u10m && has_v10m &&
        v_u10m.size() == n2 &&
        v_v10m.size() == n2) {
        auto h_zs = grid->host_z_s();
        auto h_zw = grid->host_z_w();
        auto h_z0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.z0_land);
        constexpr double z_blend_top = 160.0;
        auto eval_scale = [&](int k, int j, int i, double& w_bl) -> double {
            double z_agl = std::max(5.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
            if (z_agl >= z_blend_top) { w_bl = 0.0; return 1.0; }
            double z0_base = std::max(5.0e-4, static_cast<double>(h_z0(j, i)));
            double z0_eff = 0.0005;
            if (h_land(j, i) > Real(0.01)) {
                const double fl = std::max(0.0, std::min(1.0, static_cast<double>(h_land(j, i))));
                double f_sn = std::min(1.0, static_cast<double>(h_snow(0, j, i)) / 25.0);
                double z0_sn = std::max(0.005, 0.55 * z0_base);
                double z0_l = (1.0 - f_sn) * z0_base + f_sn * z0_sn;
                z0_eff = (fl >= 0.999) ? z0_l : std::exp(fl * std::log(z0_l) + (1.0 - fl) * std::log(0.0005));
            }
            z0_eff = std::max(1.0e-4, std::min(0.25 * z_agl, z0_eff));
            double z10 = std::max(2.0 * z0_eff, 10.0);
            double sc = std::log(std::max(z10, z_agl) / z0_eff) / std::max(0.5, std::log(z10 / z0_eff));
            sc = std::max(1.0, std::min(2.2, sc));
            double z0_k0 = std::max(5.0, static_cast<double>(h_zs(0, j, i) - h_zw(0, j, i)));
            w_bl = (k == 0) ? 1.0 : std::max(0.0, std::min(1.0, (z_blend_top - z_agl) / std::max(10.0, z_blend_top - z0_k0)));
            return sc;
        };
        for (int k = 0; k < nz; ++k) {
            bool any_in_layer = false;
            for (int j = 0; j < ny_tot; ++j) {
                for (int i = 0; i <= nx_tot; ++i) {
                    int il = std::max(0, i - 1);
                    int ir = std::min(nx_tot - 1, i);
                    double wl = 0.0, wr = 0.0;
                    double sl = eval_scale(k, j, il, wl);
                    double sr = eval_scale(k, j, ir, wr);
                    double wm = 0.5 * (wl + wr);
                    if (wm <= 0.0) continue;
                    any_in_layer = true;
                    Real u_tgt = static_cast<Real>(0.5 * (sl * static_cast<double>(h_u10m(0, j, il)) +
                                                          sr * static_cast<double>(h_u10m(0, j, ir))));
                    Real u_new = static_cast<Real>((1.0 - wm) * static_cast<double>(h_u(0, k, j, i)) +
                                                   wm * static_cast<double>(u_tgt));
                    for (int e = 0; e < ne; ++e) h_u(e, k, j, i) = u_new;
                }
            }
            for (int j = 0; j <= ny_tot; ++j) {
                int js = std::max(0, j - 1);
                int jn = std::min(ny_tot - 1, j);
                for (int i = 0; i < nx_tot; ++i) {
                    double ws = 0.0, wn = 0.0;
                    double ss = eval_scale(k, js, i, ws);
                    double sn = eval_scale(k, jn, i, wn);
                    double wm = 0.5 * (ws + wn);
                    if (wm <= 0.0) continue;
                    any_in_layer = true;
                    Real v_tgt = static_cast<Real>(0.5 * (ss * static_cast<double>(h_v10m(0, js, i)) +
                                                          sn * static_cast<double>(h_v10m(0, jn, i))));
                    Real v_new = static_cast<Real>((1.0 - wm) * static_cast<double>(h_v(0, k, j, i)) +
                                                   wm * static_cast<double>(v_tgt));
                    for (int e = 0; e < ne; ++e) h_v(e, k, j, i) = v_new;
                }
            }
            if (!any_in_layer) break;
        }
        Kokkos::deep_copy(state->u, h_u);
        Kokkos::deep_copy(state->v, h_v);
    }

    // 5. Enforce exact discrete hydrostatic balance if pi_p was not provided
    if (!has_pi) {
        da::hydrostatic_rebalance(*grid, *ref, *state);
    }
    bc::fill_dynamics_halos(*state, meta.grid_cfg);
    bc::fill_moisture_halos(*state, meta.grid_cfg);

    meta_out = meta;
    grid_out = std::move(grid);
    ref_out = std::move(ref);
    state_out = std::move(state);
    return true;
#else
    (void)path; (void)n_ens_override; (void)meta_out; (void)grid_out; (void)ref_out; (void)state_out;
    std::cerr << "[ECHO IO] NetCDF4 support disabled at build time.\n";
    return false;
#endif
}

bool write_init_netcdf(const std::string& path,
                       const CaseMetadata& meta,
                       const Grid& grid,
                       const ReferenceState& ref,
                       const State& state,
                       int member) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;

    bool ok = true;
    auto chk = [&](int rc) { if (rc != NC_NOERR) ok = false; };

    int d_z = -1, d_y = -1, d_x = -1;
    chk(nc_def_dim(ncid, "z", nz, &d_z));
    chk(nc_def_dim(ncid, "y", ny, &d_y));
    chk(nc_def_dim(ncid, "x", nx, &d_x));
    int d3[3] = {d_z, d_y, d_x};
    int d2[2] = {d_y, d_x};

    int vu = -1, vv = -1, vw = -1, vth = -1, vqv = -1, vpi = -1, vqsmk = -1;
    int vht = -1, vlm = -1, vsst = -1, vice = -1, vt2 = -1, vq2 = -1, vu10 = -1, vv10 = -1;
    int vgvf = -1, vsoil = -1, vfor = -1, vurb = -1, vlkd = -1;
    chk(nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu));
    chk(nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv));
    chk(nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw));
    chk(nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth));
    if (state.has_smoke()) {
        chk(nc_def_var(ncid, "q_smoke", NC_FLOAT, 3, d3, &vqsmk));
    }
    chk(nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv));
    chk(nc_def_var(ncid, "pi_p", NC_FLOAT, 3, d3, &vpi));
    chk(nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht));
    chk(nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm));
    chk(nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst));
    chk(nc_def_var(ncid, "ice_frac", NC_FLOAT, 2, d2, &vice));
    chk(nc_def_var(ncid, "gvf", NC_FLOAT, 2, d2, &vgvf));
    chk(nc_def_var(ncid, "soil_type", NC_FLOAT, 2, d2, &vsoil));
    chk(nc_def_var(ncid, "forest_frac", NC_FLOAT, 2, d2, &vfor));
    chk(nc_def_var(ncid, "urban_frac", NC_FLOAT, 2, d2, &vurb));
    chk(nc_def_var(ncid, "lake_depth", NC_FLOAT, 2, d2, &vlkd));
    chk(nc_def_var(ncid, "t2m", NC_FLOAT, 2, d2, &vt2));
    chk(nc_def_var(ncid, "q2m", NC_FLOAT, 2, d2, &vq2));
    chk(nc_def_var(ncid, "u10m", NC_FLOAT, 2, d2, &vu10));
    chk(nc_def_var(ncid, "v10m", NC_FLOAT, 2, d2, &vv10));

    chk(nc_put_att_double(ncid, NC_GLOBAL, "dx", NC_DOUBLE, 1, &grid.cfg.dx));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "dy", NC_DOUBLE, 1, &grid.cfg.dy));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "z_top", NC_DOUBLE, 1, &grid.cfg.z_top));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "dz_stretch", NC_DOUBLE, 1, &grid.cfg.dz_stretch));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &grid.cfg.ref_lat));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &grid.cfg.ref_lon));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "truelat1", NC_DOUBLE, 1, &grid.cfg.truelat1));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "truelat2", NC_DOUBLE, 1, &grid.cfg.truelat2));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "day_of_year", NC_DOUBLE, 1, &meta.day_of_year));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "utc_hour", NC_DOUBLE, 1, &meta.utc_hour));
    chk(nc_put_att_double(ncid, NC_GLOBAL, "p_sfc_ref", NC_DOUBLE, 1, &meta.p_sfc_ref));
    put_text_att(ncid, NC_GLOBAL, "valid_time_utc", meta.valid_time_utc);
    put_text_att(ncid, NC_GLOBAL, "source_model", meta.source_model);
    chk(nc_enddef(ncid));

    auto h_u   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
    auto h_v   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
    auto h_w   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_thb = ref.host_theta_bar();
    auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
    auto h_ht  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_lm  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_sst = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sst);
    auto h_ice = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.ice_frac);
    auto h_gvf = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.gvf);
    auto h_st  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.soil_type);
    auto h_for = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.forest_frac);
    auto h_urb = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.urban_frac);
    auto h_lkd = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.lake_depth);
    auto h_t2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
    auto h_q2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.q2m);
    auto h_u10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.u10m);
    auto h_v10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.v10m);
    auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);

    std::vector<float> b3(static_cast<size_t>(nz) * ny * nx);
    auto put3 = [&](int vid, auto fn) {
        if (!ok) return;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i)
                    b3[(static_cast<size_t>(k) * ny + j) * nx + i] = static_cast<float>(fn(k, j + ng, i + ng));
        chk(nc_put_var_float(ncid, vid, b3.data()));
    };
    put3(vu,  [&](int k, int j, int i) {
        Real ug = Real(0.5) * (h_u(member, k, j, i) + h_u(member, k, j, i + 1));
        if (!grid.cfg.enable_map_factors) return ug;
        Real vg = Real(0.5) * (h_v(member, k, j, i) + h_v(member, k, j + 1, i));
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return ue;
    });
    put3(vv,  [&](int k, int j, int i) {
        Real vg = Real(0.5) * (h_v(member, k, j, i) + h_v(member, k, j + 1, i));
        if (!grid.cfg.enable_map_factors) return vg;
        Real ug = Real(0.5) * (h_u(member, k, j, i) + h_u(member, k, j, i + 1));
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return vn;
    });
    put3(vw,  [&](int k, int j, int i) { return Real(0.5) * (h_w(member, k, j, i) + h_w(member, k + 1, j, i)); });
    put3(vth, [&](int k, int j, int i) { return h_thb(k, j, i) + h_thp(member, k, j, i); });
    put3(vqv, [&](int k, int j, int i) { return h_qv(member, k, j, i); });
    put3(vpi, [&](int k, int j, int i) { return h_pip(member, k, j, i); });
    if (vqsmk >= 0 && state.has_smoke()) {
        auto h_qsmk = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.q_smoke);
        put3(vqsmk, [&](int k, int j, int i) { return static_cast<Real>(h_qsmk(member, k, j, i)); });
    }

    std::vector<float> b2(static_cast<size_t>(ny) * nx);
    auto put2 = [&](int vid, auto fn) {
        if (!ok) return;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                b2[static_cast<size_t>(j) * nx + i] = static_cast<float>(fn(j + ng, i + ng));
        chk(nc_put_var_float(ncid, vid, b2.data()));
    };
    put2(vht,  [&](int j, int i) { return h_ht(j, i); });
    put2(vlm,  [&](int j, int i) { return h_lm(j, i); });
    put2(vsst,  [&](int j, int i) { return h_sst(j, i); });
    put2(vice,  [&](int j, int i) { return h_ice(j, i); });
    put2(vgvf,  [&](int j, int i) { return h_gvf(j, i); });
    put2(vsoil, [&](int j, int i) { return static_cast<float>(h_st(j, i)); });
    put2(vfor,  [&](int j, int i) { return h_for(j, i); });
    put2(vurb,  [&](int j, int i) { return h_urb(j, i); });
    put2(vlkd,  [&](int j, int i) { return h_lkd(j, i); });
    put2(vt2,   [&](int j, int i) { return h_t2(member, j, i); });
    put2(vq2,  [&](int j, int i) { return h_q2(member, j, i); });
    put2(vu10, [&](int j, int i) {
        Real ug = h_u10(member, j, i);
        if (!grid.cfg.enable_map_factors) return ug;
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(ug, h_v10(member, j, i), static_cast<double>(h_lon(j, i)), ue, vn);
        return ue;
    });
    put2(vv10, [&](int j, int i) {
        Real vg = h_v10(member, j, i);
        if (!grid.cfg.enable_map_factors) return vg;
        Real ue = Real(0.0), vn = Real(0.0);
        grid.proj.grid_to_earth_wind(h_u10(member, j, i), vg, static_cast<double>(h_lon(j, i)), ue, vn);
        return vn;
    });

    chk(nc_close(ncid));
    return ok;
#else
    (void)path; (void)meta; (void)grid; (void)ref; (void)state; (void)member;
    return false;
#endif
}


// ============================================================================
// Warm-Cycling Ensemble Restart Save / Load (for 6-min / hourly cycling)
// ============================================================================
bool save_restart_netcdf(const std::string& path, const Grid& grid, const State& state,
                         const ReferenceState* ref) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;

    const int ne = state.n_ens;
    const int nz = state.nz;
    const int ny = state.ny_tot;
    const int nx = state.nx_tot;

    bool ok = true;
    auto chk = [&](int rc) { if (rc != NC_NOERR) ok = false; };

    int de = -1, dz = -1, dz1 = -1, dy = -1, dy1 = -1, dx = -1, dx1 = -1, dsoil = -1;
    chk(nc_def_dim(ncid, "ens", ne, &de));
    chk(nc_def_dim(ncid, "z", nz, &dz));
    chk(nc_def_dim(ncid, "z1", nz + 1, &dz1));
    chk(nc_def_dim(ncid, "y", ny, &dy));
    chk(nc_def_dim(ncid, "y1", ny + 1, &dy1));
    chk(nc_def_dim(ncid, "x", nx, &dx));
    chk(nc_def_dim(ncid, "x1", nx + 1, &dx1));
    chk(nc_def_dim(ncid, "soil", SurfaceState::N_SOIL, &dsoil));

    int du[4] = {de, dz, dy, dx1};
    int dv[4] = {de, dz, dy1, dx};
    int dw[4] = {de, dz1, dy, dx};
    int ds[4] = {de, dz, dy, dx};
    int d4soil[4] = {de, dsoil, dy, dx};
    int d3[3] = {de, dy, dx};

    int vu = -1, vv = -1, vw = -1, vth = -1, vpi = -1, vqv = -1, vqc = -1, vnc = -1;
    int vqr = -1, vnr = -1, vqi = -1, vqir = -1, vbir = -1, vni = -1, vtke = -1, vpr = -1, vpic = -1;
    int vqi2 = -1, vqir2 = -1, vbir2 = -1, vni2 = -1;
    int vzi1 = -1, vzi2 = -1, vqsmk = -1, vsmkw = -1, vsmkd = -1;
    const bool save_2cat     = state.has_p3_2cat();
    const bool save_3mom     = state.has_p3_3mom();
    const bool save_3mom_c2  = state.has_p3_3mom_cat2();
    const bool save_smoke    = state.has_smoke();
    const bool save_smk_dep  = state.has_smoke_dep();
    int vtsoil = -1, vqsoil = -1, vswe = -1, vtice = -1, vtskin = -1, vustar = -1;
    int vtsn0 = -1, vtsn1 = -1, vrsn = -1, vsnliq = -1, vsnage = -1, vtveg = -1;
    int vlktml = -1, vlkhml = -1, vlktbot = -1, vlkhice = -1;
    int vswd = -1, vswn = -1, vlwd = -1, vlwn = -1;
    int vt2m = -1, vq2m = -1, vu10m = -1, vv10m = -1, vpblh = -1;
    int dref = -1, vref_th = -1, vref_pi = -1;
    const bool save_ref = (ref != nullptr &&
                           ref->h_theta_tab_.extent(0) >= 2 &&
                           ref->h_pi_tab_.extent(0) == ref->h_theta_tab_.extent(0) &&
                           static_cast<double>(ref->inv_dz_tab_) > 0.0);
    chk(nc_def_var(ncid, "u", NC_FLOAT, 4, du, &vu));
    chk(nc_def_var(ncid, "v", NC_FLOAT, 4, dv, &vv));
    chk(nc_def_var(ncid, "w", NC_FLOAT, 4, dw, &vw));
    chk(nc_def_var(ncid, "theta_p", NC_FLOAT, 4, ds, &vth));
    chk(nc_def_var(ncid, "pi_p", NC_FLOAT, 4, ds, &vpi));
    chk(nc_def_var(ncid, "qv", NC_FLOAT, 4, ds, &vqv));
    chk(nc_def_var(ncid, "qc", NC_FLOAT, 4, ds, &vqc));
    chk(nc_def_var(ncid, "nc", NC_FLOAT, 4, ds, &vnc));
    chk(nc_def_var(ncid, "qr", NC_FLOAT, 4, ds, &vqr));
    chk(nc_def_var(ncid, "nr", NC_FLOAT, 4, ds, &vnr));
    chk(nc_def_var(ncid, "qi", NC_FLOAT, 4, ds, &vqi));
    chk(nc_def_var(ncid, "qir", NC_FLOAT, 4, ds, &vqir));
    chk(nc_def_var(ncid, "bir", NC_FLOAT, 4, ds, &vbir));
    chk(nc_def_var(ncid, "ni", NC_FLOAT, 4, ds, &vni));
    if (save_2cat) {
        chk(nc_def_var(ncid, "qi2", NC_FLOAT, 4, ds, &vqi2));
        chk(nc_def_var(ncid, "qir2", NC_FLOAT, 4, ds, &vqir2));
        chk(nc_def_var(ncid, "bir2", NC_FLOAT, 4, ds, &vbir2));
        chk(nc_def_var(ncid, "ni2", NC_FLOAT, 4, ds, &vni2));
    }
    if (save_3mom) {
        chk(nc_def_var(ncid, "zi1", NC_FLOAT, 4, ds, &vzi1));
    }
    if (save_3mom_c2) {
        chk(nc_def_var(ncid, "zi2", NC_FLOAT, 4, ds, &vzi2));
    }
    if (save_smoke) {
        chk(nc_def_var(ncid, "q_smoke", NC_FLOAT, 4, ds, &vqsmk));
    }
    if (save_smk_dep) {
        chk(nc_def_var(ncid, "smoke_wet_dep", NC_DOUBLE, 3, d3, &vsmkw));
        chk(nc_def_var(ncid, "smoke_dry_dep", NC_DOUBLE, 3, d3, &vsmkd));
    }
    chk(nc_def_var(ncid, "tke", NC_FLOAT, 4, ds, &vtke));
    chk(nc_def_var(ncid, "precip_rain", NC_FLOAT, 3, d3, &vpr));
    chk(nc_def_var(ncid, "precip_ice", NC_FLOAT, 3, d3, &vpic));
    chk(nc_def_var(ncid, "t_soil", NC_FLOAT, 4, d4soil, &vtsoil));
    chk(nc_def_var(ncid, "q_soil", NC_FLOAT, 4, d4soil, &vqsoil));
    chk(nc_def_var(ncid, "snow_swe", NC_FLOAT, 3, d3, &vswe));
    chk(nc_def_var(ncid, "t_snow0", NC_FLOAT, 3, d3, &vtsn0));
    chk(nc_def_var(ncid, "t_snow1", NC_FLOAT, 3, d3, &vtsn1));
    chk(nc_def_var(ncid, "rho_snow", NC_FLOAT, 3, d3, &vrsn));
    chk(nc_def_var(ncid, "snow_liq", NC_FLOAT, 3, d3, &vsnliq));
    chk(nc_def_var(ncid, "snow_age_days", NC_FLOAT, 3, d3, &vsnage));
    chk(nc_def_var(ncid, "t_veg", NC_FLOAT, 3, d3, &vtveg));
    chk(nc_def_var(ncid, "lake_t_ml", NC_FLOAT, 3, d3, &vlktml));
    chk(nc_def_var(ncid, "lake_h_ml", NC_FLOAT, 3, d3, &vlkhml));
    chk(nc_def_var(ncid, "lake_t_bot", NC_FLOAT, 3, d3, &vlktbot));
    chk(nc_def_var(ncid, "lake_h_ice", NC_FLOAT, 3, d3, &vlkhice));
    chk(nc_def_var(ncid, "t_ice", NC_FLOAT, 3, d3, &vtice));
    chk(nc_def_var(ncid, "t_skin", NC_FLOAT, 3, d3, &vtskin));
    chk(nc_def_var(ncid, "ustar", NC_FLOAT, 3, d3, &vustar));
    chk(nc_def_var(ncid, "sw_down", NC_FLOAT, 3, d3, &vswd));
    chk(nc_def_var(ncid, "sw_net", NC_FLOAT, 3, d3, &vswn));
    chk(nc_def_var(ncid, "lw_down", NC_FLOAT, 3, d3, &vlwd));
    chk(nc_def_var(ncid, "lw_net", NC_FLOAT, 3, d3, &vlwn));
    chk(nc_def_var(ncid, "t2m", NC_FLOAT, 3, d3, &vt2m));
    chk(nc_def_var(ncid, "q2m", NC_FLOAT, 3, d3, &vq2m));
    chk(nc_def_var(ncid, "u10m", NC_FLOAT, 3, d3, &vu10m));
    chk(nc_def_var(ncid, "v10m", NC_FLOAT, 3, d3, &vv10m));
    chk(nc_def_var(ncid, "pblh", NC_FLOAT, 3, d3, &vpblh));
    if (save_ref) {
        const size_t n_ref = ref->h_theta_tab_.extent(0);
        chk(nc_def_dim(ncid, "ref_tab", n_ref, &dref));
        chk(nc_def_var(ncid, "ref_theta_tab", NC_FLOAT, 1, &dref, &vref_th));
        chk(nc_def_var(ncid, "ref_pi_tab", NC_FLOAT, 1, &dref, &vref_pi));
        const double inv_dz_d = static_cast<double>(ref->inv_dz_tab_);
        chk(nc_put_att_double(ncid, NC_GLOBAL, "ref_inv_dz_tab", NC_DOUBLE, 1, &inv_dz_d));
    }
    chk(nc_put_att_double(ncid, NC_GLOBAL, "sim_time_s", NC_DOUBLE, 1, &state.sim_time_s));
    chk(nc_enddef(ncid));

#if defined(KOKKOS_ENABLE_CUDA)
    using RestartHostSpace = Kokkos::CudaHostPinnedSpace;
#else
    using RestartHostSpace = HostMemSpace;
#endif
    using RestartSlice3H = Kokkos::View<Real***, Kokkos::LayoutRight, RestartHostSpace>;
    using RestartStorSlice3H = Kokkos::View<StorageReal***, Kokkos::LayoutRight, RestartHostSpace>;
    RestartSlice3H h_slice4;
    RestartStorSlice3H h_slice4_stor;
    RestartSlice3H h_slice3;
    std::vector<float> f32_buf;

    auto put_v4_stor = [&](int vid, const View4D<StorageReal>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const int d3 = v.extent_int(3);
        const size_t slice_n = static_cast<size_t>(d1) * static_cast<size_t>(d2) * static_cast<size_t>(d3);
        if (h_slice4_stor.extent_int(0) != d1 || h_slice4_stor.extent_int(1) != d2 ||
            h_slice4_stor.extent_int(2) != d3) {
            h_slice4_stor = RestartStorSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice4s"),
                                               d1, d2, d3);
        }
        for (int e = 0; e < d0 && ok; ++e) {
            auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_slice4_stor, d_sub);
            if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
            size_t idx = 0;
            for (int b = 0; b < d1; ++b)
                for (int c = 0; c < d2; ++c)
                    for (int d = 0; d < d3; ++d)
                        f32_buf[idx++] = static_cast<float>(h_slice4_stor(b, c, d));
            size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(d1), static_cast<size_t>(d2), static_cast<size_t>(d3)};
            chk(nc_put_vara_float(ncid, vid, start, count, f32_buf.data()));
        }
    };

    // Stream 4D views member-by-member (1/ne peak host RAM) with pinned DMA + direct float32 fast path
    auto put_v4 = [&](int vid, const View4D<Real>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const int d3 = v.extent_int(3);
        const size_t slice_n = static_cast<size_t>(d1) * static_cast<size_t>(d2) * static_cast<size_t>(d3);
        if (h_slice4.extent_int(0) != d1 || h_slice4.extent_int(1) != d2 || h_slice4.extent_int(2) != d3) {
            h_slice4 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice4"),
                                      d1, d2, d3);
        }
        for (int e = 0; e < d0 && ok; ++e) {
            auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
            Kokkos::deep_copy(h_slice4, d_sub);
            const float* src_ptr = nullptr;
            if constexpr (std::is_same_v<Real, float>) {
                if (h_slice4.span_is_contiguous()) {
                    src_ptr = h_slice4.data();
                }
            }
            if (src_ptr == nullptr) {
                if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
                if (h_slice4.span_is_contiguous()) {
                    const Real* raw = h_slice4.data();
                    for (size_t idx = 0; idx < slice_n; ++idx) {
                        f32_buf[idx] = static_cast<float>(raw[idx]);
                    }
                } else {
                    size_t idx = 0;
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            for (int d = 0; d < d3; ++d)
                                f32_buf[idx++] = static_cast<float>(h_slice4(b, c, d));
                }
                src_ptr = f32_buf.data();
            }
            size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
            size_t count[4] = {1, static_cast<size_t>(d1), static_cast<size_t>(d2), static_cast<size_t>(d3)};
            chk(nc_put_vara_float(ncid, vid, start, count, src_ptr));
        }
    };
    auto put_v3 = [&](int vid, const View3D<Real>& v) {
        if (!ok) return;
        const int d0 = v.extent_int(0);
        const int d1 = v.extent_int(1);
        const int d2 = v.extent_int(2);
        const size_t total_n = static_cast<size_t>(d0) * static_cast<size_t>(d1) * static_cast<size_t>(d2);
        if (h_slice3.extent_int(0) != d0 || h_slice3.extent_int(1) != d1 || h_slice3.extent_int(2) != d2) {
            h_slice3 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.h_slice3"),
                                      d0, d1, d2);
        }
        Kokkos::deep_copy(h_slice3, v);
        const float* src_ptr = nullptr;
        if constexpr (std::is_same_v<Real, float>) {
            if (h_slice3.span_is_contiguous()) {
                src_ptr = h_slice3.data();
            }
        }
        if (src_ptr == nullptr) {
            if (f32_buf.size() < total_n) f32_buf.resize(total_n);
            if (h_slice3.span_is_contiguous()) {
                const Real* raw = h_slice3.data();
                for (size_t idx = 0; idx < total_n; ++idx) {
                    f32_buf[idx] = static_cast<float>(raw[idx]);
                }
            } else {
                size_t idx = 0;
                for (int a = 0; a < d0; ++a)
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            f32_buf[idx++] = static_cast<float>(h_slice3(a, b, c));
            }
            src_ptr = f32_buf.data();
        }
        chk(nc_put_var_float(ncid, vid, src_ptr));
    };

    put_v4(vu, state.u);     put_v4(vv, state.v);     put_v4(vw, state.w);
    put_v4(vth, state.theta_p); put_v4(vpi, state.pi_p);
    put_v4(vqv, state.qv);   put_v4_stor(vqc, state.qc);   put_v4_stor(vnc, state.nc);   put_v4_stor(vqr, state.qr);
    put_v4_stor(vnr, state.nr);   put_v4_stor(vqi, state.qi);   put_v4_stor(vqir, state.qir);
    put_v4_stor(vbir, state.bir); put_v4_stor(vni, state.ni);   put_v4(vtke, state.tke);
    if (save_2cat) {
        put_v4_stor(vqi2, state.qi2);
        put_v4_stor(vqir2, state.qir2);
        put_v4_stor(vbir2, state.bir2);
        put_v4_stor(vni2, state.ni2);
    }
    if (save_3mom)    put_v4_stor(vzi1, state.zi1);
    if (save_3mom_c2) put_v4_stor(vzi2, state.zi2);
    if (save_smoke)   put_v4_stor(vqsmk, state.q_smoke);
    if (save_smk_dep && ok) {
        auto put_v3_d = [&](int vid, const View3D<SolverReal>& v) {
            if (!ok) return;
            auto hm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
            const int d0 = hm.extent_int(0), d1 = hm.extent_int(1), d2 = hm.extent_int(2);
            std::vector<double> d_buf(static_cast<size_t>(d0) * d1 * d2);
            size_t idx = 0;
            for (int a = 0; a < d0; ++a)
                for (int b = 0; b < d1; ++b)
                    for (int c = 0; c < d2; ++c)
                        d_buf[idx++] = static_cast<double>(hm(a, b, c));
            chk(nc_put_var_double(ncid, vid, d_buf.data()));
        };
        put_v3_d(vsmkw, state.smoke_wet_dep);
        put_v3_d(vsmkd, state.smoke_dry_dep);
    }
    put_v3(vpr, state.precip_rain); put_v3(vpic, state.precip_ice);
    put_v4(vtsoil, state.sfc.t_soil); put_v4(vqsoil, state.sfc.q_soil);
    put_v3(vswe, state.sfc.snow_swe);
    put_v3(vtsn0, state.sfc.t_snow0); put_v3(vtsn1, state.sfc.t_snow1);
    put_v3(vrsn, state.sfc.rho_snow); put_v3(vsnliq, state.sfc.snow_liq);
    put_v3(vsnage, state.sfc.snow_age_days); put_v3(vtveg, state.sfc.t_veg);
    put_v3(vlktml, state.sfc.lake_t_ml); put_v3(vlkhml, state.sfc.lake_h_ml);
    put_v3(vlktbot, state.sfc.lake_t_bot); put_v3(vlkhice, state.sfc.lake_h_ice);
    put_v3(vtice, state.sfc.t_ice);
    put_v3(vtskin, state.sfc.t_skin);
    put_v3(vustar, state.sfc.ustar);
    put_v3(vswd, state.sfc.sw_down); put_v3(vswn, state.sfc.sw_net);
    put_v3(vlwd, state.sfc.lw_down); put_v3(vlwn, state.sfc.lw_net);
    put_v3(vt2m, state.sfc.t2m);     put_v3(vq2m, state.sfc.q2m);
    put_v3(vu10m, state.sfc.u10m);   put_v3(vv10m, state.sfc.v10m);
    put_v3(vpblh, state.sfc.pblh);
    if (save_ref && ok) {
        const size_t n_ref = ref->h_theta_tab_.extent(0);
        std::vector<float> b_th(n_ref), b_pi(n_ref);
        for (size_t k = 0; k < n_ref; ++k) {
            b_th[k] = static_cast<float>(ref->h_theta_tab_(k));
            b_pi[k] = static_cast<float>(ref->h_pi_tab_(k));
        }
        chk(nc_put_var_float(ncid, vref_th, b_th.data()));
        chk(nc_put_var_float(ncid, vref_pi, b_pi.data()));
    }

    chk(nc_close(ncid));
    (void)grid;
    return ok;
#else
    (void)path; (void)grid; (void)state; (void)ref;
    return false;
#endif
}

bool load_restart_netcdf(const std::string& path, const Grid& grid, State& state,
                         const ReferenceState* ref, bool* loaded_sfc_diag) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    bool ok = false;
    bool got_sfc_diag = false;
    std::vector<float> old_ref_th, old_ref_pi;
    double old_inv_dz = 0.0;
    {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        int ncid = -1;
        if (nc_open(path.c_str(), NC_NOWRITE, &ncid) != NC_NOERR) return false;

#if defined(KOKKOS_ENABLE_CUDA)
        using RestartHostSpace = Kokkos::CudaHostPinnedSpace;
#else
        using RestartHostSpace = HostMemSpace;
#endif
        using RestartSlice3H = Kokkos::View<Real***, Kokkos::LayoutRight, RestartHostSpace>;
        RestartSlice3H h_slice4;
        RestartSlice3H h_slice3;
        std::vector<float> f32_buf;

        auto get_v4 = [&](const char* name, View4D<Real>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 4) return false;
            int dimids[4] = {-1, -1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const int d3 = v.extent_int(3);
            const size_t exp_dims[4] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1),
                static_cast<size_t>(d2), static_cast<size_t>(d3)
            };
            for (int ax = 0; ax < 4; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) {
                    return false;
                }
            }
            const size_t slice_n = exp_dims[1] * exp_dims[2] * exp_dims[3];
            if (h_slice4.extent_int(0) != d1 || h_slice4.extent_int(1) != d2 || h_slice4.extent_int(2) != d3) {
                h_slice4 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h4"),
                                          d1, d2, d3);
            }
            for (int e = 0; e < d0; ++e) {
                size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
                size_t count[4] = {1, exp_dims[1], exp_dims[2], exp_dims[3]};
                bool direct_loaded = false;
                if constexpr (std::is_same_v<Real, float>) {
                    if (h_slice4.span_is_contiguous()) {
                        if (nc_get_vara_float(ncid, varid, start, count, h_slice4.data()) != NC_NOERR) {
                            return false;
                        }
                        direct_loaded = true;
                    }
                }
                if (!direct_loaded) {
                    if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
                    if (nc_get_vara_float(ncid, varid, start, count, f32_buf.data()) != NC_NOERR) {
                        return false;
                    }
                    if (h_slice4.span_is_contiguous()) {
                        Real* raw = h_slice4.data();
                        for (size_t idx = 0; idx < slice_n; ++idx) {
                            raw[idx] = static_cast<Real>(f32_buf[idx]);
                        }
                    } else {
                        size_t idx = 0;
                        for (int b = 0; b < d1; ++b)
                            for (int c = 0; c < d2; ++c)
                                for (int d = 0; d < d3; ++d)
                                    h_slice4(b, c, d) = static_cast<Real>(f32_buf[idx++]);
                    }
                }
                auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                Kokkos::deep_copy(d_sub, h_slice4);
            }
            return true;
        };
        auto get_v3 = [&](const char* name, View3D<Real>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 3) return false;
            int dimids[3] = {-1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const size_t exp_dims[3] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1), static_cast<size_t>(d2)
            };
            for (int ax = 0; ax < 3; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) {
                    return false;
                }
            }
            const size_t total_n = exp_dims[0] * exp_dims[1] * exp_dims[2];
            if (h_slice3.extent_int(0) != d0 || h_slice3.extent_int(1) != d1 || h_slice3.extent_int(2) != d2) {
                h_slice3 = RestartSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h3"),
                                          d0, d1, d2);
            }
            bool direct_loaded = false;
            if constexpr (std::is_same_v<Real, float>) {
                if (h_slice3.span_is_contiguous()) {
                    if (nc_get_var_float(ncid, varid, h_slice3.data()) != NC_NOERR) return false;
                    direct_loaded = true;
                }
            }
            if (!direct_loaded) {
                if (f32_buf.size() < total_n) f32_buf.resize(total_n);
                if (nc_get_var_float(ncid, varid, f32_buf.data()) != NC_NOERR) return false;
                if (h_slice3.span_is_contiguous()) {
                    Real* raw = h_slice3.data();
                    for (size_t idx = 0; idx < total_n; ++idx) {
                        raw[idx] = static_cast<Real>(f32_buf[idx]);
                    }
                } else {
                    size_t idx = 0;
                    for (int a = 0; a < d0; ++a)
                        for (int b = 0; b < d1; ++b)
                            for (int c = 0; c < d2; ++c)
                                h_slice3(a, b, c) = static_cast<Real>(f32_buf[idx++]);
                }
            }
            Kokkos::deep_copy(v, h_slice3);
            return true;
        };

        using RestartStorSlice3H = Kokkos::View<StorageReal***, Kokkos::LayoutRight, RestartHostSpace>;
        RestartStorSlice3H h_slice4_stor;
        auto get_v4_stor = [&](const char* name, View4D<StorageReal>& v) -> bool {
            int varid = -1;
            if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
            int ndims = 0;
            if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 4) return false;
            int dimids[4] = {-1, -1, -1, -1};
            if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
            const int d0 = v.extent_int(0);
            const int d1 = v.extent_int(1);
            const int d2 = v.extent_int(2);
            const int d3 = v.extent_int(3);
            const size_t exp_dims[4] = {
                static_cast<size_t>(d0), static_cast<size_t>(d1),
                static_cast<size_t>(d2), static_cast<size_t>(d3)
            };
            for (int ax = 0; ax < 4; ++ax) {
                size_t len = 0;
                if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_dims[ax]) return false;
            }
            const size_t slice_n = exp_dims[1] * exp_dims[2] * exp_dims[3];
            if (h_slice4_stor.extent_int(0) != d1 || h_slice4_stor.extent_int(1) != d2 ||
                h_slice4_stor.extent_int(2) != d3) {
                h_slice4_stor = RestartStorSlice3H(Kokkos::view_alloc(Kokkos::WithoutInitializing, "restart.load_h4s"),
                                                   d1, d2, d3);
            }
            if (f32_buf.size() < slice_n) f32_buf.resize(slice_n);
            for (int e = 0; e < d0; ++e) {
                size_t start[4] = {static_cast<size_t>(e), 0, 0, 0};
                size_t count[4] = {1, exp_dims[1], exp_dims[2], exp_dims[3]};
                if (nc_get_vara_float(ncid, varid, start, count, f32_buf.data()) != NC_NOERR) return false;
                size_t idx = 0;
                for (int b = 0; b < d1; ++b)
                    for (int c = 0; c < d2; ++c)
                        for (int d = 0; d < d3; ++d)
                            h_slice4_stor(b, c, d) = StorageReal(f32_buf[idx++]);
                auto d_sub = Kokkos::subview(v, e, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL);
                Kokkos::deep_copy(d_sub, h_slice4_stor);
            }
            return true;
        };

        ok = get_v4("u", state.u) && get_v4("v", state.v) && get_v4("w", state.w) &&
             get_v4("theta_p", state.theta_p) && get_v4("pi_p", state.pi_p) &&
             get_v4("qv", state.qv) && get_v4_stor("qc", state.qc) && get_v4_stor("qr", state.qr) &&
             get_v4_stor("nr", state.nr) && get_v4_stor("qi", state.qi) && get_v4_stor("qir", state.qir) &&
             get_v4_stor("bir", state.bir) && get_v4_stor("ni", state.ni) && get_v4("tke", state.tke) &&
             get_v3("precip_rain", state.precip_rain) && get_v3("precip_ice", state.precip_ice);
        // Optional 2-moment cloud droplet number & prognostic surface/soil/snow state (backward compatible)
        if (!get_v4_stor("nc", state.nc)) {
            Kokkos::deep_copy(state.nc, StorageReal(0.0f));
        }
        if (state.has_p3_2cat()) {
            if (!get_v4_stor("qi2", state.qi2))   Kokkos::deep_copy(state.qi2,  StorageReal(0.0f));
            if (!get_v4_stor("qir2", state.qir2)) Kokkos::deep_copy(state.qir2, StorageReal(0.0f));
            if (!get_v4_stor("bir2", state.bir2)) Kokkos::deep_copy(state.bir2, StorageReal(0.0f));
            if (!get_v4_stor("ni2", state.ni2))   Kokkos::deep_copy(state.ni2,  StorageReal(0.0f));
        }
        if (state.has_p3_3mom()) {
            if (!get_v4_stor("zi1", state.zi1)) Kokkos::deep_copy(state.zi1, StorageReal(0.0f));
        }
        if (state.has_p3_3mom_cat2()) {
            if (!get_v4_stor("zi2", state.zi2)) Kokkos::deep_copy(state.zi2, StorageReal(0.0f));
        }
        if (state.has_smoke()) {
            if (!get_v4_stor("q_smoke", state.q_smoke)) Kokkos::deep_copy(state.q_smoke, StorageReal(0.0f));
        }
        if (state.has_smoke_dep()) {
            auto get_v3_d = [&](const char* name, View3D<SolverReal>& v) -> bool {
                int varid = -1;
                if (nc_inq_varid(ncid, name, &varid) != NC_NOERR) return false;
                int ndims = 0;
                if (nc_inq_varndims(ncid, varid, &ndims) != NC_NOERR || ndims != 3) return false;
                int dimids[3] = {-1, -1, -1};
                if (nc_inq_vardimid(ncid, varid, dimids) != NC_NOERR) return false;
                const int d0 = v.extent_int(0), d1 = v.extent_int(1), d2 = v.extent_int(2);
                const size_t exp_d[3] = {static_cast<size_t>(d0), static_cast<size_t>(d1), static_cast<size_t>(d2)};
                for (int ax = 0; ax < 3; ++ax) {
                    size_t len = 0;
                    if (nc_inq_dimlen(ncid, dimids[ax], &len) != NC_NOERR || len != exp_d[ax]) return false;
                }
                std::vector<double> d_buf(exp_d[0] * exp_d[1] * exp_d[2]);
                if (nc_get_var_double(ncid, varid, d_buf.data()) != NC_NOERR) return false;
                auto hm = Kokkos::create_mirror_view(v);
                size_t idx = 0;
                for (int a = 0; a < d0; ++a)
                    for (int b = 0; b < d1; ++b)
                        for (int c = 0; c < d2; ++c)
                            hm(a, b, c) = static_cast<SolverReal>(d_buf[idx++]);
                Kokkos::deep_copy(v, hm);
                return true;
            };
            if (!get_v3_d("smoke_wet_dep", state.smoke_wet_dep)) Kokkos::deep_copy(state.smoke_wet_dep, SolverReal(0.0));
            if (!get_v3_d("smoke_dry_dep", state.smoke_dry_dep)) Kokkos::deep_copy(state.smoke_dry_dep, SolverReal(0.0));
        }
        (void)get_v4("t_soil", state.sfc.t_soil);
        (void)get_v4("q_soil", state.sfc.q_soil);
        (void)get_v3("snow_swe", state.sfc.snow_swe);
        (void)get_v3("t_snow0", state.sfc.t_snow0);
        (void)get_v3("t_snow1", state.sfc.t_snow1);
        (void)get_v3("rho_snow", state.sfc.rho_snow);
        (void)get_v3("snow_liq", state.sfc.snow_liq);
        (void)get_v3("snow_age_days", state.sfc.snow_age_days);
        (void)get_v3("t_veg", state.sfc.t_veg);
        (void)get_v3("lake_t_ml", state.sfc.lake_t_ml);
        (void)get_v3("lake_h_ml", state.sfc.lake_h_ml);
        (void)get_v3("lake_t_bot", state.sfc.lake_t_bot);
        (void)get_v3("lake_h_ice", state.sfc.lake_h_ice);
        (void)get_v3("t_ice", state.sfc.t_ice);
        (void)get_v3("t_skin", state.sfc.t_skin);
        (void)get_v3("ustar", state.sfc.ustar);
        (void)get_v3("sw_down", state.sfc.sw_down);
        (void)get_v3("sw_net", state.sfc.sw_net);
        (void)get_v3("lw_down", state.sfc.lw_down);
        (void)get_v3("lw_net", state.sfc.lw_net);
        const bool got_t2m  = get_v3("t2m", state.sfc.t2m);
        const bool got_q2m  = get_v3("q2m", state.sfc.q2m);
        const bool got_u10m = get_v3("u10m", state.sfc.u10m);
        const bool got_v10m = get_v3("v10m", state.sfc.v10m);
        (void)get_v3("pblh", state.sfc.pblh);
        got_sfc_diag = (got_t2m && got_q2m && got_u10m && got_v10m);

        if (ok && ref != nullptr) {
            if (read_var_float_opt(ncid, "ref_theta_tab", old_ref_th) &&
                read_var_float_opt(ncid, "ref_pi_tab", old_ref_pi)) {
                get_att_double_opt(ncid, "ref_inv_dz_tab", old_inv_dz);
            }
        }
        get_att_double_opt(ncid, "sim_time_s", state.sim_time_s);
        nc_close(ncid);
    }
    if (loaded_sfc_diag != nullptr) {
        *loaded_sfc_diag = got_sfc_diag;
    }

    // Re-reference (theta_p, pi_p) when loading a restart onto a shifted ReferenceState (e.g. L1 hourly cycling)
    if (ok && ref != nullptr && old_inv_dz > 0.0 &&
        old_ref_th.size() >= 2 && old_ref_pi.size() == old_ref_th.size()) {
        const size_t n_old = old_ref_th.size();
        bool ref_differs = (n_old != ref->h_theta_tab_.extent(0) ||
                            std::abs(old_inv_dz - static_cast<double>(ref->inv_dz_tab_)) > 1.0e-12);
        if (!ref_differs) {
            for (size_t idx = 0; idx < n_old; ++idx) {
                if (std::abs(static_cast<double>(old_ref_th[idx]) - static_cast<double>(ref->h_theta_tab_(idx))) > 1.0e-6 ||
                    std::abs(static_cast<double>(old_ref_pi[idx]) - static_cast<double>(ref->h_pi_tab_(idx))) > 1.0e-7) {
                    ref_differs = true;
                    break;
                }
            }
        }
        if (ref_differs) {
            const int n_tab_old = static_cast<int>(n_old) - 1;
            const double inv_dz_old = old_inv_dz;
            auto eval_old = [&](const std::vector<float>& tab, double z) -> double {
                const double f = z * inv_dz_old;
                if (f <= 0.0) return static_cast<double>(tab[0]);
                const int idx = static_cast<int>(f);
                if (idx >= n_tab_old) return static_cast<double>(tab[static_cast<size_t>(n_tab_old)]);
                const double frac = f - static_cast<double>(idx);
                const double v0 = static_cast<double>(tab[static_cast<size_t>(idx)]);
                const double v1 = static_cast<double>(tab[static_cast<size_t>(idx + 1)]);
                return v0 + frac * (v1 - v0);
            };

            auto h_zs    = grid.host_z_s();
            auto h_thbar = ref->host_theta_bar();
            auto h_pibar = ref->host_pi_bar();
            auto h_thp   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
            auto h_pip   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);

            const int ne = state.n_ens;
            const int nz = state.nz;
            const int ny = state.ny_tot;
            const int nx = state.nx_tot;
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const double z = static_cast<double>(h_zs(k, j, i));
                        const double dth = eval_old(old_ref_th, z) - static_cast<double>(h_thbar(k, j, i));
                        const double dpi = eval_old(old_ref_pi, z) - static_cast<double>(h_pibar(k, j, i));
                        for (int e = 0; e < ne; ++e) {
                            h_thp(e, k, j, i) = static_cast<Real>(static_cast<double>(h_thp(e, k, j, i)) + dth);
                            h_pip(e, k, j, i) = static_cast<Real>(static_cast<double>(h_pip(e, k, j, i)) + dpi);
                        }
                    }
                }
            }
            Kokkos::deep_copy(state.theta_p, h_thp);
            Kokkos::deep_copy(state.pi_p, h_pip);
        }
    }

    if (ok) {
        bc::fill_dynamics_halos(state, grid.cfg);
        bc::fill_moisture_halos(state, grid.cfg);
    }
    return ok;
#else
    (void)path; (void)grid; (void)state; (void)ref; (void)loaded_sfc_diag;
    return false;
#endif
}

bool load_boost_manifest(const std::string& path,
                         std::vector<BoostLegConfig>& legs_out,
                         BoostManifestMeta* meta_out) {
    legs_out.clear();
    if (meta_out != nullptr) *meta_out = BoostManifestMeta{};
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "[ECHO IO] Failed to open boost manifest: " << path << "\n";
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) return false;

    auto skip_ws = [&](size_t& p) {
        while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p]))) ++p;
    };
    auto parse_json_string = [&](size_t& p, std::string& out) -> bool {
        skip_ws(p);
        if (p >= text.size() || text[p] != '"') return false;
        ++p;
        out.clear();
        while (p < text.size()) {
            char c = text[p++];
            if (c == '"') return true;
            if (c == '\\' && p < text.size()) {
                char e = text[p++];
                if (e == 'n') out.push_back('\n');
                else if (e == 't') out.push_back('\t');
                else if (e == 'r') out.push_back('\r');
                else out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    };
    auto skip_json_value = [&](size_t& p) -> void {
        skip_ws(p);
        if (p >= text.size()) return;
        if (text[p] == '"') {
            std::string dummy;
            (void)parse_json_string(p, dummy);
        } else if (text[p] == '{') {
            int depth = 0;
            bool in_str = false;
            while (p < text.size()) {
                char c = text[p++];
                if (c == '"' && (p < 2 || text[p - 2] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '{') ++depth;
                    else if (c == '}' && --depth == 0) break;
                }
            }
        } else if (text[p] == '[') {
            int depth = 0;
            bool in_str = false;
            while (p < text.size()) {
                char c = text[p++];
                if (c == '"' && (p < 2 || text[p - 2] != '\\')) in_str = !in_str;
                else if (!in_str) {
                    if (c == '[') ++depth;
                    else if (c == ']' && --depth == 0) break;
                }
            }
        } else {
            while (p < text.size() && text[p] != ',' && text[p] != '}' && text[p] != ']' &&
                   !std::isspace(static_cast<unsigned char>(text[p]))) {
                ++p;
            }
        }
    };
    auto parse_opt_str = [&](size_t& p, std::string& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            dst.clear();
            return true;
        }
        return parse_json_string(p, dst);
    };
    auto parse_number = [&](size_t& p, double& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            return true;
        }
        char* endp = nullptr;
        const double val = std::strtod(text.c_str() + p, &endp);
        if (endp == text.c_str() + p || !std::isfinite(val)) return false;
        p = static_cast<size_t>(endp - text.c_str());
        dst = val;
        return true;
    };
    auto parse_bool = [&](size_t& p, bool& dst) -> bool {
        skip_ws(p);
        if (p < text.size() && text.compare(p, 4, "true") == 0) {
            dst = true;
            p += 4;
            return true;
        }
        if (p < text.size() && text.compare(p, 5, "false") == 0) {
            dst = false;
            p += 5;
            return true;
        }
        if (p < text.size() && text.compare(p, 4, "null") == 0) {
            p += 4;
            return true;
        }
        return false;
    };

    size_t p = 0;
    skip_ws(p);
    if (p >= text.size() || text[p] != '{') {
        std::cerr << "[ECHO IO] Boost manifest must be a JSON object: " << path << "\n";
        return false;
    }
    ++p;
    bool found_legs = false;
    BoostManifestMeta local_meta{};

    while (p < text.size()) {
        skip_ws(p);
        if (p >= text.size() || text[p] == '}') {
            if (p < text.size()) ++p;
            break;
        }
        if (text[p] == ',') { ++p; continue; }

        std::string top_key;
        if (!parse_json_string(p, top_key)) return false;
        skip_ws(p);
        if (p >= text.size() || text[p] != ':') return false;
        ++p;
        skip_ws(p);

        if (top_key == "rapid_refresh_final_hour") {
            if (!parse_bool(p, local_meta.rapid_refresh_final_hour)) return false;
        } else if (top_key == "ecmwf_ens_nc" || top_key == "ecmwf_ens_path") {
            std::string ens_p;
            if (!parse_opt_str(p, ens_p)) return false;
            if (!ens_p.empty() || local_meta.ecmwf_ens_path.empty()) {
                local_meta.ecmwf_ens_path = std::move(ens_p);
            }
        } else if (top_key == "ecmwf_ens_members") {
            double v = 0.0;
            if (!parse_number(p, v)) return false;
            local_meta.ecmwf_ens_members = static_cast<int>(std::llround(v));
        } else if (top_key == "ecmwf_ens_stride") {
            double v = 0.0;
            if (!parse_number(p, v)) return false;
            local_meta.ecmwf_ens_stride = static_cast<int>(std::llround(v));
        } else if (top_key == "legs") {
            found_legs = true;
            if (p >= text.size() || text[p] != '[') return false;
            ++p;
            while (p < text.size()) {
                skip_ws(p);
                if (p >= text.size() || text[p] == ']') {
                    if (p < text.size()) ++p;
                    break;
                }
                if (text[p] == ',') { ++p; continue; }
                if (text[p] != '{') return false;
                ++p;

                BoostLegConfig leg;
                while (p < text.size()) {
                    skip_ws(p);
                    if (p >= text.size() || text[p] == '}') {
                        if (p < text.size()) ++p;
                        break;
                    }
                    if (text[p] == ',') { ++p; continue; }

                    std::string key;
                    if (!parse_json_string(p, key)) return false;
                    skip_ws(p);
                    if (p >= text.size() || text[p] != ':') return false;
                    ++p;
                    skip_ws(p);

                    if (key == "duration_min") {
                        if (!parse_number(p, leg.duration_min)) return false;
                    } else if (key == "lh_iau_minutes") {
                        if (!parse_number(p, leg.lh_iau_minutes)) return false;
                    } else if (key == "obs_csv") {
                        if (!parse_opt_str(p, leg.obs_csv)) return false;
                    } else if (key == "mrms_goes") {
                        if (!parse_opt_str(p, leg.mrms_goes)) return false;
                    } else if (key == "fused_radar") {
                        if (!parse_opt_str(p, leg.fused_radar)) return false;
                    } else if (key == "lh_iau_radar") {
                        if (!parse_opt_str(p, leg.lh_iau_radar)) return false;
                    } else if (key == "lh_iau_radar_end") {
                        if (!parse_opt_str(p, leg.lh_iau_radar_end)) return false;
                    } else if (key == "ecmwf_ens_nc" || key == "ecmwf_ens_path") {
                        if (!parse_opt_str(p, leg.ecmwf_ens_path)) return false;
                    } else if (key == "rapid_refresh") {
                        if (!parse_bool(p, leg.rapid_refresh)) return false;
                    } else if (key == "lh_iau_radar_waypoints") {
                        leg.lh_iau_radar_waypoints.clear();
                        if (p < text.size() && text.compare(p, 4, "null") == 0) {
                            p += 4;
                        } else if (p < text.size() && text[p] == '[') {
                            ++p;
                            while (p < text.size()) {
                                skip_ws(p);
                                if (p >= text.size() || text[p] == ']') {
                                    if (p < text.size()) ++p;
                                    break;
                                }
                                if (text[p] == ',') { ++p; continue; }
                                if (text[p] == '"') {
                                    BoostLegConfig::RadarWaypoint wp;
                                    wp.time_min = -1.0;
                                    if (!parse_json_string(p, wp.path)) return false;
                                    if (!wp.path.empty()) leg.lh_iau_radar_waypoints.push_back(std::move(wp));
                                } else if (text[p] == '{') {
                                    ++p;
                                    BoostLegConfig::RadarWaypoint wp;
                                    while (p < text.size()) {
                                        skip_ws(p);
                                        if (p >= text.size() || text[p] == '}') {
                                            if (p < text.size()) ++p;
                                            break;
                                        }
                                        if (text[p] == ',') { ++p; continue; }
                                        std::string wkey;
                                        if (!parse_json_string(p, wkey)) return false;
                                        skip_ws(p);
                                        if (p >= text.size() || text[p] != ':') return false;
                                        ++p;
                                        skip_ws(p);
                                        if (wkey == "time_min") {
                                            if (!parse_number(p, wp.time_min)) return false;
                                        } else if (wkey == "path") {
                                            if (!parse_opt_str(p, wp.path)) return false;
                                        } else {
                                            skip_json_value(p);
                                        }
                                    }
                                    if (!wp.path.empty()) leg.lh_iau_radar_waypoints.push_back(std::move(wp));
                                } else {
                                    return false;
                                }
                            }
                        } else {
                            return false;
                        }
                    } else if (key == "use_fgat") {
                        if (!parse_bool(p, leg.use_fgat)) return false;
                    } else {
                        skip_json_value(p);
                    }
                }
                if (leg.duration_min < 0.0) leg.duration_min = 0.0;
                legs_out.push_back(std::move(leg));
            }
        } else {
            skip_json_value(p);
        }
    }

    if (!found_legs) {
        std::cerr << "[ECHO IO] Boost manifest missing \"legs\" array: " << path << "\n";
        return false;
    }
    if (meta_out != nullptr) *meta_out = std::move(local_meta);
    return !legs_out.empty();
}

void advance_case_metadata_time(CaseMetadata& meta, double delta_s) {
    if (!std::isfinite(delta_s) || std::abs(delta_s) < 1.0e-9) return;
    double total_hr = meta.utc_hour + delta_s / 3600.0;
    const double day_shift = std::floor(total_hr / 24.0);
    meta.utc_hour = total_hr - 24.0 * day_shift;
    meta.day_of_year += day_shift;
    while (meta.day_of_year > 365.0) meta.day_of_year -= 365.0;
    while (meta.day_of_year < 1.0) meta.day_of_year += 365.0;

    // Best-effort update of ISO-8601 valid_time_utc (YYYY-MM-DDTHH:MM:SSZ)
    int yr = 0, mo = 0, dy = 0, hh = 0, mm = 0, ss = 0;
    if (std::sscanf(meta.valid_time_utc.c_str(), "%d-%d-%dT%d:%d:%d",
                    &yr, &mo, &dy, &hh, &mm, &ss) == 6) {
        auto is_leap = [](int y) { return (y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)); };
        auto dim = [&](int y, int m) -> int {
            static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
            if (m < 1 || m > 12) return 30;
            return (m == 2 && is_leap(y)) ? 29 : kDays[m - 1];
        };
        int64_t sec_day = static_cast<int64_t>(hh) * 3600 + static_cast<int64_t>(mm) * 60 + ss +
                          static_cast<int64_t>(std::llround(delta_s));
        while (sec_day >= 86400) {
            sec_day -= 86400;
            ++dy;
            if (dy > dim(yr, mo)) {
                dy = 1;
                if (++mo > 12) { mo = 1; ++yr; }
            }
        }
        while (sec_day < 0) {
            sec_day += 86400;
            if (--dy < 1) {
                if (--mo < 1) { mo = 12; --yr; }
                dy = dim(yr, mo);
            }
        }
        hh = static_cast<int>(sec_day / 3600);
        mm = static_cast<int>((sec_day % 3600) / 60);
        ss = static_cast<int>(sec_day % 60);
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", yr, mo, dy, hh, mm, ss);
        meta.valid_time_utc = buf;
    }
}


}  // namespace echo::io
