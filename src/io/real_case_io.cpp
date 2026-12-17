#include "io/real_case_io.hpp"
#include "dynamics/boundary.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace echo::io {

namespace {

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
    return false;
}

// NVCC forbids defining KOKKOS_LAMBDA inside a host lambda, so keep ensemble-max
// reduction as a free helper function.
void compute_ens_max_2d(const View3D<Real>& f3, Real init_lo, int ne, int ng, int ny, int nx,
                        View2D<Real>& out2) {
    Kokkos::parallel_for(
        "fw.ens_max",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real mx = init_lo;
            for (int e = 0; e < ne; ++e) mx = Kokkos::max(mx, f3(e, j, i));
            out2(j, i) = mx;
        });
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)

struct RawCompactLBC {
    int nz = 0, ny = 0, nx = 0, ny_syn = 0, nx_syn = 0, n_rim = 0;
    double sy = 0.0, sx = 0.0;
    std::vector<float> syn, west, east, south, north;

    bool read(int ncid, int v_syn, int v_west, int v_east, int v_south, int v_north,
              int tidx, int nz_in, int ny_in, int nx_in, int nys, int nxs, int nrim) {
        if (v_syn < 0) return false;
        nz = nz_in; ny = ny_in; nx = nx_in; ny_syn = nys; nx_syn = nxs; n_rim = nrim;
        sy = (ny > 1 && ny_syn > 1) ? static_cast<double>(ny_syn - 1) / static_cast<double>(ny - 1) : 0.0;
        sx = (nx > 1 && nx_syn > 1) ? static_cast<double>(nx_syn - 1) / static_cast<double>(nx - 1) : 0.0;

        auto get4 = [&](int vid, size_t d1, size_t d2, std::vector<float>& buf) -> bool {
            buf.resize(static_cast<size_t>(nz) * d1 * d2);
            size_t st[4] = {static_cast<size_t>(tidx), 0, 0, 0};
            size_t ct[4] = {1, static_cast<size_t>(nz), d1, d2};
            return nc_get_vara_float(ncid, vid, st, ct, buf.data()) == NC_NOERR;
        };
        if (!get4(v_syn, static_cast<size_t>(ny_syn), static_cast<size_t>(nx_syn), syn)) return false;
        if (n_rim > 0) {
            if (v_west >= 0 && !get4(v_west, static_cast<size_t>(ny), static_cast<size_t>(n_rim), west)) return false;
            if (v_east >= 0 && !get4(v_east, static_cast<size_t>(ny), static_cast<size_t>(n_rim), east)) return false;
            if (v_south >= 0 && !get4(v_south, static_cast<size_t>(n_rim), static_cast<size_t>(nx), south)) return false;
            if (v_north >= 0 && !get4(v_north, static_cast<size_t>(n_rim), static_cast<size_t>(nx), north)) return false;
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

bool is_valid_radar_val(float v) {
    return std::isfinite(v) && v > -9000.0f && v < 9000.0f;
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

}  // namespace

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
    bool has_tsoil = false, has_qsoil = false, has_tskin = false, has_t2m = false, has_q2m = false;
    bool has_u10m = false, has_v10m = false, has_thref = false, has_qvref = false;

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
        has_snow  = read_var_float_opt(ncid, "snow_swe", v_snow);
        has_w     = read_var_float_opt(ncid, "w", v_w);
        has_pi    = read_var_float_opt(ncid, "pi_p", v_pi);
        has_psfc  = read_var_float_opt(ncid, "p_sfc", v_psfc);
        has_qc    = read_var_float_opt(ncid, "qc", v_qc);
        has_qr    = read_var_float_opt(ncid, "qr", v_qr);
        has_qi    = read_var_float_opt(ncid, "qi", v_qi);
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
    auto h_lon   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid->lon);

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
                    h_qc(e, k, j, i)  = qc_v;
                    h_qr(e, k, j, i)  = qr_v;
                    h_qi(e, k, j, i)  = qi_v;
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
    copy_sfc2(v_slx,   has_slx,   state->sfc.slope_x);
    copy_sfc2(v_sly,   has_sly,   state->sfc.slope_y);
    copy_sfc2(v_svf,   has_svf,   state->sfc.sky_view);

    auto h_land  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.land_mask);
    auto h_sst   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state->sfc.sst);
    auto h_tsoil = Kokkos::create_mirror_view(state->sfc.t_soil);
    auto h_qsoil = Kokkos::create_mirror_view(state->sfc.q_soil);
    auto h_snow  = Kokkos::create_mirror_view(state->sfc.snow_swe);
    auto h_tskin = Kokkos::create_mirror_view(state->sfc.t_skin);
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
            const bool is_land = (h_land(j, i) > Real(0.5));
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
            // Always initialize missing land skin/soil temperature from true sensible t_air2m (not potential temp!)
            Real tsk_v  = (has_tskin && v_tskin.size() == n2)
                              ? static_cast<Real>(v_tskin[id2])
                              : (is_land ? t_air2m : h_sst(j, i));
            Real tice_v = std::min(Real(273.15), t_air2m);

            for (int e = 0; e < ne; ++e) {
                h_t2m(e, j, i)  = t2_val;
                h_q2m(e, j, i)  = std::max(Real(0.0), q2_val);
                h_u10m(e, j, i) = u10_v;
                h_v10m(e, j, i) = v10_v;
                h_snow(e, j, i) = snow_v;
                h_tskin(e, j, i) = tsk_v;
                h_tice(e, j, i)  = tice_v;
                for (int s = 0; s < SurfaceState::N_SOIL; ++s) {
                    size_t sid = (static_cast<size_t>(s) * ny + j0) * nx + i0;
                    Real ts_val = (has_tsoil && v_tsoil.size() == nsoil2)
                                      ? static_cast<Real>(v_tsoil[sid])
                                      : tsk_v;
                    // Over snowpack, top thermal slab (s==0) represents the cold snow-air skin interface
                    // (capped at 273.15 K), not insulated ~0 C sub-snow soil underneath!
                    if (s == 0 && is_land && snow_v > Real(1.0)) {
                        Real f_sn = std::min(Real(1.0), snow_v / Real(25.0));
                        Real t_snow_top = std::min(Real(273.15), std::min(tsk_v, t2_val));
                        ts_val = (Real(1.0) - f_sn) * ts_val + f_sn * t_snow_top;
                        h_tskin(e, j, i) = ts_val;
                    }
                    h_tsoil(e, s, j, i) = ts_val;
                    h_qsoil(e, s, j, i) = (has_qsoil && v_qsoil.size() == nsoil2)
                                              ? static_cast<Real>(v_qsoil[sid])
                                              : Real(0.28);
                }
            }
        }
    }
    Kokkos::deep_copy(state->sfc.t_soil, h_tsoil);
    Kokkos::deep_copy(state->sfc.q_soil, h_qsoil);
    Kokkos::deep_copy(state->sfc.snow_swe, h_snow);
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
            if (h_land(j, i) > Real(0.5)) {
                double f_sn = std::min(1.0, static_cast<double>(h_snow(0, j, i)) / 25.0);
                double z0_sn = std::max(0.005, 0.55 * z0_base);
                z0_eff = (1.0 - f_sn) * z0_base + f_sn * z0_sn;
            }
            z0_eff = std::max(1.0e-4, std::min(0.25 * z_agl, z0_eff));
            double z10 = std::max(2.0 * z0_eff, 10.0);
            double sc = std::log(std::max(12.0, z_agl) / z0_eff) / std::max(0.5, std::log(z10 / z0_eff));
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

    int vu = -1, vv = -1, vw = -1, vth = -1, vqv = -1, vpi = -1;
    int vht = -1, vlm = -1, vsst = -1, vice = -1, vt2 = -1, vq2 = -1, vu10 = -1, vv10 = -1;
    chk(nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu));
    chk(nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv));
    chk(nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw));
    chk(nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth));
    chk(nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv));
    chk(nc_def_var(ncid, "pi_p", NC_FLOAT, 3, d3, &vpi));
    chk(nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht));
    chk(nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm));
    chk(nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst));
    chk(nc_def_var(ncid, "ice_frac", NC_FLOAT, 2, d2, &vice));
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
    put2(vsst, [&](int j, int i) { return h_sst(j, i); });
    put2(vice, [&](int j, int i) { return h_ice(j, i); });
    put2(vt2,  [&](int j, int i) { return h_t2(member, j, i); });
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
// Time-Varying Davies LBC Streamer (echo_lbc.nc)
// ============================================================================
LBCStreamer::~LBCStreamer() { close(); }

void LBCStreamer::close() {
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

bool LBCStreamer::open(const std::string& path, const Grid& grid) {
    close();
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
        if (!lookup_compact("u", cv_u_, true) ||
            !lookup_compact("v", cv_v_, true) ||
            !lookup_compact("theta", cv_th_, true) ||
            !lookup_compact("qv", cv_qv_, true)) {
            std::cerr << "[ECHO IO] Compact LBC missing (u, v, theta, qv) compact vars in " << path << "\n";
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

    const int rim_w = cfg_.ng + std::max(is_compact_ ? n_rim_ : 0, 16);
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
    return true;
#else
    (void)path; (void)grid;
    return false;
#endif
}

bool LBCStreamer::read_time_slice(int tidx, int slot, const ReferenceState& ref) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (cached_idx_[slot] == tidx) return true;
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
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_) ||
            !cv.read(ncid_, cv_v_.syn, cv_v_.west, cv_v_.east, cv_v_.south, cv_v_.north,
                     tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_) ||
            !cth.read(ncid_, cv_th_.syn, cv_th_.west, cv_th_.east, cv_th_.south, cv_th_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_) ||
            !cqv.read(ncid_, cv_qv_.syn, cv_qv_.west, cv_qv_.east, cv_qv_.south, cv_qv_.north,
                      tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_)) {
            return false;
        }
        if (cv_pi_.syn >= 0) {
            has_pi = cpi.read(ncid_, cv_pi_.syn, cv_pi_.west, cv_pi_.east, cv_pi_.south, cv_pi_.north,
                              tidx, nz, ny, nx, ny_syn_, nx_syn_, n_rim_);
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
        if (v_pi_ >= 0) {
            spi.resize(n3);
            has_pi = (nc_get_vara_float(ncid_, v_pi_, start, count, spi.data()) == NC_NOERR);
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

    auto h_thb = ref.host_theta_bar();

    auto fill_compact = [&](CompactLBCField& dst, auto&& eval_fn) {
        const int fny = dst.ny, fnx = dst.nx;
        const int nrx = dst.n_rim_x, nry = dst.n_rim_y;
        if (nrx > 0) {
            auto hw = Kokkos::create_mirror_view(dst.west);
            auto he = Kokkos::create_mirror_view(dst.east);
            for (int k = 0; k < nz; ++k)
                for (int j = 0; j < fny; ++j)
                    for (int r = 0; r < nrx; ++r) {
                        hw(k, j, r) = eval_fn(k, j, r);
                        he(k, j, r) = eval_fn(k, j, fnx - nrx + r);
                    }
            Kokkos::deep_copy(dst.west, hw);
            Kokkos::deep_copy(dst.east, he);
        }
        if (nry > 0) {
            auto hs = Kokkos::create_mirror_view(dst.south);
            auto hn = Kokkos::create_mirror_view(dst.north);
            for (int k = 0; k < nz; ++k)
                for (int r = 0; r < nry; ++r)
                    for (int i = 0; i < fnx; ++i) {
                        hs(k, r, i) = eval_fn(k, r, i);
                        hn(k, r, i) = eval_fn(k, fny - nry + r, i);
                    }
            Kokkos::deep_copy(dst.south, hs);
            Kokkos::deep_copy(dst.north, hn);
        }
        auto hsyn = Kokkos::create_mirror_view(dst.syn);
        for (int k = 0; k < nz; ++k)
            for (int js = 0; js < dst.ny_syn; ++js) {
                const int j = (dst.ny_syn > 1)
                                  ? std::min(fny - 1, ng + static_cast<int>((static_cast<int64_t>(js) * (ny - 1) + (dst.ny_syn - 1) / 2) / (dst.ny_syn - 1)))
                                  : ng;
                for (int is = 0; is < dst.nx_syn; ++is) {
                    const int i = (dst.nx_syn > 1)
                                      ? std::min(fnx - 1, ng + static_cast<int>((static_cast<int64_t>(is) * (nx - 1) + (dst.nx_syn - 1) / 2) / (dst.nx_syn - 1)))
                                      : ng;
                    hsyn(k, js, is) = eval_fn(k, j, i);
                }
            }
        Kokkos::deep_copy(dst.syn, hsyn);
    };

    fill_compact(u_buf_[slot], [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng, i - ng - 1, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(u0) + static_cast<Real>(u1));
    });
    fill_compact(v_buf_[slot], [&](int k, int j, int i) -> Real {
        float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
        eval_uv(k, j - ng - 1, i - ng, u0, v0);
        eval_uv(k, j - ng, i - ng, u1, v1);
        return Real(0.5) * (static_cast<Real>(v0) + static_cast<Real>(v1));
    });
    fill_compact(thp_buf_[slot], [&](int k, int j, int i) -> Real {
        float th = is_compact_ ? cth.sample(k, j - ng, i - ng) : sth[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(th) - h_thb(k, j, i);
    });
    fill_compact(pip_buf_[slot], [&](int k, int j, int i) -> Real {
        if (!has_pi) return Real(0.0);
        float p = is_compact_ ? cpi.sample(k, j - ng, i - ng) : spi[idx3(k, j - ng, i - ng)];
        return static_cast<Real>(p);
    });
    fill_compact(qv_buf_[slot], [&](int k, int j, int i) -> Real {
        float q = is_compact_ ? cqv.sample(k, j - ng, i - ng) : sqv[idx3(k, j - ng, i - ng)];
        return std::max(Real(0.0), static_cast<Real>(q));
    });

    cached_idx_[slot] = tidx;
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

    if (!read_time_slice(i0, 0, ref)) return false;
    if (!read_time_slice(i1, 1, ref)) return false;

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
            ob.z_m = static_cast<Real>(std::max(0.0, z_m));
            ob.value = static_cast<Real>(val);
            ob.error_std = static_cast<Real>(std::max(1.0e-5, err));
            ob.land_mask = static_cast<Real>(std::max(0.0, std::min(1.0, lmk)));
            ob.type = otype;
            if (cols.size() >= 10 && !cols[9].empty()) {
                ob.time_s = static_cast<Real>(std::stod(cols[9]));
            }
            parsed.push_back(ParsedObs{cols[0], lon, ob, false});
        } catch (...) {
            continue;
        }
    }

    // Rotate paired Earth-relative (U10m, V10m) and (U3D, V3D) observations onto LCC grid axes
    int unpaired_wind_skipped = 0;
    const int u10_t = static_cast<int>(da::ObsType::U10m);
    const int v10_t = static_cast<int>(da::ObsType::V10m);
    const int u3d_t = static_cast<int>(da::ObsType::U3D);
    const int v3d_t = static_cast<int>(da::ObsType::V3D);
    if (grid.cfg.enable_map_factors) {
        for (size_t a = 0; a < parsed.size(); ++a) {
            if (parsed[a].rotated) continue;
            int ta = parsed[a].ob.type;
            if (ta != u10_t && ta != u3d_t) continue;
            int match_t = (ta == u10_t) ? v10_t : v3d_t;
            for (size_t b = 0; b < parsed.size(); ++b) {
                if (b == a || parsed[b].rotated || parsed[b].ob.type != match_t) continue;
                if (parsed[b].station == parsed[a].station &&
                    std::abs(parsed[b].ob.z_m - parsed[a].ob.z_m) < 1.0e-2f &&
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
            if (tp == u10_t || tp == v10_t || tp == u3d_t || tp == v3d_t) {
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
// Single-GPU (n_ens == 1) Host-CPU Barnes/OI Surface + AMDAR/RAOB Assimilation
// ============================================================================
int apply_surface_obs_oi(const Grid& grid,
                         const ReferenceState& ref,
                         const std::vector<da::Observation>& obs,
                         State& state) {
    if (obs.empty()) return 0;
    const auto t0 = std::chrono::steady_clock::now();

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ne = grid.cfg.n_ens;
    const double dx = grid.cfg.dx;
    const double dy = grid.cfg.dy;

    constexpr double kWeight      = 0.65;
    constexpr double kLhSfcPass1  = 80000.0;   // H4 Pass 1: 80 km synoptic Barnes radius
    constexpr double kWgtSfcPass1 = 0.45;
    constexpr double kLhSfcPass2  = 20000.0;   // H4 Pass 2: 20 km mesoscale residual Barnes radius
    constexpr double kWgtSfcPass2 = 0.364;     // Single-station gain 1-(1-0.45)*(1-0.364)=0.6502
    constexpr double kLhUa        = 120000.0;  // 120 km horizontal radius for AMDAR/RAOB
    constexpr double kDhScale     = 400.0;     // 400 m elevation-barrier penalty scale
    constexpr double kZpblScale   = 800.0;     // 800 m PBL vertical decay scale
    constexpr double kZuaScale    = 1500.0;    // 1500 m vertical correlation for AMDAR/RAOB

    auto h_topo  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_lm    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_z0l   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.z0_land);
    auto h_zs    = grid.host_z_s();
    auto h_zw    = grid.host_z_w();
    auto h_thbar = ref.host_theta_bar();
    auto h_pibar = ref.host_pi_bar();

    auto h_t2m   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
    auto h_q2m   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.q2m);
    auto h_u10m  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.u10m);
    auto h_v10m  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.v10m);
    auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
    auto h_tsoil = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_soil);
    auto h_snow  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.snow_swe);

    auto h_thp   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_pip   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.pi_p);
    auto h_qv    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_u     = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
    auto h_v     = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);

    // Track columns whose thermodynamic profile changed for exact hydrostatic pi_p rebalance
    std::vector<uint8_t> col_thermo_mod(static_cast<size_t>(ny) * nx, 0);
    // Snapshot pre-OI column theta_v only on demand; store compact pre-OI (thp, qv) delta via incremental pi_p
    // by saving pre-OI (thp, qv) on modified columns or applying exact incremental hydrostatic balance per pass.
    auto h_thp_pre = Kokkos::create_mirror_view(state.theta_p);
    auto h_qv_pre  = Kokkos::create_mirror_view(state.qv);
    Kokkos::deep_copy(h_thp_pre, h_thp);
    Kokkos::deep_copy(h_qv_pre, h_qv);

    struct SfcItem {
        int i0, j0, vidx;  // vidx: 0=T2m, 1=Q2m, 2=U10m, 3=V10m
        float h_m, lm, innov;
    };
    struct UaItem {
        int i0, j0, vidx;  // vidx: 0=Theta, 1=Qv, 2=U, 3=V
        float z_msl, h_m, innov;
    };
    const float z_sponge_cap = std::min(22000.0f, static_cast<float>(0.72 * grid.cfg.z_top));
    std::vector<SfcItem> sfc_items;
    std::vector<UaItem>  ua_items;
    sfc_items.reserve(obs.size());

    int n_t = 0, n_q = 0, n_uv = 0, n_rej = 0;
    double sum_dt2 = 0.0, sum_duv2 = 0.0;
    int cnt_dt = 0, cnt_duv = 0;

    for (const auto& o : obs) {
        int i0 = static_cast<int>(std::floor(static_cast<double>(o.x_m) / dx));
        int j0 = static_cast<int>(std::floor(static_cast<double>(o.y_m) / dy));
        if (i0 < 0 || i0 >= nx || j0 < 0 || j0 >= ny) continue;
        const int gj = j0 + ng;
        const int gi = i0 + ng;
        const float hm = static_cast<float>(h_topo(gj, gi));
        const auto tp = static_cast<da::ObsType>(o.type);

        if (tp == da::ObsType::T2m || tp == da::ObsType::Q2m ||
            tp == da::ObsType::U10m || tp == da::ObsType::V10m) {
            // Mask-aware +-2 cell coastal snap so land stations never sample water background (or buoys land)
            int i_s = i0, j_s = j0;
            const float o_lm = static_cast<float>(o.land_mask);
            if (std::abs(static_cast<float>(h_lm(gj, gi)) - o_lm) > 0.5f) {
                int best_d2 = 999;
                bool found = false;
                for (int dj = -2; dj <= 2; ++dj) {
                    const int jj = j0 + dj;
                    if (jj < 0 || jj >= ny) continue;
                    for (int di = -2; di <= 2; ++di) {
                        const int ii = i0 + di;
                        if (ii < 0 || ii >= nx) continue;
                        if (std::abs(static_cast<float>(h_lm(jj + ng, ii + ng)) - o_lm) <= 0.5f) {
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
                if (!found) { ++n_rej; continue; }
            }
            const int gj_s = j_s + ng;
            const int gi_s = i_s + ng;
            const float hm_s = static_cast<float>(h_topo(gj_s, gi_s));

            float bg = 0.0f, max_d = 0.0f;
            int vidx = 0;
            if (tp == da::ObsType::T2m)       { bg = static_cast<float>(h_t2m(0, gj_s, gi_s));  max_d = 8.0f;   vidx = 0; }
            else if (tp == da::ObsType::Q2m)  { bg = static_cast<float>(h_q2m(0, gj_s, gi_s));  max_d = 0.004f; vidx = 1; }
            else if (tp == da::ObsType::U10m) { bg = static_cast<float>(h_u10m(0, gj_s, gi_s)); max_d = 12.0f;  vidx = 2; }
            else                              { bg = static_cast<float>(h_v10m(0, gj_s, gi_s)); max_d = 12.0f;  vidx = 3; }
            float d = static_cast<float>(o.value) - bg;
            if (!std::isfinite(d) || std::abs(d) > max_d) { ++n_rej; continue; }
            sfc_items.push_back({i_s, j_s, vidx, hm_s, o_lm, d});
            if (vidx == 0) { ++n_t; sum_dt2 += static_cast<double>(d) * d; ++cnt_dt; }
            else if (vidx == 1) { ++n_q; }
            else { ++n_uv; sum_duv2 += static_cast<double>(d) * d; ++cnt_duv; }
        } else if (tp == da::ObsType::T3D || tp == da::ObsType::Theta3D ||
                   tp == da::ObsType::Qv3D || tp == da::ObsType::U3D || tp == da::ObsType::V3D) {
            // RAOB & AMDAR o.z_m are geopotential/flight-level heights MSL; skip underground & top Rayleigh sponge
            float z_msl = static_cast<float>(o.z_m);
            if (!std::isfinite(z_msl) || z_msl < hm - 100.0f || z_msl > z_sponge_cap) continue;
            int best_k = 0;
            float best_dz = 1.0e9f;
            for (int k = 0; k < nz; ++k) {
                float dz = std::abs(static_cast<float>(h_zs(k, gj, gi)) - z_msl);
                if (dz < best_dz) { best_dz = dz; best_k = k; }
            }
            if (best_dz > 1500.0f) continue;
            float pi_bg = std::max(0.05f, static_cast<float>(h_pibar(best_k, gj, gi) + h_pip(0, best_k, gj, gi)));
            float d = 0.0f, max_d = 0.0f;
            int vidx = 0;
            if (tp == da::ObsType::T3D) {
                float T_bg = static_cast<float>(h_thbar(best_k, gj, gi) + h_thp(0, best_k, gj, gi)) * pi_bg;
                float dT = static_cast<float>(o.value) - T_bg;
                if (!std::isfinite(dT) || std::abs(dT) > 8.0f) { ++n_rej; continue; }
                d = dT / pi_bg; max_d = 100.0f; vidx = 0;
                sum_dt2 += static_cast<double>(dT) * dT; ++cnt_dt;
            } else if (tp == da::ObsType::Theta3D) {
                float th_bg = static_cast<float>(h_thbar(best_k, gj, gi) + h_thp(0, best_k, gj, gi));
                d = static_cast<float>(o.value) - th_bg; max_d = 10.0f; vidx = 0;
            } else if (tp == da::ObsType::Qv3D) {
                d = static_cast<float>(o.value) - static_cast<float>(h_qv(0, best_k, gj, gi));
                max_d = 0.004f; vidx = 1;
            } else if (tp == da::ObsType::U3D) {
                float u_bg = 0.5f * static_cast<float>(h_u(0, best_k, gj, gi) + h_u(0, best_k, gj, gi + 1));
                d = static_cast<float>(o.value) - u_bg; max_d = 12.0f; vidx = 2;
            } else {
                float v_bg = 0.5f * static_cast<float>(h_v(0, best_k, gj, gi) + h_v(0, best_k, gj + 1, gi));
                d = static_cast<float>(o.value) - v_bg; max_d = 12.0f; vidx = 3;
            }
            if (!std::isfinite(d) || std::abs(d) > max_d) { ++n_rej; continue; }
            ua_items.push_back({i0, j0, vidx, z_msl, hm, d});
            if (vidx == 0) { ++n_t; }
            else if (vidx == 1) { ++n_q; }
            else { ++n_uv; sum_duv2 += static_cast<double>(d) * d; ++cnt_duv; }
        }
    }

    const int n_used = static_cast<int>(sfc_items.size() + ua_items.size());
    if (n_used == 0) return 0;

    const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    std::vector<float> num[4], den[4], wmax[4];
    for (int v = 0; v < 4; ++v) {
        num[v].assign(n2, 0.0f);
        den[v].assign(n2, 0.0f);
        wmax[v].assign(n2, 0.0f);
    }

    // 1. H4 2-Pass Surface Barnes/OI scatter-add (80 km synoptic + 20 km mesoscale residual)
    //    with elevation-barrier & land/water masking
    if (!sfc_items.empty()) {
        const float inv_dh2 = static_cast<float>(1.0 / (kDhScale * kDhScale));
        const float dx_f = static_cast<float>(dx);
        const float dy_f = static_cast<float>(dy);
        const float max_inc[4] = {6.0f, 0.003f, 10.0f, 10.0f};

        // Pass 1: Synoptic scale (80 km, w1 = 0.45)
        {
            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass1 * kLhSfcPass1));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass1);
            const float r_cut2  = r_cut * r_cut;
            const int rx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int ry = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));

            for (const auto& it : sfc_items) {
                const int j_lo = std::max(0, it.j0 - ry);
                const int j_hi = std::min(ny - 1, it.j0 + ry);
                const int i_lo = std::max(0, it.i0 - rx);
                const int i_hi = std::min(nx - 1, it.i0 + rx);
                auto& nv = num[it.vidx];
                auto& dv = den[it.vidx];
                auto& wv = wmax[it.vidx];
                for (int j = j_lo; j <= j_hi; ++j) {
                    const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                    const float dy2  = dy_m * dy_m;
                    const int gj = j + ng;
                    const size_t row = static_cast<size_t>(j) * nx;
                    for (int i = i_lo; i <= i_hi; ++i) {
                        const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                        const float r2 = dx_m * dx_m + dy2;
                        if (r2 > r_cut2) continue;
                        const int gi = i + ng;
                        if (std::abs(static_cast<float>(h_lm(gj, gi)) - it.lm) > 0.5f) continue;
                        const float dh = static_cast<float>(h_topo(gj, gi)) - it.h_m;
                        const float arg = r2 * inv_lh2 + (dh * dh) * inv_dh2;
                        if (arg > 12.0f) continue;
                        const float w = std::exp(-arg);
                        const size_t idx = row + i;
                        nv[idx] += w * it.innov;
                        dv[idx] += w;
                        if (w > wv[idx]) wv[idx] = w;
                    }
                }
            }

            // Store Pass-1 synoptic increments in-place in num[v]
            for (int v = 0; v < 4; ++v) {
                for (size_t idx = 0; idx < n2; ++idx) {
                    if (den[v][idx] > 1.0e-6f) {
                        float inc1 = static_cast<float>(kWgtSfcPass1) * wmax[v][idx] * (num[v][idx] / den[v][idx]);
                        num[v][idx] = std::max(-max_inc[v], std::min(max_inc[v], inc1));
                    } else {
                        num[v][idx] = 0.0f;
                    }
                }
            }
        }

        // Pass 2: Mesoscale residual pass (20 km, w2 = 0.364) reusing den[v]/wmax[v] + 1 scratch vector
        {
            std::vector<float> res_innov(sfc_items.size(), 0.0f);
            for (size_t m = 0; m < sfc_items.size(); ++m) {
                const auto& it = sfc_items[m];
                const size_t idx = static_cast<size_t>(it.j0) * nx + it.i0;
                res_innov[m] = it.innov - num[it.vidx][idx];
            }

            const float inv_lh2 = static_cast<float>(1.0 / (kLhSfcPass2 * kLhSfcPass2));
            const float r_cut   = static_cast<float>(2.5 * kLhSfcPass2);
            const float r_cut2  = r_cut * r_cut;
            const int rx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
            const int ry = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));

            std::vector<float> num2(n2, 0.0f);
            for (int v = 0; v < 4; ++v) {
                std::fill(num2.begin(), num2.end(), 0.0f);
                std::fill(den[v].begin(), den[v].end(), 0.0f);
                std::fill(wmax[v].begin(), wmax[v].end(), 0.0f);
                auto& dv = den[v];
                auto& wv = wmax[v];
                bool any_v = false;
                for (size_t m = 0; m < sfc_items.size(); ++m) {
                    const auto& it = sfc_items[m];
                    if (it.vidx != v) continue;
                    any_v = true;
                    const float d_res = res_innov[m];
                    const int j_lo = std::max(0, it.j0 - ry);
                    const int j_hi = std::min(ny - 1, it.j0 + ry);
                    const int i_lo = std::max(0, it.i0 - rx);
                    const int i_hi = std::min(nx - 1, it.i0 + rx);
                    for (int j = j_lo; j <= j_hi; ++j) {
                        const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                        const float dy2  = dy_m * dy_m;
                        const int gj = j + ng;
                        const size_t row = static_cast<size_t>(j) * nx;
                        for (int i = i_lo; i <= i_hi; ++i) {
                            const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                            const float r2 = dx_m * dx_m + dy2;
                            if (r2 > r_cut2) continue;
                            const int gi = i + ng;
                            if (std::abs(static_cast<float>(h_lm(gj, gi)) - it.lm) > 0.5f) continue;
                            const float dh = static_cast<float>(h_topo(gj, gi)) - it.h_m;
                            const float arg = r2 * inv_lh2 + (dh * dh) * inv_dh2;
                            if (arg > 12.0f) continue;
                            const float w = std::exp(-arg);
                            const size_t idx = row + i;
                            num2[idx] += w * d_res;
                            dv[idx] += w;
                            if (w > wv[idx]) wv[idx] = w;
                        }
                    }
                }
                if (!any_v) continue;
                for (size_t idx = 0; idx < n2; ++idx) {
                    if (dv[idx] > 1.0e-6f) {
                        const float inc2 = static_cast<float>(kWgtSfcPass2) * wv[idx] * (num2[idx] / dv[idx]);
                        const float tot  = num[v][idx] + inc2;
                        num[v][idx] = std::max(-max_inc[v], std::min(max_inc[v], tot));
                    }
                }
            }
        }

        // Stability-scaled vertical PBL decay (250 m in shallow winter snow inversions vs 800 m in mixed BLs)
        // + MOST log-law wind scaling (10 m -> z_agl) so surface increments match k=0..2 physics!
        auto compute_zpbl_eff = [&](int gj, int gi) -> float {
            const float z_sfc = static_cast<float>(h_zw(0, gj, gi));
            const float z0_a  = static_cast<float>(h_zs(0, gj, gi)) - z_sfc;
            const float th0   = static_cast<float>(h_thbar(0, gj, gi) + h_thp(0, 0, gj, gi));
            int k_top = std::min(nz - 1, 1);
            for (int k = 1; k < nz; ++k) {
                k_top = k;
                if (static_cast<float>(h_zs(k, gj, gi)) - z_sfc >= 400.0f) break;
            }
            const float dz_inv = std::max(50.0f, (static_cast<float>(h_zs(k_top, gj, gi)) - z_sfc) - z0_a);
            const float dth_dz = (static_cast<float>(h_thbar(k_top, gj, gi) + h_thp(0, k_top, gj, gi)) - th0) / dz_inv;
            // Smoothly tighten 800 m (dth/dz <= 2 K/km) -> 250 m (dth/dz >= 6 K/km)
            const float s_frac = std::max(0.0f, std::min(1.0f, (dth_dz - 0.002f) / 0.004f));
            return static_cast<float>(kZpblScale) * (1.0f - s_frac) + 250.0f * s_frac;
        };

        auto most_wind_scale = [&](int gj, int gi, float z_agl) -> float {
            if (z_agl <= 10.5f || z_agl >= 150.0f) return 1.0f;
            const float z0_e = (h_lm(gj, gi) > Real(0.5))
                                   ? std::max(0.005f, std::min(1.5f, static_cast<float>(h_z0l(gj, gi))))
                                   : 0.0005f;
            const float z_ref = std::min(z_agl, 60.0f);
            const float ratio = std::log(std::max(2.0f * z0_e, z_ref) / z0_e) /
                                std::max(0.5f, std::log(std::max(2.0f * z0_e, 10.0f) / z0_e));
            const float sc = std::max(1.0f, std::min(1.45f, ratio));
            // Blend smoothly back to 1.0 between 60 m and 150 m AGL
            const float blend = std::max(0.0f, std::min(1.0f, (150.0f - z_agl) / 90.0f));
            return 1.0f + blend * (sc - 1.0f);
        };

        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            const size_t row = static_cast<size_t>(j) * nx;
            for (int i = 0; i < nx; ++i) {
                const int gi = i + ng;
                const size_t idx = row + i;
                const float dT = num[0][idx];
                const float dQ = num[1][idx];
                const float dU = num[2][idx];
                const float dV = num[3][idx];
                if (std::abs(dT) < 1e-7f && std::abs(dQ) < 1e-9f &&
                    std::abs(dU) < 1e-7f && std::abs(dV) < 1e-7f) continue;

                const bool is_land = (h_lm(gj, gi) > Real(0.5));
                for (int e = 0; e < ne; ++e) {
                    if (dT != 0.0f) {
                        h_t2m(e, gj, gi) += static_cast<Real>(dT);
                        if (is_land) {
                            const Real t_cap = (h_snow(e, gj, gi) > Real(5.0)) ? static_cast<Real>(phys::T0) : Real(340.0);
                            h_tskin(e, gj, gi) = std::max(
                                Real(200.0), std::min(t_cap, h_tskin(e, gj, gi) + static_cast<Real>(0.8f * dT)));
                            h_tsoil(e, 0, gj, gi) = std::max(
                                Real(200.0), std::min(t_cap, h_tsoil(e, 0, gj, gi) + static_cast<Real>(0.8f * dT)));
                        }
                    }
                    if (dQ != 0.0f) {
                        h_q2m(e, gj, gi) = std::max(Real(0.0), h_q2m(e, gj, gi) + static_cast<Real>(dQ));
                    }
                    if (dU != 0.0f) h_u10m(e, gj, gi) += static_cast<Real>(dU);
                    if (dV != 0.0f) h_v10m(e, gj, gi) += static_cast<Real>(dV);
                }

                if (dT != 0.0f || dQ != 0.0f) {
                    col_thermo_mod[idx] = 1;
                    const float z_sfc = static_cast<float>(h_zw(0, gj, gi));
                    const float z_pbl = compute_zpbl_eff(gj, gi);
                    const float inv_z2 = 1.0f / (z_pbl * z_pbl);
                    const float z_cut  = 3.0f * z_pbl;
                    for (int k = 0; k < nz; ++k) {
                        const float z_agl = std::max(0.0f, static_cast<float>(h_zs(k, gj, gi)) - z_sfc);
                        if (z_agl > z_cut) break;
                        const float wz = std::exp(-(z_agl * z_agl) * inv_z2);
                        const float pi_k = std::max(0.2f, static_cast<float>(h_pibar(k, gj, gi)));
                        const Real dth = static_cast<Real>(wz * (dT / pi_k));
                        const Real dqv = static_cast<Real>(wz * dQ);
                        for (int e = 0; e < ne; ++e) {
                            if (dT != 0.0f) h_thp(e, k, gj, gi) += dth;
                            if (dQ != 0.0f) h_qv(e, k, gj, gi) = std::max(Real(0.0), h_qv(e, k, gj, gi) + dqv);
                        }
                    }
                }
            }
        }

        // Apply surface wind increments smoothly onto staggered u/v faces across PBL with MOST log-law scaling
        for (int j = 0; j < ny; ++j) {
            const int gj = j + ng;
            const size_t row = static_cast<size_t>(j) * nx;
            for (int i = 0; i <= nx; ++i) {
                const int il = std::max(0, i - 1);
                const int ir = std::min(nx - 1, i);
                const float dU = 0.5f * (num[2][row + il] + num[2][row + ir]);
                if (std::abs(dU) < 1e-7f) continue;
                const int gi = i + ng;
                const int gic = std::min(ng + nx - 1, std::max(ng, gi));
                const float z_sfc = static_cast<float>(h_zw(0, gj, gic));
                const float z_pbl = compute_zpbl_eff(gj, gic);
                const float inv_z2 = 1.0f / (z_pbl * z_pbl);
                const float z_cut  = 3.0f * z_pbl;
                for (int k = 0; k < nz; ++k) {
                    const float z_agl = std::max(0.0f, static_cast<float>(h_zs(k, gj, gic)) - z_sfc);
                    if (z_agl > z_cut) break;
                    const float sc = most_wind_scale(gj, gic, z_agl);
                    const Real du_k = static_cast<Real>(std::exp(-(z_agl * z_agl) * inv_z2) * sc * dU);
                    for (int e = 0; e < ne; ++e) h_u(e, k, gj, gi) += du_k;
                }
            }
        }
        for (int j = 0; j <= ny; ++j) {
            const int jb = std::max(0, j - 1);
            const int jt = std::min(ny - 1, j);
            const int gj = j + ng;
            const int gjc = std::min(ng + ny - 1, std::max(ng, gj));
            for (int i = 0; i < nx; ++i) {
                const float dV = 0.5f * (num[3][static_cast<size_t>(jb) * nx + i] +
                                         num[3][static_cast<size_t>(jt) * nx + i]);
                if (std::abs(dV) < 1e-7f) continue;
                const int gi = i + ng;
                const float z_sfc = static_cast<float>(h_zw(0, gjc, gi));
                const float z_pbl = compute_zpbl_eff(gjc, gi);
                const float inv_z2 = 1.0f / (z_pbl * z_pbl);
                const float z_cut  = 3.0f * z_pbl;
                for (int k = 0; k < nz; ++k) {
                    const float z_agl = std::max(0.0f, static_cast<float>(h_zs(k, gjc, gi)) - z_sfc);
                    if (z_agl > z_cut) break;
                    const float sc = most_wind_scale(gjc, gi, z_agl);
                    const Real dv_k = static_cast<Real>(std::exp(-(z_agl * z_agl) * inv_z2) * sc * dV);
                    for (int e = 0; e < ne; ++e) h_v(e, k, gj, gi) += dv_k;
                }
            }
        }
    }

    // 2. Upper-air / AMDAR Barnes/OI pass (reuses same 2D buffers level-by-level -> 0 extra RAM)
    if (!ua_items.empty()) {
        const float inv_lh2 = static_cast<float>(1.0 / (kLhUa * kLhUa));
        const float inv_lz2 = static_cast<float>(1.0 / (kZuaScale * kZuaScale));
        const float r_cut   = static_cast<float>(2.5 * kLhUa);
        const float r_cut2  = r_cut * r_cut;
        const int rx = std::max(1, static_cast<int>(std::ceil(r_cut / dx)));
        const int ry = std::max(1, static_cast<int>(std::ceil(r_cut / dy)));
        const float dx_f = static_cast<float>(dx);
        const float dy_f = static_cast<float>(dy);
        const float max_inc[4] = {8.0f, 0.003f, 10.0f, 10.0f};

        const float dz_cut  = 2.5f * static_cast<float>(kZuaScale);
        for (int k = 0; k < nz; ++k) {
            // Coarse vertical reach check (accounting for up to 5 km terrain variation across r_cut)
            bool any_k = false;
            for (const auto& it : ua_items) {
                float zk = static_cast<float>(h_zs(k, it.j0 + ng, it.i0 + ng));
                if (std::abs(zk - it.z_msl) <= dz_cut + 5000.0f) { any_k = true; break; }
            }
            if (!any_k) continue;
            for (int v = 0; v < 4; ++v) {
                std::fill(num[v].begin(), num[v].end(), 0.0f);
                std::fill(den[v].begin(), den[v].end(), 0.0f);
                std::fill(wmax[v].begin(), wmax[v].end(), 0.0f);
            }
            for (const auto& it : ua_items) {
                float zk0 = static_cast<float>(h_zs(k, it.j0 + ng, it.i0 + ng));
                if (std::abs(zk0 - it.z_msl) > dz_cut + 5000.0f) continue;
                const int j_lo = std::max(0, it.j0 - ry);
                const int j_hi = std::min(ny - 1, it.j0 + ry);
                const int i_lo = std::max(0, it.i0 - rx);
                const int i_hi = std::min(nx - 1, it.i0 + rx);
                auto& nv = num[it.vidx];
                auto& dv = den[it.vidx];
                auto& wv = wmax[it.vidx];
                for (int j = j_lo; j <= j_hi; ++j) {
                    const float dy_m = static_cast<float>(j - it.j0) * dy_f;
                    const float dy2  = dy_m * dy_m;
                    const int gj = j + ng;
                    const size_t row = static_cast<size_t>(j) * nx;
                    for (int i = i_lo; i <= i_hi; ++i) {
                        const float dx_m = static_cast<float>(i - it.i0) * dx_f;
                        const float r2 = dx_m * dx_m + dy2;
                        if (r2 > r_cut2) continue;
                        const float z_cell = static_cast<float>(h_zs(k, gj, i + ng));
                        if (z_cell > z_sponge_cap) continue;
                        const float dz_m = z_cell - it.z_msl;
                        if (std::abs(dz_m) > dz_cut) continue;
                        const float arg = r2 * inv_lh2 + (dz_m * dz_m) * inv_lz2;
                        if (arg > 12.0f) continue;
                        const float w = std::exp(-arg);
                        const size_t idx = row + i;
                        nv[idx] += w * it.innov;
                        dv[idx] += w;
                        if (w > wv[idx]) wv[idx] = w;
                    }
                }
            }
            for (int v = 0; v < 4; ++v) {
                for (size_t idx = 0; idx < n2; ++idx) {
                    if (den[v][idx] > 1.0e-6f) {
                        float inc = static_cast<float>(kWeight) * wmax[v][idx] * (num[v][idx] / den[v][idx]);
                        num[v][idx] = std::max(-max_inc[v], std::min(max_inc[v], inc));
                    } else {
                        num[v][idx] = 0.0f;
                    }
                }
            }
            for (int j = 0; j < ny; ++j) {
                const int gj = j + ng;
                const size_t row = static_cast<size_t>(j) * nx;
                for (int i = 0; i < nx; ++i) {
                    const int gi = i + ng;
                    const size_t idx = row + i;
                    if (num[0][idx] != 0.0f) {
                        col_thermo_mod[idx] = 1;
                        for (int e = 0; e < ne; ++e) h_thp(e, k, gj, gi) += static_cast<Real>(num[0][idx]);
                    }
                    if (num[1][idx] != 0.0f) {
                        col_thermo_mod[idx] = 1;
                        for (int e = 0; e < ne; ++e)
                            h_qv(e, k, gj, gi) = std::max(Real(0.0), h_qv(e, k, gj, gi) + static_cast<Real>(num[1][idx]));
                    }
                }
                for (int i = 0; i <= nx; ++i) {
                    float dU = 0.5f * (num[2][row + std::max(0, i - 1)] + num[2][row + std::min(nx - 1, i)]);
                    if (dU != 0.0f) {
                        for (int e = 0; e < ne; ++e) h_u(e, k, gj, i + ng) += static_cast<Real>(dU);
                    }
                }
            }
            for (int j = 0; j <= ny; ++j) {
                const int jb = std::max(0, j - 1);
                const int jt = std::min(ny - 1, j);
                for (int i = 0; i < nx; ++i) {
                    float dV = 0.5f * (num[3][static_cast<size_t>(jb) * nx + i] +
                                       num[3][static_cast<size_t>(jt) * nx + i]);
                    if (dV != 0.0f) {
                        for (int e = 0; e < ne; ++e) h_v(e, k, j + ng, i + ng) += static_cast<Real>(dV);
                    }
                }
            }
        }
    }

    // 3. Exact incremental column hydrostatic pi_p rebalance on OI-modified columns:
    //    preserves k=0 synoptic surface pressure anchor while eliminating t=0 gravity-wave shock!
    constexpr double g_cp_d = phys::g / phys::cp;
    for (int j = 0; j < ny; ++j) {
        const int gj = j + ng;
        const size_t row = static_cast<size_t>(j) * nx;
        for (int i = 0; i < nx; ++i) {
            if (!col_thermo_mod[row + i]) continue;
            const int gi = i + ng;
            for (int e = 0; e < ne; ++e) {
                double dpi = 0.0;
                double thv_old_prev = std::max(150.0,
                    (static_cast<double>(h_thbar(0, gj, gi)) + static_cast<double>(h_thp_pre(e, 0, gj, gi))) *
                    (1.0 + phys::rv_rd_m1 * std::max(0.0, static_cast<double>(h_qv_pre(e, 0, gj, gi)))));
                double thv_new_prev = std::max(150.0,
                    (static_cast<double>(h_thbar(0, gj, gi)) + static_cast<double>(h_thp(e, 0, gj, gi))) *
                    (1.0 + phys::rv_rd_m1 * std::max(0.0, static_cast<double>(h_qv(e, 0, gj, gi)))));
                double z_prev = static_cast<double>(h_zs(0, gj, gi));
                for (int k = 1; k < nz; ++k) {
                    const double thb = static_cast<double>(h_thbar(k, gj, gi));
                    const double thv_old_k = std::max(150.0,
                        (thb + static_cast<double>(h_thp_pre(e, k, gj, gi))) *
                        (1.0 + phys::rv_rd_m1 * std::max(0.0, static_cast<double>(h_qv_pre(e, k, gj, gi)))));
                    const double thv_new_k = std::max(150.0,
                        (thb + static_cast<double>(h_thp(e, k, gj, gi))) *
                        (1.0 + phys::rv_rd_m1 * std::max(0.0, static_cast<double>(h_qv(e, k, gj, gi)))));
                    const double z_k = static_cast<double>(h_zs(k, gj, gi));
                    const double dz_m = z_k - z_prev;
                    const double thv_old_m = 0.5 * (thv_old_prev + thv_old_k);
                    const double thv_new_m = 0.5 * (thv_new_prev + thv_new_k);
                    dpi += g_cp_d * (1.0 / thv_old_m - 1.0 / thv_new_m) * dz_m;
                    h_pip(e, k, gj, gi) = static_cast<Real>(static_cast<double>(h_pip(e, k, gj, gi)) + dpi);
                    thv_old_prev = thv_old_k;
                    thv_new_prev = thv_new_k;
                    z_prev = z_k;
                }
            }
        }
    }

    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.pi_p, h_pip);
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);
    Kokkos::deep_copy(state.sfc.t2m, h_t2m);
    Kokkos::deep_copy(state.sfc.q2m, h_q2m);
    Kokkos::deep_copy(state.sfc.u10m, h_u10m);
    Kokkos::deep_copy(state.sfc.v10m, h_v10m);
    Kokkos::deep_copy(state.sfc.t_skin, h_tskin);
    Kokkos::deep_copy(state.sfc.t_soil, h_tsoil);
    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);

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

    // 1a. Extract 3D fused-radar horizontal wind superobs (U3D, V3D) with independent dim verification
    const bool uv_ok = rcfg.assimilate_uv && has_u && has_v &&
                       nz_u > 0 && ny_u > 0 && nx_u > 0 &&
                       nz_u == nz_v && ny_u == ny_v && nx_u == nx_v;
    if (uv_ok) {
        for (int k = 0; k < nz_u; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j = 0; j < ny_u; j += hs) {
                for (int i = 0; i < nx_u; i += hs) {
                    size_t id = (static_cast<size_t>(k) * ny_u + j) * nx_u + i;
                    int sup = 2;  // Default to full 2+ support for backends without support_class (e.g. PyDDA)
                    if (has_sup && nz_s == nz_u && ny_s == ny_u && nx_s == nx_u) {
                        sup = static_cast<int>(std::lround(sup_rad[id]));
                    }
                    if (sup <= 0) continue;

                    double lat = 0.0, lon = 0.0;
                    if (!get_latlon(ny_u, nx_u, j, i, lat, lon)) continue;
                    double xc = 0.0, yc = 0.0;
                    grid.proj.latlon_to_xy(lat, lon, xc, yc);
                    double xm = xc + 0.5 * lx;
                    double ym = yc + 0.5 * ly;
                    if (xm < 0.0 || xm > lx || ym < 0.0 || ym > ly) continue;

                    Real sig_uv = static_cast<Real>((sup >= 2) ? rcfg.sigma_uv_2plus : rcfg.sigma_uv_1dir);
                    if (is_valid_radar_val(u_rad[id]) && is_valid_radar_val(v_rad[id])) {
                        Real ug = static_cast<Real>(u_rad[id]);
                        Real vg = static_cast<Real>(v_rad[id]);
                        if (grid.cfg.enable_map_factors) {
                            Real u_rot = Real(0.0), v_rot = Real(0.0);
                            grid.proj.earth_to_grid_wind(ug, vg, lon, u_rot, v_rot);
                            ug = u_rot;
                            vg = v_rot;
                        }
                        da::Observation ou{static_cast<Real>(xm), static_cast<Real>(ym), static_cast<Real>(zm),
                                           ug, sig_uv, Real(1.0),
                                           static_cast<int>(da::ObsType::U3D)};
                        da::Observation ov{static_cast<Real>(xm), static_cast<Real>(ym), static_cast<Real>(zm),
                                           vg, sig_uv, Real(1.0),
                                           static_cast<int>(da::ObsType::V3D)};
                        obs_out.push_back(ou);
                        obs_out.push_back(ov);
                    }
                }
            }
        }
    }

    // 1b. Extract 3D fused-radar vertical velocity superobs (W3D) on its own verified grid
    if (rcfg.assimilate_w && has_w && nz_w > 0 && ny_w > 0 && nx_w > 0) {
        for (int k = 0; k < nz_w; k += vs) {
            if (static_cast<size_t>(k) >= z_vec.size()) break;
            double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j = 0; j < ny_w; j += hs) {
                for (int i = 0; i < nx_w; i += hs) {
                    size_t id = (static_cast<size_t>(k) * ny_w + j) * nx_w + i;
                    int sup = 2;
                    if (has_sup && nz_s == nz_w && ny_s == ny_w && nx_s == nx_w) {
                        sup = static_cast<int>(std::lround(sup_rad[id]));
                    }
                    if (sup <= 0) continue;

                    double lat = 0.0, lon = 0.0;
                    if (!get_latlon(ny_w, nx_w, j, i, lat, lon)) continue;
                    double xc = 0.0, yc = 0.0;
                    grid.proj.latlon_to_xy(lat, lon, xc, yc);
                    double xm = xc + 0.5 * lx;
                    double ym = yc + 0.5 * ly;
                    if (xm < 0.0 || xm > lx || ym < 0.0 || ym > ly) continue;

                    Real sig_w = static_cast<Real>((sup >= 2) ? rcfg.sigma_w_2plus : rcfg.sigma_w_1dir);
                    if (is_valid_radar_val(w_rad[id])) {
                        da::Observation ow{static_cast<Real>(xm), static_cast<Real>(ym), static_cast<Real>(zm),
                                           static_cast<Real>(w_rad[id]), sig_w, Real(1.0),
                                           static_cast<int>(da::ObsType::W3D)};
                        obs_out.push_back(ow);
                    }
                }
            }
        }
    }

    // 2. Extract 3D reflectivity superobs (RadarDBZ)
    if (rcfg.assimilate_dbz && has_dbz) {
        for (int k = 0; k < nz_r; k += vs) {
            if (k >= static_cast<int>(z_vec.size())) break;
            double zm = static_cast<double>(z_vec[k]);
            if (zm < 250.0 || zm > grid.cfg.z_top - 1000.0) continue;

            for (int j = 0; j < ny_r; j += hs) {
                for (int i = 0; i < nx_r; i += hs) {
                    size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                    float zdbz = dbz_rad[id];
                    if (!is_valid_radar_val(zdbz) || zdbz < static_cast<float>(rcfg.min_dbz)) continue;

                    double lat = 0.0, lon = 0.0;
                    if (!get_latlon(ny_r, nx_r, j, i, lat, lon)) continue;
                    double xc = 0.0, yc = 0.0;
                    grid.proj.latlon_to_xy(lat, lon, xc, yc);
                    double xm = xc + 0.5 * lx;
                    double ym = yc + 0.5 * ly;
                    if (xm < 0.0 || xm > lx || ym < 0.0 || ym > ly) continue;

                    da::Observation oz{static_cast<Real>(xm), static_cast<Real>(ym), static_cast<Real>(zm),
                                       static_cast<Real>(zdbz), static_cast<Real>(rcfg.sigma_dbz), Real(1.0),
                                       static_cast<int>(da::ObsType::RadarDBZ)};
                    obs_out.push_back(oz);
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

        has_z   = read_var_float_opt(ncid, "z", z_vec) || read_var_float_opt(ncid, "height", z_vec);
        has_lat = read_var_float_opt(ncid, "lat", lat_vec) || read_var_float_opt(ncid, "latitude", lat_vec);
        has_lon = read_var_float_opt(ncid, "lon", lon_vec) || read_var_float_opt(ncid, "longitude", lon_vec);

        has_dbz = read_var_3d_or_4d_last(ncid, "reflectivity", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "DBZH", dbz_rad, nz_r, ny_r, nx_r) ||
                  read_var_3d_or_4d_last(ncid, "dbz", dbz_rad, nz_r, ny_r, nx_r);
        has_zdr   = read_var_3d_or_4d_last(ncid, "zdr", zdr_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_kdp   = read_var_3d_or_4d_last(ncid, "kdp", kdp_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_rhohv = read_var_3d_or_4d_last(ncid, "rhohv", rhohv_rad, nz_d, ny_d, nx_d) && (nz_d == nz_r && ny_d == ny_r && nx_d == nx_r);
        has_goes  = read_var_float_opt(ncid, "goes_ir_bt", goes_bt) ||
                    read_var_float_opt(ncid, "goes_bt", goes_bt) ||
                    read_var_float_opt(ncid, "ir_bt", goes_bt);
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

    // Map each radar cell onto nearest ECHO cell (keeping max reflectivity per cell)
    const size_t n2_echo = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    const size_t n_echo  = static_cast<size_t>(nz) * n2_echo;
    std::vector<float> e_dbz(n_echo, -9999.0f);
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
                if (zdbz > -50.0f) {
                    col_mrms_echo[cid] = 1;
                }
                if (zdbz < static_cast<float>(rcfg.min_dbz)) continue;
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
                for (int kr = 0; kr < nzr_eff; ++kr) {
                    float zdbz = dbz_rad[(static_cast<size_t>(kr) * ny_r + jr) * nx_r + ir];
                    if (!std::isfinite(zdbz) || zdbz <= -900.0f || zdbz >= 900.0f) continue;
                    col_mrms_cov[cid] = 1;
                    if (zdbz > -50.0f) {
                        col_mrms_echo[cid] = 1;
                        break;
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

    // Dual-pol aware Z-q mapping into P3 rain/ice/rime moments + gentle saturation inside active echo
    size_t n_wet_cells = 0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            int gj = j + ng;
            for (int i = 0; i < nx; ++i) {
                int gi = i + ng;
                size_t eid = (static_cast<size_t>(k) * ny + j) * nx + i;
                float zdbz = e_dbz[eid];
                if (zdbz < static_cast<float>(rcfg.min_dbz)) continue;
                ++n_wet_cells;

                double ze = std::pow(10.0, 0.1 * static_cast<double>(zdbz));
                double rho_a = std::max(0.1, static_cast<double>(h_rho(k, gj, gi)));
                double pi_a  = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                double p_pa  = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);

                for (int e = 0; e < ne; ++e) {
                    double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                    // Smooth rain-vs-ice partition across melting layer [271.15, 275.15 K]
                    double f_rain = std::max(0.0, std::min(1.0, (T_k - 271.15) / 4.0));
                    const bool confirmed_heavy_rain =
                        (has_zdr && has_kdp && e_kdp[eid] > 0.5f && e_zdr[eid] > 0.8f && T_k > 268.0);
                    if (confirmed_heavy_rain) {
                        f_rain = std::max(f_rain, 0.85);  // Supercooled / warm heavy liquid rain
                    }
                    // Guard against melting-layer bright-band (+5..10 dBZ wet-snow inflation):
                    // smoothly attenuate Z_e inside [271.15, 275.15 K] unless dual-pol KDP confirms liquid rain.
                    double bb_prox = 1.0 - std::min(1.0, std::abs(T_k - 273.15) / 2.0);
                    double ze_eff = confirmed_heavy_rain ? ze : (ze * (1.0 - 0.65 * bb_prox));

                    // Rain mass (Marshall-Palmer / dual-pol KDP blend, capped at 4 g/kg for gentle spin-up)
                    double qr_mp = std::min(0.004, 2.5e-6 * std::pow(ze_eff, 0.57) / rho_a);
                    if (has_kdp && e_kdp[eid] > 0.3f && f_rain > 0.5) {
                        double qr_kdp = std::min(0.004, 1.4e-3 * std::pow(static_cast<double>(e_kdp[eid]), 0.85) / rho_a);
                        qr_mp = 0.5 * (qr_mp + qr_kdp);
                    }
                    double qr_tgt = f_rain * qr_mp;
                    double nr_tgt = (qr_tgt > 1.0e-7) ? (1.2e5 * std::pow(qr_tgt / 1.0e-3, 0.5)) : 0.0;

                    // P3 Ice mass & dual-pol rime fraction/density (capped at 4 g/kg; zero direct dtheta forcing)
                    double qi_tgt = (1.0 - f_rain) * std::min(0.004, 3.2e-6 * std::pow(ze_eff, 0.55) / rho_a);
                    double f_rime = std::max(0.0, std::min(0.95, (static_cast<double>(zdbz) - 25.0) / 30.0));
                    double rho_rime = 300.0 + 500.0 * f_rime;
                    if (has_rhohv && e_rho[eid] < 0.94f && zdbz >= 45.0f) {
                        f_rime = std::max(f_rime, 0.85);
                        rho_rime = 800.0;  // Rimed hail/graupel signature
                    } else if (has_zdr && e_zdr[eid] > 0.5f && zdbz < 35.0f && T_k < 268.0) {
                        f_rime = std::min(f_rime, 0.15);
                        rho_rime = 120.0;  // Unrimed dendrites (high SLR lake-effect snow)
                    }
                    double qir_tgt = f_rime * qi_tgt;
                    double bir_tgt = (qir_tgt > 1.0e-8) ? (qir_tgt / rho_rime) : 0.0;
                    double ni_tgt  = (qi_tgt > 1.0e-7) ? (2.5e5 * std::pow(qi_tgt / 1.0e-3, 0.5)) : 0.0;

                    h_qr(e, k, gj, gi)  += w_nudge * static_cast<Real>(std::max(0.0, qr_tgt - h_qr(e, k, gj, gi)));
                    h_nr(e, k, gj, gi)  += w_nudge * static_cast<Real>(std::max(0.0, nr_tgt - h_nr(e, k, gj, gi)));
                    h_qi(e, k, gj, gi)  += w_nudge * static_cast<Real>(std::max(0.0, qi_tgt - h_qi(e, k, gj, gi)));
                    h_qir(e, k, gj, gi) += w_nudge * static_cast<Real>(std::max(0.0, qir_tgt - h_qir(e, k, gj, gi)));
                    h_bir(e, k, gj, gi) += w_nudge * static_cast<Real>(std::max(0.0, bir_tgt - h_bir(e, k, gj, gi)));
                    h_ni(e, k, gj, gi)  += w_nudge * static_cast<Real>(std::max(0.0, ni_tgt - h_ni(e, k, gj, gi)));

                    // Gently moisten active precipitation cores (>= 25 dBZ) toward 90% mixed-phase RH
                    // (uses blended liquid/ice qsat below 0C so sub-freezing echoes never supersaturate wrt ice
                    // and trigger spurious Step-1 deposition latent heating!)
                    if (zdbz >= 25.0f) {
                        double q_tgt = 0.90 * calc_qsat_eff(T_k, p_pa);
                        if (h_qv(e, k, gj, gi) < q_tgt) {
                            h_qv(e, k, gj, gi) += w_nudge * static_cast<Real>(q_tgt - h_qv(e, k, gj, gi));
                        }
                    }
                }
            }
        }
    }

    // MRMS + GOES-19 clear-air drying: where MRMS confirms valid clear-air coverage (-150 < dbz <= -50)
    // AND GOES IR confirms no cold cloud deck relative to surface skin (bt >= T_skin - 12 K), remove
    // spurious initial hydrometeors across [0, z_clear_top] and cap qv <= 0.90 * qsat_eff strictly aloft
    // (z_agl >= 600 m) so cold winter snowpacks dry cleanly while warm stratus & PBL moisture stay intact.
    auto h_tskin = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
    const double z_clear_top = (z_mrms_max > 500.0) ? (z_mrms_max + 2000.0) : 12000.0;
    size_t n_mrms_cov_cols = 0;
    size_t n_clear_cols    = 0;
    for (int j = 0; j < ny; ++j) {
        int gj = j + ng;
        for (int i = 0; i < nx; ++i) {
            int gi = i + ng;
            const size_t cid = static_cast<size_t>(j) * nx + i;
            if (col_mrms_cov[cid] == 0) continue;
            ++n_mrms_cov_cols;
            if (col_mrms_echo[cid] != 0) continue;
            const float ts_col = static_cast<float>(h_tskin(0, gj, gi));
            const float bt_thresh = (std::isfinite(ts_col) && ts_col > 180.0f && ts_col < 340.0f)
                                        ? (ts_col - 12.0f)
                                        : 260.0f;
            if (!has_goes || col_goes_bt[cid] < bt_thresh || col_goes_bt[cid] >= 340.0f) continue;
            ++n_clear_cols;

            const Real z_sfc = h_zw(0, gj, gi);
            for (int k = 0; k < nz; ++k) {
                const double z_agl = static_cast<double>(h_zs(k, gj, gi) - z_sfc);
                if (z_agl > z_clear_top) break;
                double pi_a = std::max(0.2, static_cast<double>(h_pibar(k, gj, gi)));
                double p_pa = phys::p0 * std::pow(pi_a, phys::cp / phys::Rd);
                for (int e = 0; e < ne; ++e) {
                    h_qc(e, k, gj, gi)  = Real(0.0);
                    h_nc(e, k, gj, gi)  = Real(0.0);
                    h_qr(e, k, gj, gi)  = Real(0.0);
                    h_nr(e, k, gj, gi)  = Real(0.0);
                    h_qi(e, k, gj, gi)  = Real(0.0);
                    h_qir(e, k, gj, gi) = Real(0.0);
                    h_bir(e, k, gj, gi) = Real(0.0);
                    h_ni(e, k, gj, gi)  = Real(0.0);

                    if (z_agl >= 600.0) {
                        double T_k = static_cast<double>(h_thbar(k, gj, gi) + h_thp(e, k, gj, gi)) * pi_a;
                        Real q_cap = static_cast<Real>(0.90 * calc_qsat_eff(T_k, p_pa));
                        if (h_qv(e, k, gj, gi) > q_cap) {
                            h_qv(e, k, gj, gi) = q_cap;
                        }
                    }
                }
            }
        }
    }
    if (n_clear_cols > 0 || n_wet_cells > 0) {
        std::cout << "[ECHO RadarSpin] Wet echo cells=" << n_wet_cells
                  << ", MRMS-covered cols=" << n_mrms_cov_cols
                  << ", clear-air dried cols=" << n_clear_cols
                  << " (MRMS clear-air + GOES IR >= T_skin - 12 K, qv cap z_agl >= 600 m)\n";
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
    bc::fill_moisture_halos(state, grid.cfg);
    return true;
#else
    (void)path; (void)grid; (void)ref; (void)rcfg; (void)state;
    return false;
#endif
}

// ============================================================================
// CF-1.10 Ensemble Forecast NetCDF-4 Writer
// ============================================================================
ForecastWriter::~ForecastWriter() { close(); }

void ForecastWriter::flush() {
    if (writer_thread_.joinable()) {
        writer_thread_.join();
    }
}

void ForecastWriter::close() {
    flush();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ >= 0) {
        std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
        nc_close(ncid_);
        ncid_ = -1;
    }
#endif
}

bool ForecastWriter::create(const std::string& path,
                            const CaseMetadata& meta,
                            const Grid& grid,
                            const State& state,
                            bool save_members) {
    close();
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    cfg_ = grid.cfg;
    save_members_ = save_members;
    time_step_ = 0;
    async_write_ok_ = true;

    const int ne = cfg_.n_ens;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;

    std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid_) != NC_NOERR) {
        std::cerr << "[ECHO IO] Failed to create forecast file: " << path << "\n";
        return false;
    }

    int d_t = -1, d_e = -1, d_y = -1, d_x = -1;
    nc_def_dim(ncid_, "time", NC_UNLIMITED, &d_t);
    nc_def_dim(ncid_, "ens", ne, &d_e);
    nc_def_dim(ncid_, "y", ny, &d_y);
    nc_def_dim(ncid_, "x", nx, &d_x);

    int d2[2]   = {d_y, d_x};
    int d3t[3]  = {d_t, d_y, d_x};
    int d4te[4] = {d_t, d_e, d_y, d_x};

    int v_lat = -1, v_lon = -1, v_ht = -1, v_lm = -1, v_sst = -1;
    nc_def_var(ncid_, "time_s", NC_DOUBLE, 1, &d_t, &v_time_);
    put_text_att(ncid_, v_time_, "units", "seconds since init");

    nc_def_var(ncid_, "lat", NC_FLOAT, 2, d2, &v_lat);
    put_text_att(ncid_, v_lat, "units", "degrees_north");
    nc_def_var(ncid_, "lon", NC_FLOAT, 2, d2, &v_lon);
    put_text_att(ncid_, v_lon, "units", "degrees_east");
    nc_def_var(ncid_, "h_topo", NC_FLOAT, 2, d2, &v_ht);
    put_text_att(ncid_, v_ht, "units", "m");
    nc_def_var(ncid_, "land_mask", NC_FLOAT, 2, d2, &v_lm);
    nc_def_var(ncid_, "sst", NC_FLOAT, 2, d2, &v_sst);
    put_text_att(ncid_, v_sst, "units", "K");

    static constexpr float FORECAST_FILL_VAL = -999.0f;
    const size_t cy = static_cast<size_t>(std::max(1, std::min(ny, 512)));
    const size_t cx = static_cast<size_t>(std::max(1, std::min(nx, 512)));
    const size_t chunk3[3] = {1, cy, cx};
    const size_t chunk4[4] = {1, 1, cy, cx};
    auto def3 = [&](const char* name, const char* units, int& vid) {
        nc_def_var(ncid_, name, NC_FLOAT, 3, d3t, &vid);
        nc_def_var_chunking(ncid_, vid, NC_CHUNKED, chunk3);
        nc_def_var_deflate(ncid_, vid, /*shuffle=*/1, /*deflate=*/1, /*deflate_level=*/1);
        nc_def_var_fill(ncid_, vid, NC_FILL, &FORECAST_FILL_VAL);
        put_text_att(ncid_, vid, "units", units);
    };

    def3("t2m_mean", "K", v_t2m_mean_);
    def3("t2m_spread", "K", v_t2m_spr_);
    def3("q2m_mean", "kg kg-1", v_q2m_mean_);
    def3("u10m_mean", "m s-1", v_u10m_mean_);
    def3("v10m_mean", "m s-1", v_v10m_mean_);
    def3("wind10m_mean", "m s-1", v_wspd10m_mean_);
    def3("u500_mean", "m s-1", v_u500_mean_);
    def3("v500_mean", "m s-1", v_v500_mean_);
    def3("pblh_mean", "m", v_pblh_mean_);
    def3("hfx_mean", "W m-2", v_hfx_mean_);
    def3("lhfx_mean", "W m-2", v_lhfx_mean_);
    def3("dbz_comp_mean", "dBZ", v_dbz_mean_);
    def3("dbz_comp_max", "dBZ", v_dbz_max_);
    def3("dbz_1km_mean", "dBZ", v_dbz_1km_mean_);
    def3("prob_dbz_40", "1", v_prob_dbz40_);
    def3("uh_2_5_mean", "m2 s-2", v_uh_mean_);
    def3("uh_0_3_mean", "m2 s-2", v_uh03_mean_);
    def3("prob_uh_75", "1", v_prob_uh75_);
    def3("swath_uh_2_5_max", "m2 s-2", v_swath_uh25_max_);
    def3("swath_uh_0_3_max", "m2 s-2", v_swath_uh03_max_);
    def3("swath_w_up_max", "m s-1", v_swath_wup_max_);
    def3("swath_w_dn_max", "m s-1", v_swath_wdn_max_);
    def3("cape_mean", "J kg-1", v_cape_mean_);
    def3("mlcape_mean", "J kg-1", v_mlcape_mean_);
    def3("sbcin_mean", "J kg-1", v_sbcin_mean_);
    def3("lcl_m_mean", "m", v_lcl_mean_);
    def3("pwat_mm_mean", "mm", v_pwat_mean_);
    def3("srh_0_1_mean", "m2 s-2", v_srh01_mean_);
    def3("srh_0_3_mean", "m2 s-2", v_srh03_mean_);
    def3("shear_0_6_mean", "m s-1", v_shear06_mean_);
    def3("stp_mean", "1", v_stp_mean_);
    def3("prob_stp_1", "1", v_prob_stp1_);
    def3("gust_10m_mean", "m s-1", v_gust_mean_);
    def3("swath_gust_10m_max", "m s-1", v_swath_gust_max_);
    def3("prob_gust_25ms", "1", v_prob_gust25_);
    def3("hail_diam_mm_max", "mm", v_hail_max_);
    def3("swath_hail_mm_max", "mm", v_swath_hail_max_);
    def3("hail_ke_max", "J m-2", v_hail_ke_max_);
    def3("prob_hail_25mm", "1", v_prob_hail25_);
    def3("lightning_rate_mean", "flashes km-2 5min-1", v_ltng_mean_);
    def3("swath_lightning_max", "flashes km-2 5min-1", v_swath_ltng_max_);
    def3("slr_mean", "1", v_slr_mean_);
    def3("ptype_mode", "code", v_ptype_mode_);
    def3("prob_fzra", "1", v_prob_fzra_);
    def3("fzra_accum_mm_mean", "mm", v_fzra_accum_mean_);
    def3("snow_accum_cm_mean", "cm", v_snow_cm_mean_);
    def3("precip_total_mean", "mm", v_precip_mean_);
    def3("precip_total_spread", "mm", v_precip_spr_);
    def3("prob_precip_10mm", "1", v_prob_p10_);
    def3("snow_swe_mean", "mm", v_snow_mean_);

    if (save_members_) {
        auto def4 = [&](const char* name, const char* units, int& vid) {
            nc_def_var(ncid_, name, NC_FLOAT, 4, d4te, &vid);
            nc_def_var_chunking(ncid_, vid, NC_CHUNKED, chunk4);
            nc_def_var_deflate(ncid_, vid, /*shuffle=*/1, /*deflate=*/1, /*deflate_level=*/1);
            nc_def_var_fill(ncid_, vid, NC_FILL, &FORECAST_FILL_VAL);
            put_text_att(ncid_, vid, "units", units);
        };
        def4("member_t2m", "K", v_mem_t2m_);
        def4("member_wind10m", "m s-1", v_mem_wspd10m_);
        def4("member_dbz_comp", "dBZ", v_mem_dbz_);
        def4("member_precip_total", "mm", v_mem_precip_);
    }

    put_text_att(ncid_, NC_GLOBAL, "Conventions", "CF-1.10");
    put_text_att(ncid_, NC_GLOBAL, "title", "ECHO Ensemble Non-Hydrostatic Forecast");
    put_text_att(ncid_, NC_GLOBAL, "valid_time_init_utc", meta.valid_time_utc);
    put_text_att(ncid_, NC_GLOBAL, "source_model", meta.source_model);
    nc_put_att_double(ncid_, NC_GLOBAL, "dx", NC_DOUBLE, 1, &cfg_.dx);
    nc_put_att_double(ncid_, NC_GLOBAL, "dy", NC_DOUBLE, 1, &cfg_.dy);
    nc_put_att_double(ncid_, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &cfg_.ref_lat);
    nc_put_att_double(ncid_, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &cfg_.ref_lon);
    nc_put_att_double(ncid_, NC_GLOBAL, "truelat1", NC_DOUBLE, 1, &cfg_.truelat1);
    nc_put_att_double(ncid_, NC_GLOBAL, "truelat2", NC_DOUBLE, 1, &cfg_.truelat2);
    nc_enddef(ncid_);

    // Write static 2D geography once
    auto h_lat = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lat);
    auto h_lon = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
    auto h_ht  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
    auto h_lm  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.land_mask);
    auto h_sst = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sst);

    std::vector<float> b2(static_cast<size_t>(ny) * nx);
    auto write_static2 = [&](int vid, auto& hv) {
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                b2[static_cast<size_t>(j) * nx + i] = static_cast<float>(hv(j + ng, i + ng));
        nc_put_var_float(ncid_, vid, b2.data());
    };
    write_static2(v_lat, h_lat);
    write_static2(v_lon, h_lon);
    write_static2(v_ht, h_ht);
    write_static2(v_lm, h_lm);
    write_static2(v_sst, h_sst);

    stream_dir_.clear();
    stream_htopo_.clear();
    stream_stride_ = (ny >= 256 && nx >= 256) ? 4 : 1;
    if (const char* sdir = std::getenv("ECHO_STREAM_DIR"); sdir != nullptr && sdir[0] != '\0') {
        stream_dir_ = sdir;
        std::error_code ec;
        std::filesystem::create_directories(stream_dir_, ec);
        const int ny_s = ny / stream_stride_;
        const int nx_s = nx / stream_stride_;
        stream_htopo_.resize(static_cast<size_t>(ny_s) * nx_s);
        for (int js = 0; js < ny_s; ++js) {
            for (int is = 0; is < nx_s; ++is) {
                float v = static_cast<float>(h_ht(js * stream_stride_ + ng, is * stream_stride_ + ng));
                stream_htopo_[static_cast<size_t>(js) * nx_s + is] = std::isfinite(v) ? v : -999.0f;
            }
        }
    }

    tmp_mean_       = View2D<Real>("fw.mean", cfg_.ny_tot(), cfg_.nx_tot());
    tmp_spread_     = View2D<Real>("fw.spread", cfg_.ny_tot(), cfg_.nx_tot());
    tmp_prob_       = View2D<Real>("fw.prob", cfg_.ny_tot(), cfg_.nx_tot());
    tmp_wspd_       = View3D<Real>("fw.wspd", ne, cfg_.ny_tot(), cfg_.nx_tot());
    tmp_precip_tot_ = View3D<Real>("fw.ptot", ne, cfg_.ny_tot(), cfg_.nx_tot());
    return true;
#else
    (void)path; (void)meta; (void)grid; (void)state; (void)save_members;
    return false;
#endif
}

bool ForecastWriter::append_step(double sim_time_s,
                                 const Grid& grid,
                                 const ReferenceState& ref,
                                 const State& state,
                                 ensemble::EnsembleDiagnostics& diag) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    if (ncid_ < 0) return false;
    const int ne = cfg_.n_ens;
    const int ny = cfg_.ny;
    const int nx = cfg_.nx;
    const int ng = cfg_.ng;

    ensemble::compute_convective_diagnostics(grid, ref, state, diag);

    auto u10 = state.sfc.u10m;
    auto v10 = state.sfc.v10m;
    auto pr  = state.precip_rain;
    auto pi  = state.precip_ice;
    auto wspd = tmp_wspd_;
    auto ptot = tmp_precip_tot_;

    Kokkos::parallel_for(
        "fw.derived_2d",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real u_v = u10(e, j, i);
            Real v_v = v10(e, j, i);
            wspd(e, j, i) = Kokkos::sqrt(u_v * u_v + v_v * v_v);
            ptot(e, j, i) = pr(e, j, i) + pi(e, j, i);
        });

    struct PendingWriteJob {
        size_t t_idx = 0;
        double sim_time_s = 0.0;
        int ne = 0, ny = 0, nx = 0;
        std::vector<std::pair<int, std::vector<float>>> fields2d;
        std::vector<std::pair<int, std::vector<float>>> fields3d;
    };
    PendingWriteJob job;
    job.t_idx = static_cast<size_t>(time_step_);
    job.sim_time_s = sim_time_s;
    job.ne = ne;
    job.ny = ny;
    job.nx = nx;
    job.fields2d.reserve(50);

    static constexpr float FORECAST_FILL_VAL = -999.0f;
    auto stage2d = [&](int vid, const View2D<Real>& v2) {
        if (vid < 0) return;
        auto hv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v2);
        std::vector<float> b2(static_cast<size_t>(ny) * nx);
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                float val = static_cast<float>(hv(j + ng, i + ng));
                b2[static_cast<size_t>(j) * nx + i] = std::isfinite(val) ? val : FORECAST_FILL_VAL;
            }
        job.fields2d.emplace_back(vid, std::move(b2));
    };

    auto stats_and_write = [&](const View3D<Real>& f3, Real thresh, int vm, int vs, int vp) {
        ensemble::compute_ensemble_stats(cfg_, f3, thresh, tmp_mean_, tmp_spread_, tmp_prob_);
        stage2d(vm, tmp_mean_);
        stage2d(vs, tmp_spread_);
        stage2d(vp, tmp_prob_);
    };

    stats_and_write(state.sfc.t2m,      Real(273.15), v_t2m_mean_, v_t2m_spr_, -1);
    stats_and_write(state.sfc.q2m,      Real(0.01),   v_q2m_mean_, -1, -1);
    if (cfg_.enable_map_factors) {
        // Rotate ensemble-mean 10m winds back from LCC grid-relative to CF-1.10 Earth-relative (East/North)
        ensemble::compute_ensemble_stats(cfg_, state.sfc.u10m, Real(0.0), tmp_mean_, tmp_spread_, tmp_prob_);
        auto h_um = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, tmp_mean_);
        ensemble::compute_ensemble_stats(cfg_, state.sfc.v10m, Real(0.0), tmp_mean_, tmp_spread_, tmp_prob_);
        auto h_vm = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, tmp_mean_);
        auto h_lo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
        std::vector<float> bu_e(static_cast<size_t>(ny) * nx);
        std::vector<float> bv_e(static_cast<size_t>(ny) * nx);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                Real ue = Real(0.0), vn = Real(0.0);
                grid.proj.grid_to_earth_wind(h_um(j + ng, i + ng), h_vm(j + ng, i + ng),
                                             static_cast<double>(h_lo(j + ng, i + ng)), ue, vn);
                size_t idx2 = static_cast<size_t>(j) * nx + i;
                float fu = static_cast<float>(ue);
                float fv = static_cast<float>(vn);
                bu_e[idx2] = std::isfinite(fu) ? fu : FORECAST_FILL_VAL;
                bv_e[idx2] = std::isfinite(fv) ? fv : FORECAST_FILL_VAL;
            }
        }
        job.fields2d.emplace_back(v_u10m_mean_, std::move(bu_e));
        job.fields2d.emplace_back(v_v10m_mean_, std::move(bv_e));
    } else {
        stats_and_write(state.sfc.u10m, Real(0.0), v_u10m_mean_, -1, -1);
        stats_and_write(state.sfc.v10m, Real(0.0), v_v10m_mean_, -1, -1);
    }
    stats_and_write(tmp_wspd_,          Real(15.0),   v_wspd10m_mean_, -1, -1);
    // 500 hPa jet ensemble-mean wind (explicitly -999.0f wherever p_sfc < 500 hPa; rotated to Earth-relative under LCC)
    if (v_u500_mean_ >= 0 && v_v500_mean_ >= 0 &&
        diag.u500_mean.extent_int(0) >= ng + ny && diag.u500_mean.extent_int(1) >= ng + nx &&
        diag.v500_mean.extent_int(0) >= ng + ny && diag.v500_mean.extent_int(1) >= ng + nx) {
        if (cfg_.enable_map_factors) {
            auto h_u5 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, diag.u500_mean);
            auto h_v5 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, diag.v500_mean);
            auto h_lo = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.lon);
            std::vector<float> bu5(static_cast<size_t>(ny) * nx, FORECAST_FILL_VAL);
            std::vector<float> bv5(static_cast<size_t>(ny) * nx, FORECAST_FILL_VAL);
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    float ug = static_cast<float>(h_u5(j + ng, i + ng));
                    float vg = static_cast<float>(h_v5(j + ng, i + ng));
                    if (!std::isfinite(ug) || !std::isfinite(vg) || ug <= -900.0f || vg <= -900.0f) continue;
                    Real ue = Real(0.0), vn = Real(0.0);
                    grid.proj.grid_to_earth_wind(static_cast<Real>(ug), static_cast<Real>(vg),
                                                 static_cast<double>(h_lo(j + ng, i + ng)), ue, vn);
                    size_t idx2 = static_cast<size_t>(j) * nx + i;
                    float fu = static_cast<float>(ue);
                    float fv = static_cast<float>(vn);
                    bu5[idx2] = std::isfinite(fu) ? fu : FORECAST_FILL_VAL;
                    bv5[idx2] = std::isfinite(fv) ? fv : FORECAST_FILL_VAL;
                }
            }
            job.fields2d.emplace_back(v_u500_mean_, std::move(bu5));
            job.fields2d.emplace_back(v_v500_mean_, std::move(bv5));
        } else {
            stage2d(v_u500_mean_, diag.u500_mean);
            stage2d(v_v500_mean_, diag.v500_mean);
        }
    }
    stats_and_write(state.sfc.pblh,     Real(1000.0), v_pblh_mean_, -1, -1);
    stats_and_write(state.sfc.hfx,      Real(100.0),  v_hfx_mean_, -1, -1);
    stats_and_write(state.sfc.lhfx,     Real(100.0),  v_lhfx_mean_, -1, -1);
    stats_and_write(diag.dbz_comp,        Real(40.0),   v_dbz_mean_, -1, v_prob_dbz40_);
    stats_and_write(diag.dbz_1km,         Real(40.0),   v_dbz_1km_mean_, -1, -1);
    stats_and_write(diag.uh_2_5,          Real(75.0),   v_uh_mean_, -1, v_prob_uh75_);
    stats_and_write(diag.uh_0_3,          Real(50.0),   v_uh03_mean_, -1, -1);
    stats_and_write(diag.cape,            Real(1000.0), v_cape_mean_, -1, -1);
    stats_and_write(diag.mlcape,          Real(1000.0), v_mlcape_mean_, -1, -1);
    stats_and_write(diag.sbcin,           Real(-50.0),  v_sbcin_mean_, -1, -1);
    stats_and_write(diag.lcl_m,           Real(1000.0), v_lcl_mean_, -1, -1);
    stats_and_write(diag.pwat_mm,         Real(30.0),   v_pwat_mean_, -1, -1);
    stats_and_write(diag.srh_0_1,         Real(150.0),  v_srh01_mean_, -1, -1);
    stats_and_write(diag.srh_0_3,         Real(250.0),  v_srh03_mean_, -1, -1);
    stats_and_write(diag.shear_0_6,       Real(20.0),   v_shear06_mean_, -1, -1);
    stats_and_write(diag.stp,             Real(1.0),    v_stp_mean_, -1, v_prob_stp1_);
    stats_and_write(diag.gust_10m,        Real(25.0),   v_gust_mean_, -1, v_prob_gust25_);
    stats_and_write(diag.hail_diam_mm,    Real(25.0),   -1, -1, v_prob_hail25_);
    stats_and_write(diag.lightning_rate,  Real(1.0),    v_ltng_mean_, -1, -1);
    stats_and_write(diag.slr,             Real(10.0),   v_slr_mean_, -1, -1);
    stats_and_write(diag.fzra_accum_mm,   Real(2.0),    v_fzra_accum_mean_, -1, -1);
    stats_and_write(diag.snow_accum_cm,   Real(5.0),    v_snow_cm_mean_, -1, -1);
    stats_and_write(tmp_precip_tot_,      Real(10.0),   v_precip_mean_, v_precip_spr_, v_prob_p10_);
    stats_and_write(state.sfc.snow_swe,   Real(5.0),    v_snow_mean_, -1, -1);

    // Helper: write ensemble-max 2D envelope (paintball / severe swath maximum)
    auto max_and_write = [&](const View3D<Real>& f3, Real init_lo, int vid) {
        compute_ens_max_2d(f3, init_lo, ne, ng, ny, nx, tmp_mean_);
        stage2d(vid, tmp_mean_);
    };
    max_and_write(diag.dbz_comp,        Real(-30.0), v_dbz_max_);
    max_and_write(diag.swath_uh_2_5,    Real(0.0),   v_swath_uh25_max_);
    max_and_write(diag.swath_uh_0_3,    Real(0.0),   v_swath_uh03_max_);
    max_and_write(diag.swath_w_up,      Real(0.0),   v_swath_wup_max_);
    max_and_write(diag.swath_w_dn,      Real(0.0),   v_swath_wdn_max_);
    max_and_write(diag.swath_gust_10m,  Real(0.0),   v_swath_gust_max_);
    max_and_write(diag.hail_diam_mm,    Real(0.0),   v_hail_max_);
    max_and_write(diag.swath_hail_mm,   Real(0.0),   v_swath_hail_max_);
    max_and_write(diag.hail_ke,         Real(0.0),   v_hail_ke_max_);
    max_and_write(diag.swath_lightning, Real(0.0),   v_swath_ltng_max_);

    // Dominant Bourgouin P-Type mode & ensemble probability of Freezing Rain (code == 2)
    auto pt_v = diag.ptype;
    auto pt_mode = tmp_mean_;
    auto p_fzra  = tmp_prob_;
    Kokkos::parallel_for(
        "fw.ptype_mode",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            int cnt[5] = {0, 0, 0, 0, 0};
            for (int e = 0; e < ne; ++e) {
                int c = Kokkos::max(0, Kokkos::min(4, static_cast<int>(pt_v(e, j, i) + Real(0.5))));
                cnt[c] += 1;
            }
            int best_c = 0, best_n = cnt[0];
            for (int c = 1; c <= 4; ++c) {
                if (cnt[c] > best_n) { best_n = cnt[c]; best_c = c; }
            }
            pt_mode(j, i) = static_cast<Real>(best_c);
            p_fzra(j, i)  = static_cast<Real>(cnt[2]) / static_cast<Real>(ne);
        });
    stage2d(v_ptype_mode_, pt_mode);
    stage2d(v_prob_fzra_, p_fzra);

    if (save_members_) {
        job.fields3d.reserve(4);
        auto stage_mem = [&](int vid, const View3D<Real>& f3) {
            if (vid < 0) return;
            auto hv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, f3);
            std::vector<float> b3(static_cast<size_t>(ne) * ny * nx);
            for (int e = 0; e < ne; ++e)
                for (int j = 0; j < ny; ++j)
                    for (int i = 0; i < nx; ++i) {
                        float val = static_cast<float>(hv(e, j + ng, i + ng));
                        b3[(static_cast<size_t>(e) * ny + j) * nx + i] = std::isfinite(val) ? val : FORECAST_FILL_VAL;
                    }
            job.fields3d.emplace_back(vid, std::move(b3));
        };
        stage_mem(v_mem_t2m_, state.sfc.t2m);
        stage_mem(v_mem_wspd10m_, tmp_wspd_);
        stage_mem(v_mem_dbz_, diag.dbz_comp);
        stage_mem(v_mem_precip_, tmp_precip_tot_);
    }

    // Join any prior background write so only one thread ever touches ncid_, then overlap NetCDF-4 I/O with GPU
    flush();
    const bool prev_ok = async_write_ok_;
    async_write_ok_ = true;
    const int ncid = ncid_;
    const int v_time = v_time_;
    writer_thread_ = std::thread([this, ncid, v_time, j = std::move(job)]() {
        bool ok = true;
        {
            std::lock_guard<std::recursive_mutex> lk(netcdf_io_mutex());
            ok = (nc_put_var1_double(ncid, v_time, &j.t_idx, &j.sim_time_s) == NC_NOERR);
            const size_t s3[3] = {j.t_idx, 0, 0};
            const size_t c3[3] = {1, static_cast<size_t>(j.ny), static_cast<size_t>(j.nx)};
            for (const auto& f : j.fields2d) {
                if (nc_put_vara_float(ncid, f.first, s3, c3, f.second.data()) != NC_NOERR) ok = false;
            }
            const size_t s4[4] = {j.t_idx, 0, 0, 0};
            const size_t c4[4] = {1, static_cast<size_t>(j.ne), static_cast<size_t>(j.ny), static_cast<size_t>(j.nx)};
            for (const auto& f : j.fields3d) {
                if (nc_put_vara_float(ncid, f.first, s4, c4, f.second.data()) != NC_NOERR) ok = false;
            }
            if (nc_sync(ncid) != NC_NOERR) ok = false;
        }

        // Optional zero-HDF5-lock live binary frame stream ($ECHO_STREAM_DIR/f{HHH}.bin or f{HHH}m{MM}.bin)
        if (!stream_dir_.empty() && stream_stride_ > 0) {
            const int st   = stream_stride_;
            const int ny_s = j.ny / st;
            const int nx_s = j.nx / st;
            if (ny_s > 0 && nx_s > 0) {
                const size_t n_s = static_cast<size_t>(ny_s) * nx_s;
                auto find_buf = [&](int vid) -> const std::vector<float>* {
                    if (vid < 0) return nullptr;
                    for (const auto& f : j.fields2d) {
                        if (f.first == vid) return &f.second;
                    }
                    return nullptr;
                };
                const std::vector<float>* src[7] = {
                    find_buf(v_dbz_mean_),    find_buf(v_precip_mean_), find_buf(v_t2m_mean_),
                    find_buf(v_q2m_mean_),    find_buf(v_wspd10m_mean_), find_buf(v_u500_mean_),
                    find_buf(v_v500_mean_)
                };
                std::vector<float> slab(n_s);
                const int total_min = std::max(0, static_cast<int>(std::lround(j.sim_time_s / 60.0)));
                const int hour_idx  = total_min / 60;
                const int min_rem   = total_min % 60;
                char fname[32];
                if (min_rem == 0) {
                    std::snprintf(fname, sizeof(fname), "f%03d.bin", hour_idx);
                } else {
                    std::snprintf(fname, sizeof(fname), "f%03dm%02d.bin", hour_idx, min_rem);
                }
                const std::string final_path = stream_dir_ + "/" + fname;
                const std::string tmp_path   = final_path + ".tmp";
                std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                if (ofs.is_open()) {
                    const int32_t hdr[6] = {0x45434853, 1, ny_s, nx_s, 8, hour_idx};
                    const float lead_sec = static_cast<float>(j.sim_time_s);
                    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
                    ofs.write(reinterpret_cast<const char*>(&lead_sec), sizeof(lead_sec));
                    for (int f = 0; f < 7; ++f) {
                        if (src[f] == nullptr || src[f]->size() < static_cast<size_t>(j.ny) * j.nx) {
                            std::fill(slab.begin(), slab.end(), -999.0f);
                        } else if (f == 0 || f == 1) {
                            // Max-pool dbz_comp & precip_total so sharp bands survive downsampling
                            const auto& b = *src[f];
                            for (int js = 0; js < ny_s; ++js) {
                                for (int is = 0; is < nx_s; ++is) {
                                    float best = -999.0f;
                                    bool any_valid = false;
                                    for (int dj = 0; dj < st; ++dj) {
                                        const size_t row = static_cast<size_t>(js * st + dj) * j.nx + is * st;
                                        for (int di = 0; di < st; ++di) {
                                            float v = b[row + di];
                                            if (std::isfinite(v) && v > -900.0f) {
                                                if (!any_valid || v > best) { best = v; any_valid = true; }
                                            }
                                        }
                                    }
                                    slab[static_cast<size_t>(js) * nx_s + is] = any_valid ? best : -999.0f;
                                }
                            }
                        } else {
                            const auto& b = *src[f];
                            for (int js = 0; js < ny_s; ++js) {
                                const size_t row = static_cast<size_t>(js * st) * j.nx;
                                for (int is = 0; is < nx_s; ++is) {
                                    float v = b[row + is * st];
                                    slab[static_cast<size_t>(js) * nx_s + is] = std::isfinite(v) ? v : -999.0f;
                                }
                            }
                        }
                        ofs.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                    }
                    if (stream_htopo_.size() == n_s) {
                        ofs.write(reinterpret_cast<const char*>(stream_htopo_.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                    } else {
                        std::fill(slab.begin(), slab.end(), -999.0f);
                        ofs.write(reinterpret_cast<const char*>(slab.data()), static_cast<std::streamsize>(n_s * sizeof(float)));
                    }
                    ofs.flush();
                    ofs.close();
                    if (ofs.good()) {
                        std::rename(tmp_path.c_str(), final_path.c_str());
                    }
                }
            }
        }
        async_write_ok_ = ok;
    });

    ++time_step_;
    return prev_ok;
#else
    (void)sim_time_s; (void)grid; (void)ref; (void)state; (void)diag;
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
    int vtsoil = -1, vqsoil = -1, vswe = -1, vtice = -1, vtskin = -1, vustar = -1;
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
    chk(nc_def_var(ncid, "tke", NC_FLOAT, 4, ds, &vtke));
    chk(nc_def_var(ncid, "precip_rain", NC_FLOAT, 3, d3, &vpr));
    chk(nc_def_var(ncid, "precip_ice", NC_FLOAT, 3, d3, &vpic));
    chk(nc_def_var(ncid, "t_soil", NC_FLOAT, 4, d4soil, &vtsoil));
    chk(nc_def_var(ncid, "q_soil", NC_FLOAT, 4, d4soil, &vqsoil));
    chk(nc_def_var(ncid, "snow_swe", NC_FLOAT, 3, d3, &vswe));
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

    auto put_v4 = [&](int vid, const View4D<Real>& v) {
        if (!ok) return;
        auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
        std::vector<float> buf(h.size());
        size_t idx = 0;
        for (int a = 0; a < h.extent_int(0); ++a)
            for (int b = 0; b < h.extent_int(1); ++b)
                for (int c = 0; c < h.extent_int(2); ++c)
                    for (int d = 0; d < h.extent_int(3); ++d)
                        buf[idx++] = static_cast<float>(h(a, b, c, d));
        chk(nc_put_var_float(ncid, vid, buf.data()));
    };
    auto put_v3 = [&](int vid, const View3D<Real>& v) {
        if (!ok) return;
        auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
        std::vector<float> buf(h.size());
        size_t idx = 0;
        for (int a = 0; a < h.extent_int(0); ++a)
            for (int b = 0; b < h.extent_int(1); ++b)
                for (int c = 0; c < h.extent_int(2); ++c)
                    buf[idx++] = static_cast<float>(h(a, b, c));
        chk(nc_put_var_float(ncid, vid, buf.data()));
    };

    put_v4(vu, state.u);     put_v4(vv, state.v);     put_v4(vw, state.w);
    put_v4(vth, state.theta_p); put_v4(vpi, state.pi_p);
    put_v4(vqv, state.qv);   put_v4(vqc, state.qc);   put_v4(vnc, state.nc);   put_v4(vqr, state.qr);
    put_v4(vnr, state.nr);   put_v4(vqi, state.qi);   put_v4(vqir, state.qir);
    put_v4(vbir, state.bir); put_v4(vni, state.ni);   put_v4(vtke, state.tke);
    put_v3(vpr, state.precip_rain); put_v3(vpic, state.precip_ice);
    put_v4(vtsoil, state.sfc.t_soil); put_v4(vqsoil, state.sfc.q_soil);
    put_v3(vswe, state.sfc.snow_swe); put_v3(vtice, state.sfc.t_ice);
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

        auto get_v4 = [&](const char* name, View4D<Real>& v) -> bool {
            std::vector<float> buf;
            if (!read_var_float_opt(ncid, name, buf) || buf.size() != v.size()) return false;
            auto h = Kokkos::create_mirror_view(v);
            size_t idx = 0;
            for (int a = 0; a < h.extent_int(0); ++a)
                for (int b = 0; b < h.extent_int(1); ++b)
                    for (int c = 0; c < h.extent_int(2); ++c)
                        for (int d = 0; d < h.extent_int(3); ++d)
                            h(a, b, c, d) = static_cast<Real>(buf[idx++]);
            Kokkos::deep_copy(v, h);
            return true;
        };
        auto get_v3 = [&](const char* name, View3D<Real>& v) -> bool {
            std::vector<float> buf;
            if (!read_var_float_opt(ncid, name, buf) || buf.size() != v.size()) return false;
            auto h = Kokkos::create_mirror_view(v);
            size_t idx = 0;
            for (int a = 0; a < h.extent_int(0); ++a)
                for (int b = 0; b < h.extent_int(1); ++b)
                    for (int c = 0; c < h.extent_int(2); ++c)
                        h(a, b, c) = static_cast<Real>(buf[idx++]);
            Kokkos::deep_copy(v, h);
            return true;
        };

        ok = get_v4("u", state.u) && get_v4("v", state.v) && get_v4("w", state.w) &&
             get_v4("theta_p", state.theta_p) && get_v4("pi_p", state.pi_p) &&
             get_v4("qv", state.qv) && get_v4("qc", state.qc) && get_v4("qr", state.qr) &&
             get_v4("nr", state.nr) && get_v4("qi", state.qi) && get_v4("qir", state.qir) &&
             get_v4("bir", state.bir) && get_v4("ni", state.ni) && get_v4("tke", state.tke) &&
             get_v3("precip_rain", state.precip_rain) && get_v3("precip_ice", state.precip_ice);
        // Optional 2-moment cloud droplet number & prognostic surface/soil/snow state (backward compatible)
        if (!get_v4("nc", state.nc)) {
            Kokkos::deep_copy(state.nc, Real(0.0));
        }
        (void)get_v4("t_soil", state.sfc.t_soil);
        (void)get_v4("q_soil", state.sfc.q_soil);
        (void)get_v3("snow_swe", state.sfc.snow_swe);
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

}  // namespace echo::io
