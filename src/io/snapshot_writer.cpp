#include "io/snapshot_writer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace echo::io {

Diagnostics compute_diagnostics(const Grid& grid, const ReferenceState& ref,
                                const State& state, int member) {
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const double dA = grid.cfg.dx * grid.cfg.dy;

    auto w = state.w;
    auto u = state.u;
    auto thp = state.theta_p;
    auto qv = state.qv;
    auto qc = state.qc;
    auto qr = state.qr;
    auto qi = state.qi;
    auto pr_r = state.precip_rain;
    auto pr_i = state.precip_ice;
    auto rho_bar = ref.rho_bar;
    auto dz_s = grid.dz_s;

    Diagnostics diag{};

    Kokkos::parallel_reduce(
        "diag.max_w",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz + 1, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = Kokkos::abs(static_cast<double>(w(member, k, j, i)));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_abs_w));

    Kokkos::parallel_reduce(
        "diag.max_u",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = Kokkos::abs(static_cast<double>(u(member, k, j, i)));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_abs_u));

    Kokkos::parallel_reduce(
        "diag.min_th",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmin) {
            double v = static_cast<double>(thp(member, k, j, i));
            if (v < lmin) lmin = v;
        },
        Kokkos::Min<double>(diag.min_theta_p));

    Kokkos::parallel_reduce(
        "diag.max_th",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = static_cast<double>(thp(member, k, j, i));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_theta_p));

    Kokkos::parallel_reduce(
        "diag.max_qc",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = static_cast<double>(qc(member, k, j, i));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_qc));

    Kokkos::parallel_reduce(
        "diag.max_qr",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = static_cast<double>(qr(member, k, j, i));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_qr));

    Kokkos::parallel_reduce(
        "diag.max_qi",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lmax) {
            double v = static_cast<double>(qi(member, k, j, i));
            if (v > lmax) lmax = v;
        },
        Kokkos::Max<double>(diag.max_qi));

    Kokkos::parallel_reduce(
        "diag.water_mass",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<3>>({0, ng, ng}, {nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int k, int j, int i, double& lsum) {
            double qt = static_cast<double>(qv(member, k, j, i)) +
                        static_cast<double>(qc(member, k, j, i)) +
                        static_cast<double>(qr(member, k, j, i)) +
                        static_cast<double>(qi(member, k, j, i));
            lsum += qt * static_cast<double>(rho_bar(k, j, i)) *
                    static_cast<double>(dz_s(k, j, i)) * dA;
        },
        diag.total_water_mass);

    Kokkos::parallel_reduce(
        "diag.precip_mass",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i, double& lsum) {
            lsum += (static_cast<double>(pr_r(member, j, i)) +
                     static_cast<double>(pr_i(member, j, i))) * dA;
        },
        diag.total_precip_mass);

    return diag;
}

bool write_netcdf_snapshot(const std::string& path, const Grid& grid,
                           const State& state, double sim_time_s, int member) {
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    int ncid = 0;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) {
        return false;
    }

    int dim_z = 0, dim_y = 0, dim_x = 0;
    nc_def_dim(ncid, "z", nz, &dim_z);
    nc_def_dim(ncid, "y", ny, &dim_y);
    nc_def_dim(ncid, "x", nx, &dim_x);

    int dims3[3] = {dim_z, dim_y, dim_x};
    int dims2[2] = {dim_y, dim_x};

    int v_th = 0, v_w = 0, v_qv = 0, v_qc = 0, v_qr = 0, v_qi = 0, v_pr = 0;
    nc_def_var(ncid, "theta_p", NC_FLOAT, 3, dims3, &v_th);
    nc_def_var(ncid, "w", NC_FLOAT, 3, dims3, &v_w);
    nc_def_var(ncid, "qv", NC_FLOAT, 3, dims3, &v_qv);
    nc_def_var(ncid, "qc", NC_FLOAT, 3, dims3, &v_qc);
    nc_def_var(ncid, "qr", NC_FLOAT, 3, dims3, &v_qr);
    nc_def_var(ncid, "qi", NC_FLOAT, 3, dims3, &v_qi);
    nc_def_var(ncid, "precip_total", NC_FLOAT, 2, dims2, &v_pr);
    nc_put_att_double(ncid, NC_GLOBAL, "sim_time_s", NC_DOUBLE, 1, &sim_time_s);
    nc_enddef(ncid);

    auto h_th = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_w  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
    auto h_qv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_qr = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_qi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    auto h_pr = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.precip_rain);
    auto h_pi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.precip_ice);

    std::vector<float> buf3(static_cast<size_t>(nz) * ny * nx);
    auto write3d = [&](int varid, auto& hv, bool avg_w) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    size_t idx = (static_cast<size_t>(k) * ny + j) * nx + i;
                    buf3[idx] = avg_w ? 0.5f * (hv(member, k, j + ng, i + ng) +
                                                hv(member, k + 1, j + ng, i + ng))
                                      : hv(member, k, j + ng, i + ng);
                }
            }
        }
        nc_put_var_float(ncid, varid, buf3.data());
    };

    write3d(v_th, h_th, false);
    write3d(v_w, h_w, true);
    write3d(v_qv, h_qv, false);
    write3d(v_qc, h_qc, false);
    write3d(v_qr, h_qr, false);
    write3d(v_qi, h_qi, false);

    std::vector<float> buf2(static_cast<size_t>(ny) * nx);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            buf2[static_cast<size_t>(j) * nx + i] =
                h_pr(member, j + ng, i + ng) + h_pi(member, j + ng, i + ng);
        }
    }
    nc_put_var_float(ncid, v_pr, buf2.data());
    nc_close(ncid);
    return true;
#else
    (void)path; (void)grid; (void)state; (void)sim_time_s; (void)member;
    return false;
#endif
}

}  // namespace echo::io
