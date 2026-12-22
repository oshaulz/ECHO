#include "core/grid.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace echo {

namespace {

// Build a 1D uniform or C^2 quintic-smoothstep stretched axis (GEM/HRDPS style):
// Uniform fine spacing d0 inside the central core_frac, smoothly stretching to max_ratio * d0
// with zero 1st and 2nd derivative jump at both the core boundary and outer domain edge.
void build_horiz_axis(int n_int, int ng, double d0, bool stretch, double core_frac, double max_ratio,
                      View1D<Real>& face_pos, View1D<Real>& cell_pos,
                      View1D<Real>& d_cell, View1D<Real>& d_face,
                      View1D<Real>& inv_d_cell, View1D<Real>& inv_d_face,
                      View1D<Real>& inv_2d_cell,
                      HostView1D<Real>& h_inv_d_face_out, HostView1D<Real>& h_inv_2d_cell_out,
                      double& domain_len) {
    const int n_tot = n_int + 2 * ng;
    face_pos    = View1D<Real>("grid.face_pos", n_tot + 1);
    cell_pos    = View1D<Real>("grid.cell_pos", n_tot);
    d_cell      = View1D<Real>("grid.d_cell", n_tot);
    d_face      = View1D<Real>("grid.d_face", n_tot + 1);
    inv_d_cell  = View1D<Real>("grid.inv_d_cell", n_tot);
    inv_d_face  = View1D<Real>("grid.inv_d_face", n_tot + 1);
    inv_2d_cell = View1D<Real>("grid.inv_2d_cell", n_tot);

    std::vector<double> dc(static_cast<size_t>(n_tot), d0);
    const bool do_stretch = stretch && (max_ratio > 1.0 + 1.0e-6) && (n_int >= 8);
    if (do_stretch) {
        const double cf = std::max(0.10, std::min(0.95, core_frac));
        const double half_n = 0.5 * static_cast<double>(n_int);
        const double half_core = cf * half_n;
        const double wing = std::max(1.0, half_n - half_core);
        for (int k = 0; k < n_int; ++k) {
            double dist = std::abs((static_cast<double>(k) + 0.5) - half_n) - half_core;
            double s = std::max(0.0, std::min(1.0, dist / wing));
            // C^2 quintic smoothstep: w(0)=w'(0)=w''(0)=0 and w(1)=1, w'(1)=w''(1)=0
            double w = s * s * s * (10.0 + s * (-15.0 + 6.0 * s));
            dc[static_cast<size_t>(ng + k)] = d0 * (1.0 + (max_ratio - 1.0) * w);
        }
        // Mirror outermost interior spacing into ghost cells
        for (int g = 0; g < ng; ++g) {
            dc[static_cast<size_t>(g)] = dc[static_cast<size_t>(ng)];
            dc[static_cast<size_t>(ng + n_int + g)] = dc[static_cast<size_t>(ng + n_int - 1)];
        }
    }

    std::vector<double> xf(static_cast<size_t>(n_tot + 1), 0.0);
    for (int i = 0; i < n_tot; ++i) {
        xf[static_cast<size_t>(i + 1)] = xf[static_cast<size_t>(i)] + dc[static_cast<size_t>(i)];
    }
    const double mid = 0.5 * (xf[static_cast<size_t>(ng)] + xf[static_cast<size_t>(ng + n_int)]);
    domain_len = xf[static_cast<size_t>(ng + n_int)] - xf[static_cast<size_t>(ng)];
    for (int i = 0; i <= n_tot; ++i) xf[static_cast<size_t>(i)] -= mid;

    auto h_fp  = Kokkos::create_mirror_view(face_pos);
    auto h_cp  = Kokkos::create_mirror_view(cell_pos);
    auto h_dc  = Kokkos::create_mirror_view(d_cell);
    auto h_df  = Kokkos::create_mirror_view(d_face);
    auto h_idc  = Kokkos::create_mirror_view(inv_d_cell);
    auto h_idf  = Kokkos::create_mirror_view(inv_d_face);
    auto h_i2dc = Kokkos::create_mirror_view(inv_2d_cell);

    for (int i = 0; i <= n_tot; ++i) h_fp(i) = static_cast<Real>(xf[static_cast<size_t>(i)]);
    for (int i = 0; i < n_tot; ++i) {
        double xc = 0.5 * (xf[static_cast<size_t>(i)] + xf[static_cast<size_t>(i + 1)]);
        h_cp(i)  = static_cast<Real>(xc);
        h_dc(i)  = static_cast<Real>(dc[static_cast<size_t>(i)]);
        h_idc(i) = static_cast<Real>(1.0 / dc[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < n_tot; ++i) {
        int im = (i > 0) ? (i - 1) : 0;
        int ip = (i < n_tot - 1) ? (i + 1) : (n_tot - 1);
        double span = static_cast<double>(h_cp(ip)) - static_cast<double>(h_cp(im));
        h_i2dc(i) = (ip > im && span > 0.0) ? static_cast<Real>(1.0 / span) : Real(0.0);
    }
    for (int i = 0; i <= n_tot; ++i) {
        double df = (i == 0)
                        ? dc[0]
                        : ((i == n_tot) ? dc[static_cast<size_t>(n_tot - 1)]
                                        : 0.5 * (dc[static_cast<size_t>(i - 1)] + dc[static_cast<size_t>(i)]));
        h_df(i)  = static_cast<Real>(df);
        h_idf(i) = static_cast<Real>(1.0 / df);
    }

    Kokkos::deep_copy(face_pos, h_fp);
    Kokkos::deep_copy(cell_pos, h_cp);
    Kokkos::deep_copy(d_cell, h_dc);
    Kokkos::deep_copy(d_face, h_df);
    Kokkos::deep_copy(inv_d_cell, h_idc);
    Kokkos::deep_copy(inv_d_face, h_idf);
    Kokkos::deep_copy(inv_2d_cell, h_i2dc);
    h_inv_d_face_out  = h_idf;
    h_inv_2d_cell_out = h_i2dc;
}

}  // namespace

Grid::Grid(const GridConfig& config)
    : cfg(config),
      proj(config.ref_lat, config.ref_lon, config.truelat1, config.truelat2) {
    const int nx_t = cfg.nx_tot();
    const int ny_t = cfg.ny_tot();
    const int nz = cfg.nz;

    zeta_w  = View1D<Real>("grid.zeta_w", nz + 1);
    zeta_s  = View1D<Real>("grid.zeta_s", nz);
    dzeta_s = View1D<Real>("grid.dzeta_s", nz);
    dzeta_w = View1D<Real>("grid.dzeta_w", nz + 1);
    ones_s  = View1D<Real>("grid.ones_s", nz);
    b1_w    = View1D<Real>("grid.b1_w", nz + 1);
    b2_w    = View1D<Real>("grid.b2_w", nz + 1);
    b1_s    = View1D<Real>("grid.b1_s", nz);
    b2_s    = View1D<Real>("grid.b2_s", nz);
    db1_s   = View1D<Real>("grid.db1_s", nz);
    db2_s   = View1D<Real>("grid.db2_s", nz);
    db1_w   = View1D<Real>("grid.db1_w", nz + 1);
    db2_w   = View1D<Real>("grid.db2_w", nz + 1);
    jb1_s   = View1D<Real>("grid.jb1_s", nz);
    jb2_s   = View1D<Real>("grid.jb2_s", nz);

    h_topo   = View2D<Real>("grid.h_topo", ny_t, nx_t);
    h_topo1  = View2D<Real>("grid.h_topo1", ny_t, nx_t);
    h_topo2  = View2D<Real>("grid.h_topo2", ny_t, nx_t);
    sigma_h  = View2D<Real>("grid.sigma_h", ny_t, nx_t);
    lat      = View2D<Real>("grid.lat", ny_t, nx_t);
    lon      = View2D<Real>("grid.lon", ny_t, nx_t);
    msf      = View2D<Real>("grid.msf", ny_t, nx_t);
    coriolis = View2D<Real>("grid.coriolis", ny_t, nx_t);

    // 1. Build computational 1D stretched zeta levels
    h_zeta_w_  = Kokkos::create_mirror_view(zeta_w);
    h_zeta_s_  = Kokkos::create_mirror_view(zeta_s);
    h_dzeta_s_ = Kokkos::create_mirror_view(dzeta_s);
    h_dzeta_w_ = Kokkos::create_mirror_view(dzeta_w);
    h_ones_s_  = Kokkos::create_mirror_view(ones_s);
    auto& h_zw  = h_zeta_w_;
    auto& h_zs  = h_zeta_s_;
    auto& h_dzs = h_dzeta_s_;
    auto& h_dzw = h_dzeta_w_;

    const double stretch = std::max(1.0, cfg.dz_stretch);
    double blend_a = 1.0;
    const bool use_blended = (stretch > 1.01) && (nz > 1);
    if (use_blended) {
        const double eta1    = 1.0 / static_cast<double>(nz);
        const double dz_unif = cfg.z_top * eta1;
        const double dz_pow  = cfg.z_top * std::pow(eta1, stretch);
        double dz_floor = (cfg.z_top >= 12000.0)
                              ? std::max(25.0, std::min(50.0, 0.08 * dz_unif))
                              : std::min(50.0, 0.08 * dz_unif);
        dz_floor = std::min(dz_floor, dz_unif);
        if (dz_pow < dz_floor && dz_unif > dz_pow + 1.0e-12) {
            blend_a = std::max(0.0, std::min(1.0, (dz_unif - dz_floor) / (dz_unif - dz_pow)));
        }
    }
    for (int k = 0; k <= nz; ++k) {
        double eta = static_cast<double>(k) / static_cast<double>(nz);
        double z_val = use_blended
                           ? cfg.z_top * ((1.0 - blend_a) * eta + blend_a * std::pow(eta, stretch))
                           : cfg.z_top * std::pow(eta, stretch);
        h_zw(k) = static_cast<Real>(z_val);
    }
    for (int k = 0; k < nz; ++k) {
        h_zs(k)      = static_cast<Real>(0.5 * (h_zw(k) + h_zw(k + 1)));
        h_dzs(k)     = h_zw(k + 1) - h_zw(k);
        h_ones_s_(k) = Real(1.0);
    }
    h_dzw(0) = h_dzs(0);
    for (int k = 1; k < nz; ++k) {
        h_dzw(k) = h_zs(k) - h_zs(k - 1);
    }
    h_dzw(nz) = h_dzs(nz - 1);

    Kokkos::deep_copy(zeta_w, h_zw);
    Kokkos::deep_copy(zeta_s, h_zs);
    Kokkos::deep_copy(dzeta_s, h_dzs);
    Kokkos::deep_copy(dzeta_w, h_dzw);
    Kokkos::deep_copy(ones_s, h_ones_s_);

    // 1B. Build 1D horizontal axes (uniform or C^2 stretched GEM/HRDPS style)
    build_horiz_axis(cfg.nx, cfg.ng, cfg.dx, cfg.enable_horiz_stretch, cfg.core_frac_x,
                     cfg.outer_stretch_ratio, x_u, x_s, dx_s, dx_u, inv_dx_s, inv_dx_u, inv_2dx_s,
                     h_inv_dx_u_, h_inv_2dx_s_, domain_lx);
    build_horiz_axis(cfg.ny, cfg.ng, cfg.dy, cfg.enable_horiz_stretch && (cfg.ny > 1), cfg.core_frac_y,
                     cfg.outer_stretch_ratio, y_v, y_s, dy_s, dy_v, inv_dy_s, inv_dy_v, inv_2dy_s,
                     h_inv_dy_v_, h_inv_2dy_s_, domain_ly);

    // 2. Build 2D map projection coordinates, map-scale factors, and Coriolis at exact (x_s(i), y_s(j))
    auto h_lat = Kokkos::create_mirror_view(lat);
    auto h_lon = Kokkos::create_mirror_view(lon);
    auto h_msf = Kokkos::create_mirror_view(msf);
    auto h_cor = Kokkos::create_mirror_view(coriolis);
    auto h_xs  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, x_s);
    auto h_ys  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, y_s);

    for (int j = 0; j < ny_t; ++j) {
        double y_m = static_cast<double>(h_ys(j));
        for (int i = 0; i < nx_t; ++i) {
            double x_m = static_cast<double>(h_xs(i));
            double la = cfg.ref_lat, lo = cfg.ref_lon, m = 1.0, f = 0.0;
            proj.xy_to_latlon(x_m, y_m, la, lo, m, f);
            h_lat(j, i) = static_cast<Real>(la);
            h_lon(j, i) = static_cast<Real>(lo);
            h_msf(j, i) = cfg.enable_map_factors ? static_cast<Real>(m) : Real(1.0);
            h_cor(j, i) = cfg.enable_coriolis ? static_cast<Real>(f) : Real(0.0);
        }
    }

    Kokkos::deep_copy(lat, h_lat);
    Kokkos::deep_copy(lon, h_lon);
    Kokkos::deep_copy(msf, h_msf);
    Kokkos::deep_copy(coriolis, h_cor);

    // Default flat terrain; build 3D metrics
    Kokkos::deep_copy(h_topo, Real(0.0));
    rebuild_metrics();
}

void Grid::set_terrain(const HostView2D<Real>& h_host) {
    Kokkos::deep_copy(h_topo, h_host);
    rebuild_metrics();
}

void Grid::rebuild_metrics() {
    const int nx_t = cfg.nx_tot();
    const int ny_t = cfg.ny_tot();
    const int nz = cfg.nz;

    // Decompose terrain into smooth large-scale h1 and residual small-scale h2 for SLEVE
    auto h_h  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, h_topo);
    h_h1_ = Kokkos::create_mirror_view(h_topo1);
    h_h2_ = Kokkos::create_mirror_view(h_topo2);
    auto tmp  = HostView2D<Real>("grid.h_tmp", ny_t, nx_t);

    Kokkos::deep_copy(h_h1_, h_h);
    // 6-pass 2D binomial smoothing extracts smooth large-scale envelope h1
    for (int pass = 0; pass < 6; ++pass) {
        for (int j = 0; j < ny_t; ++j) {
            int jm = std::max(0, j - 1);
            int jp = std::min(ny_t - 1, j + 1);
            for (int i = 0; i < nx_t; ++i) {
                int im = std::max(0, i - 1);
                int ip = std::min(nx_t - 1, i + 1);
                tmp(j, i) = Real(0.25) * h_h1_(j, i) +
                            Real(0.125) * (h_h1_(j, im) + h_h1_(j, ip) + h_h1_(jm, i) + h_h1_(jp, i)) +
                            Real(0.0625) * (h_h1_(jm, im) + h_h1_(jm, ip) + h_h1_(jp, im) + h_h1_(jp, ip));
            }
        }
        Kokkos::deep_copy(h_h1_, tmp);
    }

    for (int j = 0; j < ny_t; ++j) {
        for (int i = 0; i < nx_t; ++i) {
            h_h2_(j, i) = h_h(j, i) - h_h1_(j, i);
        }
    }
    Kokkos::deep_copy(h_topo1, h_h1_);
    Kokkos::deep_copy(h_topo2, h_h2_);

    // Precompute high-pass subgrid terrain std-dev sigma_h [m] for Beljaars et al. (2004) TOFD
    // (subtracts local resolved 2 km plane slope (hx, hy) so resolved ramps are never double-counted;
    //  rebuilt automatically in Grid(), set_terrain(), and rebuild_metrics() so never stale).
    if (static_cast<int>(sigma_h.extent(0)) != ny_t || static_cast<int>(sigma_h.extent(1)) != nx_t) {
        sigma_h = View2D<Real>("grid.sigma_h", ny_t, nx_t);
    }
    auto h_sig = Kokkos::create_mirror_view(sigma_h);
    for (int jc = 0; jc < ny_t; ++jc) {
        const int jm = (jc > 0) ? (jc - 1) : 0;
        const int jp = (jc + 1 < ny_t) ? (jc + 1) : (ny_t - 1);
        for (int ic = 0; ic < nx_t; ++ic) {
            const int im = (ic > 0) ? (ic - 1) : 0;
            const int ip = (ic + 1 < nx_t) ? (ic + 1) : (nx_t - 1);
            const float h_c = static_cast<float>(h_h(jc, ic));
            if (h_c == 0.0f &&
                static_cast<float>(h_h(jm, ic)) == 0.0f && static_cast<float>(h_h(jp, ic)) == 0.0f &&
                static_cast<float>(h_h(jc, im)) == 0.0f && static_cast<float>(h_h(jc, ip)) == 0.0f &&
                static_cast<float>(h_h(jm, im)) == 0.0f && static_cast<float>(h_h(jm, ip)) == 0.0f &&
                static_cast<float>(h_h(jp, im)) == 0.0f && static_cast<float>(h_h(jp, ip)) == 0.0f) {
                h_sig(jc, ic) = Real(0.0);
                continue;
            }
            const float hx = (ip > im) ? ((static_cast<float>(h_h(jc, ip)) - static_cast<float>(h_h(jc, im))) /
                                          static_cast<float>(ip - im))
                                       : 0.0f;
            const float hy = (jp > jm) ? ((static_cast<float>(h_h(jp, ic)) - static_cast<float>(h_h(jm, ic))) /
                                          static_cast<float>(jp - jm))
                                       : 0.0f;
            float sum_r  = 0.0f;
            float sum_r2 = 0.0f;
            float r_min  = 0.0f;
            float r_max  = 0.0f;
            int n_pts = 0;
            for (int jj = jm; jj <= jp; ++jj) {
                const float dy_i = static_cast<float>(jj - jc);
                for (int ii = im; ii <= ip; ++ii) {
                    const float dx_i = static_cast<float>(ii - ic);
                    const float r = (static_cast<float>(h_h(jj, ii)) - h_c) - (hx * dx_i + hy * dy_i);
                    sum_r  += r;
                    sum_r2 += r * r;
                    if (r < r_min) r_min = r;
                    if (r > r_max) r_max = r;
                    ++n_pts;
                }
            }
            if (n_pts <= 1 || (r_max - r_min) < 1.0f) {
                h_sig(jc, ic) = Real(0.0);
            } else {
                const float inv_n  = 1.0f / static_cast<float>(n_pts);
                const float mean_r = sum_r * inv_n;
                const float var    = std::max(0.0f, sum_r2 * inv_n - mean_r * mean_r);
                h_sig(jc, ic)      = static_cast<Real>(std::sqrt(var));
            }
        }
    }
    Kokkos::deep_copy(sigma_h, h_sig);
    h_sigma_h_ = h_sig;
    rebuild_ogwd_index();

    // Precompute compact list of sloped interior columns (|grad h1| or |grad h2| >= 1e-6)
    // for zero-divergence PBL w_slope_project (skips 60-65% flat ocean/plains bit-identically;
    // 0 kernel launches on flat domains!).
    {
        const int ng_l = cfg.ng;
        const int ny_l = cfg.ny;
        const int nx_l = cfg.nx;
        const bool has_y_l = (ny_l > 1);
        std::vector<int> sj_vec;
        std::vector<int> si_vec;
        for (int j = ng_l; j < ng_l + ny_l; ++j) {
            const int jm = (j > 0) ? (j - 1) : 0;
            const int jp = (j < ny_t - 1) ? (j + 1) : (ny_t - 1);
            const float i2dy = (has_y_l && jp > jm) ? static_cast<float>(h_inv_2dy_s_(j)) : 0.0f;
            for (int i = ng_l; i < ng_l + nx_l; ++i) {
                const int im = (i > 0) ? (i - 1) : 0;
                const int ip = (i < nx_t - 1) ? (i + 1) : (nx_t - 1);
                const float i2dx = (ip > im) ? static_cast<float>(h_inv_2dx_s_(i)) : 0.0f;
                const float dh1_x = std::abs(static_cast<float>(h_h1_(j, ip) - h_h1_(j, im)) * i2dx);
                const float dh2_x = std::abs(static_cast<float>(h_h2_(j, ip) - h_h2_(j, im)) * i2dx);
                const float dh1_y = std::abs(static_cast<float>(h_h1_(jp, i) - h_h1_(jm, i)) * i2dy);
                const float dh2_y = std::abs(static_cast<float>(h_h2_(jp, i) - h_h2_(jm, i)) * i2dy);
                if (dh1_x >= 1.0e-6f || dh2_x >= 1.0e-6f || dh1_y >= 1.0e-6f || dh2_y >= 1.0e-6f) {
                    sj_vec.push_back(j);
                    si_vec.push_back(i);
                }
            }
        }
        n_sloped_cols = static_cast<int>(sj_vec.size());
        if (n_sloped_cols > 0) {
            sloped_j = View1D<int>("grid.sloped_j", n_sloped_cols);
            sloped_i = View1D<int>("grid.sloped_i", n_sloped_cols);
            auto h_sj = Kokkos::create_mirror_view(sloped_j);
            auto h_si = Kokkos::create_mirror_view(sloped_i);
            for (int s = 0; s < n_sloped_cols; ++s) {
                h_sj(s) = sj_vec[s];
                h_si(s) = si_vec[s];
            }
            Kokkos::deep_copy(sloped_j, h_sj);
            Kokkos::deep_copy(sloped_i, h_si);
        } else {
            sloped_j = View1D<int>();
            sloped_i = View1D<int>();
        }
    }

    // Build exact 1D SLEVE vertical decay basis tables (FP64 -> FP32, < 5 KB, 0 B/cell 3D arrays!)
    const double zt = cfg.z_top;
    const double s1 = cfg.sleve_s1;
    const double s2 = cfg.sleve_s2;
    const double inv_sinh1 = 1.0 / std::sinh(zt / s1);
    const double inv_sinh2 = 1.0 / std::sinh(zt / s2);

    h_b1_w_  = Kokkos::create_mirror_view(b1_w);
    h_b2_w_  = Kokkos::create_mirror_view(b2_w);
    h_b1_s_  = Kokkos::create_mirror_view(b1_s);
    h_b2_s_  = Kokkos::create_mirror_view(b2_s);
    h_db1_s_ = Kokkos::create_mirror_view(db1_s);
    h_db2_s_ = Kokkos::create_mirror_view(db2_s);
    h_db1_w_ = Kokkos::create_mirror_view(db1_w);
    h_db2_w_ = Kokkos::create_mirror_view(db2_w);
    h_jb1_s_ = Kokkos::create_mirror_view(jb1_s);
    h_jb2_s_ = Kokkos::create_mirror_view(jb2_s);

    std::vector<double> b1w_d(static_cast<size_t>(nz + 1)), b2w_d(static_cast<size_t>(nz + 1));
    std::vector<double> b1s_d(static_cast<size_t>(nz)), b2s_d(static_cast<size_t>(nz));
    for (int k = 0; k <= nz; ++k) {
        const double zt_k = static_cast<double>(h_zeta_w_(k));
        b1w_d[k] = std::sinh((zt - zt_k) / s1) * inv_sinh1;
        b2w_d[k] = std::sinh((zt - zt_k) / s2) * inv_sinh2;
        h_b1_w_(k) = static_cast<Real>(b1w_d[k]);
        h_b2_w_(k) = static_cast<Real>(b2w_d[k]);
    }
    for (int k = 0; k < nz; ++k) {
        b1s_d[k] = 0.5 * (b1w_d[k] + b1w_d[k + 1]);
        b2s_d[k] = 0.5 * (b2w_d[k] + b2w_d[k + 1]);
        const double db1 = b1w_d[k + 1] - b1w_d[k];
        const double db2 = b2w_d[k + 1] - b2w_d[k];
        const double dzet = static_cast<double>(h_dzeta_s_(k));
        h_b1_s_(k)  = static_cast<Real>(b1s_d[k]);
        h_b2_s_(k)  = static_cast<Real>(b2s_d[k]);
        h_db1_s_(k) = static_cast<Real>(db1);
        h_db2_s_(k) = static_cast<Real>(db2);
        h_jb1_s_(k) = static_cast<Real>(db1 / dzet);
        h_jb2_s_(k) = static_cast<Real>(db2 / dzet);
    }
    h_db1_w_(0) = h_db1_s_(0);
    h_db2_w_(0) = h_db2_s_(0);
    for (int k = 1; k < nz; ++k) {
        h_db1_w_(k) = static_cast<Real>(b1s_d[k] - b1s_d[k - 1]);
        h_db2_w_(k) = static_cast<Real>(b2s_d[k] - b2s_d[k - 1]);
    }
    h_db1_w_(nz) = h_db1_s_(nz - 1);
    h_db2_w_(nz) = h_db2_s_(nz - 1);

    Kokkos::deep_copy(b1_w, h_b1_w_);
    Kokkos::deep_copy(b2_w, h_b2_w_);
    Kokkos::deep_copy(b1_s, h_b1_s_);
    Kokkos::deep_copy(b2_s, h_b2_s_);
    Kokkos::deep_copy(db1_s, h_db1_s_);
    Kokkos::deep_copy(db2_s, h_db2_s_);
    Kokkos::deep_copy(db1_w, h_db1_w_);
    Kokkos::deep_copy(db2_w, h_db2_w_);
    Kokkos::deep_copy(jb1_s, h_jb1_s_);
    Kokkos::deep_copy(jb2_s, h_jb2_s_);

    // Bind zero-VRAM device SLEVE functors
    z_w  = {zeta_w,  b1_w,  b2_w,  h_topo1, h_topo2};
    z_s  = {zeta_s,  b1_s,  b2_s,  h_topo1, h_topo2};
    dz_s = {dzeta_s, db1_s, db2_s, h_topo1, h_topo2};
    dz_w = {dzeta_w, db1_w, db2_w, h_topo1, h_topo2};
    jac  = {ones_s,  jb1_s, jb2_s, h_topo1, h_topo2};
    gx_u = {b1_s, b2_s, inv_dx_u,  h_topo1, h_topo2, nx_t, true};
    gy_v = {b1_s, b2_s, inv_dy_v,  h_topo1, h_topo2, ny_t, true};
    gx_w = {b1_w, b2_w, inv_2dx_s, h_topo1, h_topo2, nx_t, false};
    gy_w = {b1_w, b2_w, inv_2dy_s, h_topo1, h_topo2, ny_t, false};

    Kokkos::fence();
}

void Grid::rebuild_ogwd_index() {
    const int ng_l = cfg.ng;
    const int ny_l = cfg.ny;
    const int nx_l = cfg.nx;
    const int nz_l = cfg.nz;
    const bool has_y_l = (ny_l > 1);

    h_sigma_h_ = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, sigma_h);

    std::vector<int> cj_vec, ci_vec;
    std::vector<int> uj_vec, ui_vec;
    std::vector<int> vj_vec, vi_vec;

    for (int j = ng_l; j < ng_l + ny_l; ++j) {
        for (int i = ng_l; i < ng_l + nx_l; ++i) {
            if (static_cast<float>(h_sigma_h_(j, i)) > 10.0f) {
                cj_vec.push_back(j);
                ci_vec.push_back(i);
            }
        }
        for (int i = ng_l; i < ng_l + nx_l + 1; ++i) {
            const float sig_u = 0.5f * (static_cast<float>(h_sigma_h_(j, i - 1)) +
                                        static_cast<float>(h_sigma_h_(j, i)));
            if (sig_u > 10.0f) {
                uj_vec.push_back(j);
                ui_vec.push_back(i);
            }
        }
    }
    if (has_y_l) {
        for (int j = ng_l; j < ng_l + ny_l + 1; ++j) {
            for (int i = ng_l; i < ng_l + nx_l; ++i) {
                const float sig_v = 0.5f * (static_cast<float>(h_sigma_h_(j - 1, i)) +
                                            static_cast<float>(h_sigma_h_(j, i)));
                if (sig_v > 10.0f) {
                    vj_vec.push_back(j);
                    vi_vec.push_back(i);
                }
            }
        }
    }

    n_ogwd_cols   = static_cast<int>(cj_vec.size());
    n_ogwd_u_cols = static_cast<int>(uj_vec.size());
    n_ogwd_v_cols = static_cast<int>(vj_vec.size());
    has_ogwd      = (n_ogwd_u_cols > 0 || n_ogwd_v_cols > 0);

    auto upload_list = [](const char* lj, const char* li,
                          const std::vector<int>& vj, const std::vector<int>& vi,
                          View1D<int>& dj, View1D<int>& di) {
        const int n = static_cast<int>(vj.size());
        if (n > 0) {
            dj = View1D<int>(lj, n);
            di = View1D<int>(li, n);
            auto hj = Kokkos::create_mirror_view(dj);
            auto hi = Kokkos::create_mirror_view(di);
            for (int s = 0; s < n; ++s) {
                hj(s) = vj[static_cast<size_t>(s)];
                hi(s) = vi[static_cast<size_t>(s)];
            }
            Kokkos::deep_copy(dj, hj);
            Kokkos::deep_copy(di, hi);
        } else {
            dj = View1D<int>();
            di = View1D<int>();
        }
    };

    upload_list("grid.ogwd_j",   "grid.ogwd_i",   cj_vec, ci_vec, ogwd_j,   ogwd_i);
    upload_list("grid.ogwd_u_j", "grid.ogwd_u_i", uj_vec, ui_vec, ogwd_u_j, ogwd_u_i);
    upload_list("grid.ogwd_v_j", "grid.ogwd_v_i", vj_vec, vi_vec, ogwd_v_j, ogwd_v_i);

    ogwd_bands.clear();
    ogwd_max_band_u_cols = 0;
    if (!has_ogwd) return;

    // Cap compact u_new buffer at ~32 MiB (1 single band whenever n_ogwd_u_cols <= ~140k at nz=60,
    // which means just 3 compact mountain-only launches total; huge continental grids use <= 6-8 bands).
    const size_t bytes_per_col = static_cast<size_t>(std::max(1, nz_l)) * sizeof(Real);
    const int max_band_cols = std::max(
        nx_l + 1,
        static_cast<int>((32u * 1024u * 1024u) / bytes_per_col));

    if (n_ogwd_u_cols <= max_band_cols) {
        OgwdBand band;
        band.j0 = ng_l;
        band.j1 = ng_l + ny_l;
        band.u_begin = 0;
        band.u_end = n_ogwd_u_cols;
        band.v_begin = 0;
        band.v_end = n_ogwd_v_cols;
        band.next_needs_seam = false;
        ogwd_bands.push_back(band);
        ogwd_max_band_u_cols = n_ogwd_u_cols;
        return;
    }

    int u_pos = 0;
    int v_pos = 0;
    int j_cur = ng_l;
    while (j_cur < ng_l + ny_l) {
        const int j0 = j_cur;
        const int u_begin = u_pos;
        const int v_begin = v_pos;
        int u_cnt = 0;
        while (j_cur < ng_l + ny_l) {
            int row_u_end = u_pos;
            while (row_u_end < n_ogwd_u_cols && uj_vec[static_cast<size_t>(row_u_end)] == j_cur) {
                ++row_u_end;
            }
            const int row_u_cnt = row_u_end - u_pos;
            if (j_cur > j0 && (u_cnt + row_u_cnt) > max_band_cols) break;
            u_pos = row_u_end;
            u_cnt += row_u_cnt;
            ++j_cur;
        }
        const int j1 = j_cur;
        const bool is_last = (j1 == ng_l + ny_l);
        const int v_j_limit = is_last ? (ng_l + ny_l + 1) : j1;
        while (v_pos < n_ogwd_v_cols && vj_vec[static_cast<size_t>(v_pos)] < v_j_limit) {
            ++v_pos;
        }
        OgwdBand band;
        band.j0 = j0;
        band.j1 = j1;
        band.u_begin = u_begin;
        band.u_end = u_pos;
        band.v_begin = v_begin;
        band.v_end = v_pos;
        band.next_needs_seam = (!is_last && v_pos < n_ogwd_v_cols &&
                                vj_vec[static_cast<size_t>(v_pos)] == j1);
        ogwd_bands.push_back(band);
        if (u_cnt > ogwd_max_band_u_cols) ogwd_max_band_u_cols = u_cnt;
    }
}

}  // namespace echo
