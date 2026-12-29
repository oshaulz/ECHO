#pragma once

#include "core/map_projection.hpp"
#include "core/types.hpp"
#include <vector>

namespace echo {

// Branchless 2-FMA on-the-fly SLEVE metric field:
//   f(k, j, i) = c0(k) + h1(j, i) * b1(k) + h2(j, i) * b2(k)
// Eliminates 36 B/cell of 3D geometry views (1D arrays fit in L1; 2D h1/h2 in L2).
template <typename View1DT, typename View2DT>
struct SleveLinearField {
    View1DT c0;
    View1DT b1;
    View1DT b2;
    View2DT h1;
    View2DT h2;

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        return c0(k) + h1(j, i) * b1(k) + h2(j, i) * b2(k);
    }
};

// On-the-fly SLEVE x-slope field for gx_u (staggered=true) and gx_w (staggered=false)
template <typename View1DT, typename View2DT>
struct SleveSlopeXField {
    View1DT b1;
    View1DT b2;
    View1DT inv_dx;
    View2DT h1;
    View2DT h2;
    int nx_t = 0;
    bool staggered = true;

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        const int im = (i > 0) ? (i - 1) : 0;
        const int ip = staggered ? ((i < nx_t) ? i : (nx_t - 1))
                                 : ((i < nx_t - 1) ? (i + 1) : (nx_t - 1));
        if (ip <= im) return Real(0.0);
        return ((h1(j, ip) - h1(j, im)) * b1(k) + (h2(j, ip) - h2(j, im)) * b2(k)) * inv_dx(i);
    }
};

// On-the-fly SLEVE y-slope field for gy_v (staggered=true) and gy_w (staggered=false)
template <typename View1DT, typename View2DT>
struct SleveSlopeYField {
    View1DT b1;
    View1DT b2;
    View1DT inv_dy;
    View2DT h1;
    View2DT h2;
    int ny_t = 0;
    bool staggered = true;

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        const int jm = (j > 0) ? (j - 1) : 0;
        const int jp = staggered ? ((j < ny_t) ? j : (ny_t - 1))
                                 : ((j < ny_t - 1) ? (j + 1) : (ny_t - 1));
        if (jp <= jm) return Real(0.0);
        return ((h1(jp, i) - h1(jm, i)) * b1(k) + (h2(jp, i) - h2(jm, i)) * b2(k)) * inv_dy(j);
    }
};

// Manages the 3D Arakawa C-grid / Charney-Phillips SLEVE terrain-following geometry
struct Grid {
    using MetricView     = SleveLinearField<View1D<Real>, View2D<Real>>;
    using HostMetricView = SleveLinearField<HostView1D<Real>, HostView2D<Real>>;
    using SlopeXView     = SleveSlopeXField<View1D<Real>, View2D<Real>>;
    using HostSlopeXView = SleveSlopeXField<HostView1D<Real>, HostView2D<Real>>;
    using SlopeYView     = SleveSlopeYField<View1D<Real>, View2D<Real>>;
    using HostSlopeYView = SleveSlopeYField<HostView1D<Real>, HostView2D<Real>>;

    GridConfig cfg;
    LambertConformalProjection proj;

    // 1D computational vertical coordinates zeta in [0, z_top]
    View1D<Real> zeta_w;   // (nz + 1) half-levels (w points)
    View1D<Real> zeta_s;   // (nz)     full-levels (scalar points)
    View1D<Real> dzeta_s;  // (nz)     zeta_w(k+1) - zeta_w(k)
    View1D<Real> dzeta_w;  // (nz + 1) distance between adjacent scalar levels

    // 1D SLEVE vertical decay basis tables (total < 5 KB, 100% L1-resident)
    View1D<Real> ones_s;   // (nz)     constant 1.0 for branchless jac
    View1D<Real> b1_w, b2_w;      // (nz + 1) SLEVE decay factors at w-levels
    View1D<Real> b1_s, b2_s;      // (nz)     0.5 * (b_w(k) + b_w(k+1))
    View1D<Real> db1_s, db2_s;    // (nz)     b_w(k+1) - b_w(k)
    View1D<Real> db1_w, db2_w;    // (nz + 1) b_s(k) - b_s(k-1)
    View1D<Real> jb1_s, jb2_s;    // (nz)     db_s(k) / dzeta_s(k)

    // 1D horizontal coordinates & spacings (uniform when enable_horiz_stretch == false; C^2 stretched otherwise)
    View1D<Real> x_u;       // (nx_tot + 1) u-face x coordinate [m] centered at 0
    View1D<Real> x_s;       // (nx_tot)     scalar-cell x coordinate [m]
    View1D<Real> dx_s;      // (nx_tot)     cell width x_u(i+1) - x_u(i) [m]
    View1D<Real> dx_u;      // (nx_tot + 1) u-face spacing x_s(i) - x_s(i-1) [m]
    View1D<Real> inv_dx_s;  // (nx_tot)     1 / dx_s(i) [m^-1]
    View1D<Real> inv_dx_u;  // (nx_tot + 1) 1 / dx_u(i) [m^-1]
    View1D<Real> inv_2dx_s; // (nx_tot)     1 / (x_s(ip) - x_s(im)) for centered gx_w [m^-1]

    View1D<Real> y_v;       // (ny_tot + 1) v-face y coordinate [m] centered at 0
    View1D<Real> y_s;       // (ny_tot)     scalar-cell y coordinate [m]
    View1D<Real> dy_s;      // (ny_tot)     cell width y_v(j+1) - y_v(j) [m]
    View1D<Real> dy_v;      // (ny_tot + 1) v-face spacing y_s(j) - y_s(j-1) [m]
    View1D<Real> inv_dy_s;  // (ny_tot)     1 / dy_s(j) [m^-1]
    View1D<Real> inv_dy_v;  // (ny_tot + 1) 1 / dy_v(j) [m^-1]
    View1D<Real> inv_2dy_s; // (ny_tot)     1 / (y_s(jp) - y_s(jm)) for centered gy_w [m^-1]

    double domain_lx = 0.0; // Total interior x length x_u(ng + nx) - x_u(ng) [m]
    double domain_ly = 0.0; // Total interior y length y_v(ng + ny) - y_v(ng) [m]

    // 2D static surface geography (ny_tot, nx_tot)
    View2D<Real> h_topo;   // Total terrain height [m]
    View2D<Real> h_topo1;  // Large-scale SLEVE terrain component [m]
    View2D<Real> h_topo2;  // Small-scale SLEVE terrain component [m]
    View2D<Real> sigma_h;  // Cached high-pass subgrid terrain std-dev [m] for Beljaars (2004) TOFD
    View2D<Real> lat;      // Latitude [deg]
    View2D<Real> lon;      // Longitude [deg]
    View2D<Real> msf;      // Map scale factor m (1.0 if disabled)
    View2D<Real> coriolis; // Coriolis parameter f [s^-1] (0.0 if disabled)

    // Precomputed compact list of sloped interior columns (|grad h1| or |grad h2| >= 1e-6)
    // for zero-divergence PBL terrain w-slope projection (0 launches on flat domains)
    View1D<int> sloped_j;  // (n_sloped_cols) global j in [ng, ng + ny)
    View1D<int> sloped_i;  // (n_sloped_cols) global i in [ng, ng + nx)
    int n_sloped_cols = 0;

    // Precomputed compact lists of mountain-only OGWD columns (sigma_h > 10 m) for
    // zero-divergence, zero-sync Lott-Miller OGWD (0 B slab & 0 launches when !has_ogwd).
    struct OgwdBand {
        int j0 = 0;       // First interior u-row in band
        int j1 = 0;       // One-past-last interior u-row in band
        int u_begin = 0;  // Start index in ogwd_u_{j,i}
        int u_end = 0;    // End index in ogwd_u_{j,i}
        int v_begin = 0;  // Start index in ogwd_v_{j,i}
        int v_end = 0;    // End index in ogwd_v_{j,i}
        bool next_needs_seam = false;  // True if next band has v-faces on row j == j1
    };
    View1D<int> ogwd_j;    // (n_ogwd_cols)   interior cell j with sigma_h(j, i) > 10 m
    View1D<int> ogwd_i;    // (n_ogwd_cols)   interior cell i with sigma_h(j, i) > 10 m
    int n_ogwd_cols = 0;
    View1D<int> ogwd_u_j;  // (n_ogwd_u_cols) u-face j in [ng, ng + ny) with sig_u > 10 m
    View1D<int> ogwd_u_i;  // (n_ogwd_u_cols) u-face i in [ng, ng + nx + 1)
    int n_ogwd_u_cols = 0;
    View1D<int> ogwd_v_j;  // (n_ogwd_v_cols) v-face j in [ng, ng + ny + 1) with sig_v > 10 m
    View1D<int> ogwd_v_i;  // (n_ogwd_v_cols) v-face i in [ng, ng + nx)
    int n_ogwd_v_cols = 0;
    bool has_ogwd = false;
    std::vector<OgwdBand> ogwd_bands;
    int ogwd_max_band_u_cols = 0;
    HostView2D<Real> h_sigma_h_;

    // Zero-VRAM on-the-fly 3D SLEVE physical heights & metric functors (same operator()(k,j,i) API!)
    MetricView z_w;      // (nz + 1, ny_tot, nx_tot) physical height of w-levels [m]
    MetricView z_s;      // (nz,     ny_tot, nx_tot) physical height of scalar-levels [m]
    MetricView dz_s;     // (nz,     ny_tot, nx_tot) physical cell thickness z_w(k+1) - z_w(k)
    MetricView dz_w;     // (nz + 1, ny_tot, nx_tot) physical distance z_s(k) - z_s(k-1)
    MetricView jac;      // (nz,     ny_tot, nx_tot) metric Jacobian J = dz/dzeta
    SlopeXView gx_u;     // (nz,     ny_tot, nx_tot + 1) (dz/dx)_zeta at u-faces
    SlopeYView gy_v;     // (nz,     ny_tot + 1, nx_tot) (dz/dy)_zeta at v-faces
    SlopeXView gx_w;     // (nz + 1, ny_tot, nx_tot) (dz/dx)_zeta at w-levels
    SlopeYView gy_w;     // (nz + 1, ny_tot, nx_tot) (dz/dy)_zeta at w-levels

    // Cached host mirrors of 1D basis + 2D (h_topo1, h_topo2) for zero-allocation host_z_s() etc.
    HostView1D<Real> h_zeta_w_, h_zeta_s_, h_dzeta_s_, h_dzeta_w_, h_ones_s_;
    HostView1D<Real> h_b1_w_, h_b2_w_, h_b1_s_, h_b2_s_, h_db1_s_, h_db2_s_;
    HostView1D<Real> h_db1_w_, h_db2_w_, h_jb1_s_, h_jb2_s_;
    HostView1D<Real> h_inv_dx_u_, h_inv_2dx_s_, h_inv_dy_v_, h_inv_2dy_s_;
    HostView2D<Real> h_h1_, h_h2_;

    HostMetricView host_z_w()  const { return {h_zeta_w_,  h_b1_w_,  h_b2_w_,  h_h1_, h_h2_}; }
    HostMetricView host_z_s()  const { return {h_zeta_s_,  h_b1_s_,  h_b2_s_,  h_h1_, h_h2_}; }
    HostMetricView host_dz_s() const { return {h_dzeta_s_, h_db1_s_, h_db2_s_, h_h1_, h_h2_}; }
    HostMetricView host_dz_w() const { return {h_dzeta_w_, h_db1_w_, h_db2_w_, h_h1_, h_h2_}; }
    HostMetricView host_jac()  const { return {h_ones_s_,  h_jb1_s_, h_jb2_s_, h_h1_, h_h2_}; }
    HostSlopeXView host_gx_u() const { return {h_b1_s_, h_b2_s_, h_inv_dx_u_,  h_h1_, h_h2_, cfg.nx_tot(), true}; }
    HostSlopeYView host_gy_v() const { return {h_b1_s_, h_b2_s_, h_inv_dy_v_,  h_h1_, h_h2_, cfg.ny_tot(), true}; }
    HostSlopeXView host_gx_w() const { return {h_b1_w_, h_b2_w_, h_inv_2dx_s_, h_h1_, h_h2_, cfg.nx_tot(), false}; }
    HostSlopeYView host_gy_w() const { return {h_b1_w_, h_b2_w_, h_inv_2dy_s_, h_h1_, h_h2_, cfg.ny_tot(), false}; }

    Grid() = default;
    explicit Grid(const GridConfig& config);

    // Set terrain height from host 2D array (ny_tot, nx_tot) and rebuild SLEVE 2D/1D metrics
    void set_terrain(const HostView2D<Real>& h_host);

    // Rebuild SLEVE 2D terrain split & 1D basis metrics from current h_topo
    void rebuild_metrics();

    // Rebuild cached mountain-only OGWD compact index lists & bands from current sigma_h
    void rebuild_ogwd_index();

    // Device-inline on-the-fly analytic SLEVE height z(zeta, h1, h2) and metric Jacobian dz/dzeta
    ECHO_INLINE static Real eval_sleve_z(Real zeta, Real z_top, Real h1, Real h2,
                                         Real inv_s1, Real inv_s2,
                                         Real inv_sinh1, Real inv_sinh2) {
        Real b1 = Kokkos::sinh((z_top - zeta) * inv_s1) * inv_sinh1;
        Real b2 = Kokkos::sinh((z_top - zeta) * inv_s2) * inv_sinh2;
        return zeta + h1 * b1 + h2 * b2;
    }

    ECHO_INLINE static Real eval_sleve_jac(Real zeta, Real z_top, Real h1, Real h2,
                                           Real inv_s1, Real inv_s2,
                                           Real inv_sinh1, Real inv_sinh2) {
        Real db1 = -Kokkos::cosh((z_top - zeta) * inv_s1) * inv_s1 * inv_sinh1;
        Real db2 = -Kokkos::cosh((z_top - zeta) * inv_s2) * inv_s2 * inv_sinh2;
        return Real(1.0) + h1 * db1 + h2 * db2;
    }
};

}  // namespace echo
