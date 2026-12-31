#pragma once

#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_helmholtz_3d.hpp"
#include "ensemble/letkf.hpp"

#include <cmath>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. Exact ECHO_INLINE Horizontal-SO(2) Polar Decomposition & Velocity Morphing
//    (GALE Section 2.4, Eq. 15)
//      R_h = (D_h phi_h) (D_h phi_h^T D_h phi_h)^{-1/2} in SO(2)
//      u_tilde_h(x) = R_h(x) u_h(phi^{-1}(x)),  w_tilde(x) = w(phi^{-1}(x))
// =============================================================================

// Exact closed-form 2x2 polar decomposition for orientation-preserving F = [[f00, f01], [f10, f11]]:
//   R_h = [[cos_th, -sin_th], [sin_th, cos_th]] in SO(2)
// Satisfies ||R_h^T R_h - I||_F < 1e-15, det(R_h) = +1, and R_h^T F symmetric positive-definite.
ECHO_INLINE void polar_decompose_so2(double f00, double f01, double f10, double f11,
                                     double& cos_th, double& sin_th) {
    const double a = f00 + f11;
    const double b = f10 - f01;
    const double s = Kokkos::sqrt(a * a + b * b);
    if (s > 1.0e-30) {
        const double inv_s = 1.0 / s;
        cos_th = a * inv_s;
        sin_th = b * inv_s;
    } else {
        cos_th = 1.0;
        sin_th = 0.0;
    }
}

// Horizontal-SO(2) velocity rotation: preserves |u_h| strictly and NEVER tilts u_h into w!
ECHO_INLINE void morph_velocity_so2(double cos_th, double sin_th,
                                    double u_in, double v_in, double w_in,
                                    double& u_out, double& v_out, double& w_out) {
    u_out = cos_th * u_in - sin_th * v_in;
    v_out = sin_th * u_in + cos_th * v_in;
    w_out = w_in;
}

// =============================================================================
// Device-callable (KOKKOS_INLINE_FUNCTION) Horizontal Morph & Bicubic Helpers
// =============================================================================

ECHO_INLINE double wrap_or_clamp_da(double coord, double length, bool periodic) {
    if (length <= 0.0) return 0.0;
    if (periodic) {
        double r = coord - length * Kokkos::floor(coord / length);
        if (r < 0.0) r += length;
        if (r >= length) r = 0.0;
        return r;
    }
    return Kokkos::max(0.0, Kokkos::min(length - 1.0e-6, coord));
}

ECHO_INLINE int wrap_or_clamp_i(int idx, int n, bool periodic) {
    if (n <= 1) return 0;
    if (periodic) {
        int r = idx % n;
        return (r < 0) ? (r + n) : r;
    }
    return Kokkos::max(0, Kokkos::min(n - 1, idx));
}

// 1D Catmull-Rom cubic interpolation at fractional offset t in [0, 1]
ECHO_INLINE double catmull_rom_1d(double fm1, double f0, double f1, double f2, double t) {
    const double t2 = t * t;
    const double t3 = t2 * t;
    return 0.5 * ((2.0 * f0) +
                  (-fm1 + f1) * t +
                  (2.0 * fm1 - 5.0 * f0 + 4.0 * f1 - f2) * t2 +
                  (-fm1 + 3.0 * f0 - 3.0 * f1 + f2) * t3);
}

// Monotone clamped Catmull-Rom bicubic interpolation on a 4D device View slice (e, k, ng+j, ng+i)
// Preserves sharp storm peaks while guaranteeing zero ringing / zero negative undershoots.
template <typename Scalar>
ECHO_INLINE double sample_2d_clamped_cubic(const View4D<Scalar>& f, int e, int k, int ng,
                                           int nx, int ny, bool per_x, bool per_y,
                                           double fi, double fj) {
    const int i0 = static_cast<int>(Kokkos::floor(fi));
    const int j0 = static_cast<int>(Kokkos::floor(fj));
    const double tx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const double ty = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;

    int ix[4], jy[4];
    for (int s = 0; s < 4; ++s) {
        ix[s] = wrap_or_clamp_i(i0 + s - 1, nx, per_x);
        jy[s] = wrap_or_clamp_i(j0 + s - 1, ny, per_y);
    }

    const double c00 = static_cast<double>(f(e, k, ng + jy[1], ng + ix[1]));
    const double c10 = static_cast<double>(f(e, k, ng + jy[1], ng + ix[2]));
    const double c01 = static_cast<double>(f(e, k, ng + jy[2], ng + ix[1]));
    const double c11 = static_cast<double>(f(e, k, ng + jy[2], ng + ix[2]));
    const double vmin = Kokkos::min(Kokkos::min(c00, c10), Kokkos::min(c01, c11));
    const double vmax = Kokkos::max(Kokkos::max(c00, c10), Kokkos::max(c01, c11));

    double row[4];
    for (int r = 0; r < 4; ++r) {
        const int gj = ng + jy[r];
        row[r] = catmull_rom_1d(static_cast<double>(f(e, k, gj, ng + ix[0])),
                                static_cast<double>(f(e, k, gj, ng + ix[1])),
                                static_cast<double>(f(e, k, gj, ng + ix[2])),
                                static_cast<double>(f(e, k, gj, ng + ix[3])), tx);
    }
    const double val = (ny > 1) ? catmull_rom_1d(row[0], row[1], row[2], row[3], ty) : row[1];
    return Kokkos::max(vmin, Kokkos::min(vmax, val));
}

// Monotone clamped Catmull-Rom bicubic interpolation on a 3D surface device View slice (e, ng+j, ng+i)
ECHO_INLINE double sample_2d_clamped_cubic(const View3D<Real>& f, int e, int ng,
                                           int nx, int ny, bool per_x, bool per_y,
                                           double fi, double fj) {
    const int i0 = static_cast<int>(Kokkos::floor(fi));
    const int j0 = static_cast<int>(Kokkos::floor(fj));
    const double tx = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0)));
    const double ty = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0))) : 0.0;

    int ix[4], jy[4];
    for (int s = 0; s < 4; ++s) {
        ix[s] = wrap_or_clamp_i(i0 + s - 1, nx, per_x);
        jy[s] = wrap_or_clamp_i(j0 + s - 1, ny, per_y);
    }

    const double c00 = static_cast<double>(f(e, ng + jy[1], ng + ix[1]));
    const double c10 = static_cast<double>(f(e, ng + jy[1], ng + ix[2]));
    const double c01 = static_cast<double>(f(e, ng + jy[2], ng + ix[1]));
    const double c11 = static_cast<double>(f(e, ng + jy[2], ng + ix[2]));
    const double vmin = Kokkos::min(Kokkos::min(c00, c10), Kokkos::min(c01, c11));
    const double vmax = Kokkos::max(Kokkos::max(c00, c10), Kokkos::max(c01, c11));

    double row[4];
    for (int r = 0; r < 4; ++r) {
        const int gj = ng + jy[r];
        row[r] = catmull_rom_1d(static_cast<double>(f(e, gj, ng + ix[0])),
                                static_cast<double>(f(e, gj, ng + ix[1])),
                                static_cast<double>(f(e, gj, ng + ix[2])),
                                static_cast<double>(f(e, gj, ng + ix[3])), tx);
    }
    const double val = (ny > 1) ? catmull_rom_1d(row[0], row[1], row[2], row[3], ty) : row[1];
    return Kokkos::max(vmin, Kokkos::min(vmax, val));
}

ECHO_INLINE double morph_read(const View2D<double>& f, int /*k*/, int j, int i) {
    return f(j, i);
}

ECHO_INLINE double morph_read(const View3D<double>& f, int k, int j, int i) {
    const int kk = Kokkos::max(0, Kokkos::min(f.extent_int(0) - 1, k));
    return f(kk, j, i);
}

template <typename MorphView>
ECHO_INLINE void morph_jacobian_at(const MorphView& d_dx, const MorphView& d_dy,
                                   int k, int j, int i,
                                   int nx, int ny, double dx, double dy,
                                   bool per_x, bool per_y,
                                   double& f00, double& f01, double& f10, double& f11) {
    const int im = wrap_or_clamp_i(i - 1, nx, per_x);
    const int ip = wrap_or_clamp_i(i + 1, nx, per_x);
    const int jm = wrap_or_clamp_i(j - 1, ny, per_y);
    const int jp = wrap_or_clamp_i(j + 1, ny, per_y);

    const double dx_span = (nx == 1) ? 1.0 : ((!per_x && (i == 0 || i == nx - 1)) ? dx : (2.0 * dx));
    const double dy_span = (ny == 1) ? 1.0 : ((!per_y && (j == 0 || j == ny - 1)) ? dy : (2.0 * dy));

    const double dux_dx = (nx > 1) ? ((morph_read(d_dx, k, j, ip) - morph_read(d_dx, k, j, im)) / dx_span) : 0.0;
    const double dux_dy = (ny > 1) ? ((morph_read(d_dx, k, jp, i) - morph_read(d_dx, k, jm, i)) / dy_span) : 0.0;
    const double duy_dx = (nx > 1) ? ((morph_read(d_dy, k, j, ip) - morph_read(d_dy, k, j, im)) / dx_span) : 0.0;
    const double duy_dy = (ny > 1) ? ((morph_read(d_dy, k, jp, i) - morph_read(d_dy, k, jm, i)) / dy_span) : 0.0;

    f00 = 1.0 + dux_dx;
    f01 = dux_dy;
    f10 = duy_dx;
    f11 = 1.0 + duy_dy;
}

template <typename MorphView>
ECHO_INLINE void sample_displacement(const MorphView& d_dx, const MorphView& d_dy,
                                     int k, double x_m, double y_m,
                                     int nx, int ny, double dx, double dy,
                                     bool per_x, bool per_y,
                                     double& ux_m, double& uy_m) {
    const double lx = static_cast<double>(nx) * dx;
    const double ly = static_cast<double>(ny) * dy;
    const double xw = wrap_or_clamp_da(x_m, lx, per_x);
    const double yw = wrap_or_clamp_da(y_m, ly, per_y);
    const double fi = xw / dx - 0.5;
    const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;

    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0_raw)));
    const double wy  = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0_raw))) : 0.0;

    const int i0 = wrap_or_clamp_i(i0_raw, nx, per_x);
    const int i1 = wrap_or_clamp_i(i0_raw + 1, nx, per_x);
    const int j0 = wrap_or_clamp_i(j0_raw, ny, per_y);
    const int j1 = wrap_or_clamp_i(j0_raw + 1, ny, per_y);

    ux_m = (1.0 - wy) * ((1.0 - wx) * morph_read(d_dx, k, j0, i0) + wx * morph_read(d_dx, k, j0, i1)) +
           wy * ((1.0 - wx) * morph_read(d_dx, k, j1, i0) + wx * morph_read(d_dx, k, j1, i1));
    uy_m = (1.0 - wy) * ((1.0 - wx) * morph_read(d_dy, k, j0, i0) + wx * morph_read(d_dy, k, j0, i1)) +
           wy * ((1.0 - wx) * morph_read(d_dy, k, j1, i0) + wx * morph_read(d_dy, k, j1, i1));
}

template <typename MorphView>
ECHO_INLINE void sample_jacobian(const MorphView& d_dx, const MorphView& d_dy,
                                 int k, double x_m, double y_m,
                                 int nx, int ny, double dx, double dy,
                                 bool per_x, bool per_y,
                                 double& f00, double& f01, double& f10, double& f11) {
    const double lx = static_cast<double>(nx) * dx;
    const double ly = static_cast<double>(ny) * dy;
    const double xw = wrap_or_clamp_da(x_m, lx, per_x);
    const double yw = wrap_or_clamp_da(y_m, ly, per_y);
    const double fi = xw / dx - 0.5;
    const double fj = (ny > 1) ? (yw / dy - 0.5) : 0.0;

    const int i0_raw = static_cast<int>(Kokkos::floor(fi));
    const int j0_raw = static_cast<int>(Kokkos::floor(fj));
    const double wx  = Kokkos::max(0.0, Kokkos::min(1.0, fi - static_cast<double>(i0_raw)));
    const double wy  = (ny > 1) ? Kokkos::max(0.0, Kokkos::min(1.0, fj - static_cast<double>(j0_raw))) : 0.0;

    const int i0 = wrap_or_clamp_i(i0_raw, nx, per_x);
    const int i1 = wrap_or_clamp_i(i0_raw + 1, nx, per_x);
    const int j0 = wrap_or_clamp_i(j0_raw, ny, per_y);
    const int j1 = wrap_or_clamp_i(j0_raw + 1, ny, per_y);

    double a00, a01, a10, a11, b00, b01, b10, b11, c00, c01, c10, c11, d00, d01, d10, d11;
    morph_jacobian_at(d_dx, d_dy, k, j0, i0, nx, ny, dx, dy, per_x, per_y, a00, a01, a10, a11);
    morph_jacobian_at(d_dx, d_dy, k, j0, i1, nx, ny, dx, dy, per_x, per_y, b00, b01, b10, b11);
    morph_jacobian_at(d_dx, d_dy, k, j1, i0, nx, ny, dx, dy, per_x, per_y, c00, c01, c10, c11);
    morph_jacobian_at(d_dx, d_dy, k, j1, i1, nx, ny, dx, dy, per_x, per_y, d00, d01, d10, d11);

    const double w00 = (1.0 - wy) * (1.0 - wx);
    const double w10 = (1.0 - wy) * wx;
    const double w01 = wy * (1.0 - wx);
    const double w11 = wy * wx;
    f00 = w00 * a00 + w10 * b00 + w01 * c00 + w11 * d00;
    f01 = w00 * a01 + w10 * b01 + w01 * c01 + w11 * d01;
    f10 = w00 * a10 + w10 * b10 + w01 * c10 + w11 * d10;
    f11 = w00 * a11 + w10 * b11 + w01 * c11 + w11 * d11;
}

template <typename MorphView>
ECHO_INLINE void invert_point(const MorphView& d_dx, const MorphView& d_dy,
                              int k, double x_m, double y_m,
                              int nx, int ny, double dx, double dy,
                              bool per_x, bool per_y,
                              double& x_src, double& y_src, int max_iters = 10) {
    const double lx = static_cast<double>(nx) * dx;
    const double ly = static_cast<double>(ny) * dy;
    double ux0 = 0.0, uy0 = 0.0;
    sample_displacement(d_dx, d_dy, k, x_m, y_m, nx, ny, dx, dy, per_x, per_y, ux0, uy0);

    double xs = x_m - ux0;
    double ys = y_m - uy0;
    for (int it = 0; it < max_iters; ++it) {
        double ux = 0.0, uy = 0.0;
        sample_displacement(d_dx, d_dy, k, xs, ys, nx, ny, dx, dy, per_x, per_y, ux, uy);
        double rx = (xs + ux) - x_m;
        double ry = (ys + uy) - y_m;
        if (per_x) {
            if (rx > 0.5 * lx) rx -= lx;
            if (rx < -0.5 * lx) rx += lx;
        }
        if (per_y) {
            if (ry > 0.5 * ly) ry -= ly;
            if (ry < -0.5 * ly) ry += ly;
        }
        if (rx * rx + ry * ry < 1.0e-22) break;

        double f00, f01, f10, f11;
        sample_jacobian(d_dx, d_dy, k, xs, ys, nx, ny, dx, dy, per_x, per_y, f00, f01, f10, f11);
        const double det = f00 * f11 - f01 * f10;
        if (Kokkos::abs(det) < 1.0e-8) {
            xs -= 0.5 * rx;
            ys -= 0.5 * ry;
        } else {
            const double inv_det = 1.0 / det;
            xs -= inv_det * ( f11 * rx - f01 * ry);
            ys -= inv_det * (-f10 * rx + f00 * ry);
        }
    }
    x_src = wrap_or_clamp_da(xs, lx, per_x);
    y_src = wrap_or_clamp_da(ys, ly, per_y);
}

// =============================================================================
// 2. Smooth 2D/3D Horizontal Displacement Diffeomorphism (HorizontalMorphField)
//    phi_h(x, y, z) = (x + d_x(x, y, z), y + d_y(x, y, z))
//    Guarantees det(D_h phi_h) > 0.25 everywhere via smoothing/barrier damping.
// =============================================================================
class HorizontalMorphField {
public:
    HorizontalMorphField() = default;
    explicit HorizontalMorphField(const GridConfig& cfg);

    void init(const GridConfig& cfg);
    void set_zero();
    void set_uniform_shift(double shift_x_m, double shift_y_m);

    // Populate all vertical levels k from a 2D displacement field (ny * nx)
    void set_from_2d(const std::vector<double>& d2x_m, const std::vector<double>& d2y_m);

    // Direct 3D accessors (layout: (k * ny + j) * nx + i)
    inline size_t idx3(int k, int j, int i) const {
        return (static_cast<size_t>(k) * static_cast<size_t>(ny_) + static_cast<size_t>(j)) *
                   static_cast<size_t>(nx_) +
               static_cast<size_t>(i);
    }

    double& dx_at(int k, int j, int i) { uniform_k_ = false; return dx_m_[idx3(k, j, i)]; }
    double& dy_at(int k, int j, int i) { uniform_k_ = false; return dy_m_[idx3(k, j, i)]; }
    double  dx_at(int k, int j, int i) const { return dx_m_[idx3(k, j, i)]; }
    double  dy_at(int k, int j, int i) const { return dy_m_[idx3(k, j, i)]; }

    // 2x2 horizontal Jacobian D_h phi_h = I + grad_h d at cell (k, j, i)
    void jacobian_at(int k, int j, int i,
                     double& f00, double& f01, double& f10, double& f11) const;

    // Interpolated 2x2 horizontal Jacobian at arbitrary (x_m, y_m) on level k
    void sample_jacobian(int k, double x_m, double y_m,
                         double& f00, double& f01, double& f10, double& f11) const;

    // Interpolated displacement (d_x, d_y) at arbitrary (x_m, y_m) on level k
    void sample_displacement(int k, double x_m, double y_m,
                             double& ux_m, double& uy_m) const;

    // Exact Newton inversion: find (x_src, y_src) = phi_h^{-1}(x_m, y_m) on level k
    void invert_point(int k, double x_m, double y_m,
                      double& x_src, double& y_src, int max_iters = 10) const;

    // Minimum horizontal Jacobian determinant across entire 3D field
    double min_jacobian_det() const;

    // Maximum SO(2) orthogonality error ||R_h^T R_h - I||_F across entire 3D field
    double max_so2_ortho_error() const;

    // Enforce smooth orientation-preserving diffeomorphism det(D_h phi_h) > min_det
    // using localized diffusive smoothing + amplitude barrier damping if needed
    double enforce_diffeomorphism(double min_det = 0.25, int max_passes = 40);

    // Apply horizontal-SO(2) morph to a single ensemble member of ECHO State:
    //   - Scalars & w: monotone clamped cubic pullback q(phi^{-1}(x))
    //   - Horizontal velocity (u, v) & (u10m, v10m): R_h(x) u_h(phi^{-1}(x))
    //   - Vertical velocity w: strict scalar pullback w(phi^{-1}(x)) (0.0 spurious tilting!)
    void apply_to_member(const Grid& grid, const ReferenceState& ref,
                         const State& src, int e_src,
                         State& dst, int e_dst) const;

    // Mean displacement over the domain [m]
    void mean_shift(double& mean_dx_m, double& mean_dy_m) const;

    int    nx() const { return nx_; }
    int    ny() const { return ny_; }
    int    nz() const { return nz_; }
    double dx() const { return dx_; }
    double dy() const { return dy_; }

    bool   is_uniform_k() const { return uniform_k_; }

    const std::vector<double>& dx_field() const { return dx_m_; }
    const std::vector<double>& dy_field() const { return dy_m_; }

private:
    int    nx_    = 0;
    int    ny_    = 0;
    int    nz_    = 0;
    double dx_    = 2000.0;
    double dy_    = 2000.0;
    bool   per_x_ = true;
    bool   per_y_ = true;
    bool   uniform_k_ = true;

    std::vector<double> dx_m_;  // (nz * ny * nx)
    std::vector<double> dy_m_;  // (nz * ny * nx)
};

// =============================================================================
// 3. Post-DA Hydrostatic Terrain-Reference Re-Balancing &
//    GALE 3D Sturm-Liouville Continuity & Terrain-Slip Rebalance Projection
// =============================================================================

// Re-reference theta'_v to local SLEVE z(xi, eta, zeta) over sloped terrain and integrate
// exact discrete vertical hydrostatic balance for pi_p matching Gale3DDycore's discrete
// vertical momentum equilibrium (including virtual-temperature and condensate loading).
// When preserve_mode0 == true (post-3D-Var balance), preserves each column's exact Helmholtz
// Mode-0 mass projection sum_k w_m0(k)*pi_p(k) so barotropic Psfc increments survive 100%
// intact while PBL thermal/moisture/condensate mismatches remain Mode-0-orthogonal (0 Lamb wave).
// When preserve_mode0 == false and anchor_surface == true, anchors directly at k=0;
// otherwise anchors top-down at k=nz-1.
void hydrostatic_terrain_rebalance(const Grid& grid, const ReferenceState& ref,
                                   State& state, bool include_condensate_loading = true,
                                   bool anchor_surface = false,
                                   bool preserve_mode0 = false);

struct ContinuityProjectStats {
    double div_norm_before = 0.0;
    double div_norm_after  = 0.0;
    double max_helm_rel_res = 0.0;
    double max_slip_err     = 0.0;
};

// Guarded CMRA V3.1 two-way prior blend strictly on support_class == 1 single-radar gaps:
//   - Multi-radar support_class >= 2: returns u_cmra UNMODIFIED (100% observation-dominated!).
//   - Single-radar support_class == 1: smoothly damps gross aliasing/gap spikes exceeding
//     max_prior_diff_ms and blends (1 - alpha) * u_cmra + alpha * u_echo_prior.
ECHO_INLINE double cmra_sup1_guarded_prior_blend(double u_cmra,
                                                 double u_echo_prior,
                                                 int support_class,
                                                 double blend_alpha,
                                                 double max_prior_diff_ms,
                                                 bool* guarded_out = nullptr) {
    if (guarded_out != nullptr) *guarded_out = false;
    if (support_class >= 2) return u_cmra;
    if (support_class <= 0) return u_echo_prior;
    const double alpha = Kokkos::max(0.0, Kokkos::min(1.0, blend_alpha));
    const double diff  = u_cmra - u_echo_prior;
    const double adiff = Kokkos::abs(diff);
    const double cap   = Kokkos::max(1.0, max_prior_diff_ms);
    double guard_w = 1.0;
    if (adiff > cap) {
        guard_w = cap / adiff;
        if (guarded_out != nullptr) *guarded_out = true;
    }
    return u_echo_prior + (1.0 - alpha) * guard_w * diff;
}

// Perform a single GALE 3D Sturm-Liouville Fused-Chebyshev continuity & terrain-slip
// (w_0 = u_h . grad h, w_top = 0) rebalance projection across all ensemble members.
// Optional ext_rhs / ext_dphi pointers allow callers (e.g. Gale3DDycore) to lend idle
// (ny, nx, nz) FP64 scratch buffers for 0 B extra VRAM (standalone peak: 2 views = 7.32 GiB
// on 3200x2560x60 instead of 36.56 GiB).
ContinuityProjectStats sturm_liouville_continuity_project(
    const Grid& grid,
    const ReferenceState& ref,
    const Gale3DHelmholtz& helm,
    State& state,
    double dt_proj = 60.0,
    const GaleView3D<double>* ext_rhs = nullptr,
    const GaleView3D<double>* ext_dphi = nullptr);

// =============================================================================
// 4. Horizontal-SO(2) Balance-Projected Morphing 4D-LETKF (4D-MM-LETKF, Eq. 15)
//    Coupled directly to ECHO's native GPU 4D-LETKF (src/ensemble/letkf.hpp).
// =============================================================================
struct MorphLETKFConfig {
    da::LETKFConfig letkf_cfg;             // Underlying ECHO LETKF / 4D-LETKF config

    double max_shift_m          = 20000.0; // Coarse alignment search radius [m]
    double coarse_step_m        = 2000.0;  // Initial global shift scan step [m]
    int    control_nx           = 4;       // Coarse smooth displacement control grid X
    int    control_ny           = 4;       // Coarse smooth displacement control grid Y
    double smooth_lambda        = 0.08;    // Smoothness regularization weight on grad(d)
    double amp_lambda           = 2.0e-4;  // Weak displacement L2 prior weight
    double huber_delta_sigma    = 4.0;     // Robust Huber threshold (outlier-immune alignment)
    double min_jacobian_det     = 0.25;    // Strict diffeomorphism Jacobian floor
    int    refine_iters         = 14;      // Smooth control-grid gradient descent iterations

    double pos_kalman_gain      = 0.96;    // Consensus position Kalman gain in (0, 1]
    double pos_spread_retain    = 0.35;    // Posterior position spread retention (RTPS in morph space)

    bool   enable_hydrostatic_rebalance = true;
    bool   enable_continuity_projection = true;
    double projection_dt_s              = 60.0;
};

struct MorphLETKFStats {
    da::LETKFStats         letkf_stats;
    ContinuityProjectStats proj_stats;

    double prior_obs_rmse        = 0.0;
    double posterior_obs_rmse    = 0.0;
    double prior_obs_spread      = 0.0;
    double posterior_obs_spread  = 0.0;
    double mean_shift_mag_m      = 0.0;
    double min_jacobian_det      = 1.0;
    double max_so2_ortho_err     = 0.0;

    std::vector<double> member_shift_x_m;
    std::vector<double> member_shift_y_m;
};

class GaleMorphingLETKF {
public:
    // Estimate smooth horizontal displacement diffeomorphism phi_m aligning member e
    // to the provided observations (radar dBZ, 3D winds/thermo, and surface obs).
    static void estimate_member_morph(const Grid& grid, const ReferenceState& ref,
                                      const State& state, int e,
                                      const std::vector<da::Observation>& obs,
                                      const MorphLETKFConfig& cfg,
                                      HorizontalMorphField& morph_out);

    // Single-time 3D/4D-MM-LETKF:
    //   1. Estimate member-wise smooth horizontal diffeomorphisms phi_m (det > 0.25)
    //   2. Morph ensemble into observation-aligned frame via horizontal-SO(2) rotation
    //   3. Run ECHO's native echo::da::assimilate_letkf in morphed space
    //   4. Apply posterior consensus/spread residual morph via horizontal-SO(2) rotation
    //   5. Apply hydrostatic terrain-reference rebalance + GALE 3D Sturm-Liouville
    //      Fused-Chebyshev continuity & terrain-slip projection
    static MorphLETKFStats assimilate(const Grid& grid, const ReferenceState& ref,
                                      const Gale3DHelmholtz& helm,
                                      const MorphLETKFConfig& cfg,
                                      const std::vector<da::Observation>& obs,
                                      State& state,
                                      const GaleView3D<double>* ext_rhs = nullptr,
                                      const GaleView3D<double>* ext_dphi = nullptr);

    // Asynchronous multi-time 4D-MM-LETKF:
    //   Uses time_slot_states at slot_times_s to record morphed-space EnsembleObsTrajectory
    //   via echo::da::record_obs_slot and calls echo::da::assimilate_4d_letkf in morphed space,
    //   updating analysis_state with consensus morph + hydrostatic & continuity rebalancing.
    static MorphLETKFStats assimilate_4d(const Grid& grid, const ReferenceState& ref,
                                         const Gale3DHelmholtz& helm,
                                         const MorphLETKFConfig& cfg,
                                         const std::vector<da::Observation>& obs,
                                         const std::vector<State>& time_slot_states,
                                         const std::vector<double>& slot_times_s,
                                         State& analysis_state,
                                         const GaleView3D<double>* ext_rhs = nullptr,
                                         const GaleView3D<double>* ext_dphi = nullptr);
};

}  // namespace echo::gale
