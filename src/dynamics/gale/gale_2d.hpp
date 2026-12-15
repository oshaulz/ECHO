#pragma once

#include "core/types.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "dynamics/gale/gale_vertical.hpp"

#include <functional>
#include <vector>

namespace echo::gale {

// =============================================================================
// 1. Exact-Adjoint SPD Weak-Form 2D SLEVE Helmholtz Operator & Solvers
//    Matches GALE_ARCHITECTURE Section 2.1 (Eq. 2, Eq. 5, Fig. 1):
//      - Exact-adjoint SPD H_SLEVE with non-orthogonal terrain metric cross-terms
//      - On-the-fly |G|^2-augmented Cholesky-congruence preconditioner P_SLEVE^{-1}
//        (zero 3D L_S storage; 15 fast modes solved exactly + 45 local modes via
//        6-sweep optimal Chebyshev with per-mode scaled IEEE-754 FP16 materialization)
//      - Zero-Allreduce Fused Preconditioned Chebyshev outer solver (only x_k, x_{k-1}, b)
//      - Reference exact FP64 PCG solver + H-inner-product Lanczos spectrum estimator
// =============================================================================
class Gale2DHelmholtz {
public:
    int nx = 0;
    int nz = 0;
    double dx = 2000.0;
    double dt = 60.0;
    GaleSettings settings;
    VerticalEigenspace eig;

    // 2D SLEVE geometry & weak-form operator weights (column-contiguous [i * nz + k])
    std::vector<double> z_s;       // [nx * nz] physical scalar heights [m]
    std::vector<double> dz_s;      // [nx * nz] physical cell thicknesses [m]
    std::vector<double> inv_dz_c;  // [nx * nz] centered vertical-gradient reciprocal spacing
    std::vector<double> wm;        // [nx * nz] mass diagonal dz * varpi / ((alpha*dt)^2 * cs^2)
    std::vector<double> wv;        // [nx * (nz-1)] vertical face stiffness varpi / (Dw * dz)
    std::vector<double> wv_g2;     // [nx * (nz-1)] |G|^2-augmented vertical face stiffness for L_S
    std::vector<double> zx_xf;     // [nx * nz] terrain slope (z(i+1) - z(i)) / dx at face i+1/2
    std::vector<double> wxf;       // [nx * nz] horizontal face weight dz_xf * varpi_xf

    // Pre-estimated spectral bounds for zero-Allreduce Fused Preconditioned Chebyshev
    double cheb_lmin = 0.48;
    double cheb_lmax = 1.26;
    int    m_split   = 15;

    // Build exact 60-level ISA 1976 + 2D SLEVE mountain test operator (Gate 0A)
    void init_isa_mountain(int nx_in, int nz_in, double dx_in, double z_top,
                           double dt_in, double s1,
                           const std::vector<double>& h_topo,
                           const GaleSettings& cfg = GaleSettings{});

    // Build from arbitrary 2D SLEVE geometry and 2D thermodynamic reference arrays
    // (column-contiguous [i * nz + k] for cell arrays, [i * (nz-1) + k] for face arrays)
    void init_from_2d_ref(int nx_in, int nz_in, double dx_in, double dt_in,
                          const std::vector<double>& z_s_in,
                          const std::vector<double>& dz_s_in,
                          const std::vector<double>& varpi_in,
                          const std::vector<double>& cs2_in,
                          const std::vector<double>& varpi_v_in,
                          const std::vector<double>& Dw_v_in,
                          const std::vector<double>& flat_dz,
                          const std::vector<double>& flat_varpi,
                          const std::vector<double>& flat_cs2,
                          const std::vector<double>& flat_wv_face,
                          const GaleSettings& cfg = GaleSettings{});

    // Centered physical vertical gradient gz(u) and its exact discrete adjoint gz^T(f)
    void apply_grad_z(const double* u, double* gz) const;
    void apply_grad_z_adj(const double* f, double* out) const;

    // Exact-adjoint SPD weak-form 2D SLEVE Helmholtz operator: out = H_SLEVE * u
    void apply_H(const double* u, double* out) const;

    // Exact weak-form discrete physical divergence D(F_x, F_z) = -G_phys^T [F_x; F_z]
    //   fx [nx * nz]       : horizontal flux dz_xf * f_x at face i+1/2
    //   fz [nx * (nz - 1)] : vertical flux f_z at interior half-level k+1/2 (k = 0..nz-2)
    void apply_weak_div(const double* fx, const double* fz, double* out) const;

    // On-the-fly |G|^2-augmented SPD Cholesky-congruence preconditioner: out = P_SLEVE^{-1} * v
    void apply_P_inv(const double* v, double* out, bool fp16_local = true) const;

    // Zero-Allreduce Fused Preconditioned Chebyshev solver (3-term recurrence using only x_k, x_{k-1}, b)
    // Returns final true relative residual ||b - H x||_2 / ||b||_2.
    double solve_fused_chebyshev(const double* rhs, double* x_out,
                                 int n_iters = -1,
                                 bool fp16_local = true,
                                 bool quantize_fp32_x = true,
                                 std::vector<double>* res_hist = nullptr) const;

    // Exact FP64 Preconditioned Conjugate Gradient reference solver
    // Returns final true relative residual ||b - H x||_2 / ||b||_2.
    double solve_pcg_fp64(const double* rhs, double* x_out,
                          int max_iters = 20, double rel_tol = 1.0e-12,
                          bool fp16_local = false,
                          std::vector<double>* res_hist = nullptr) const;

    // H-inner-product symmetric Lanczos estimate of extreme eigenvalues of P_SLEVE^{-1} H_SLEVE
    void estimate_preconditioned_spectrum(double& lmin_out, double& lmax_out,
                                          int lanczos_steps = 30,
                                          bool fp16_local = false) const;

    // Check operator symmetry |(u, H v) - (H u, v)| / (||u|| ||H v||)
    double symmetry_error() const;
};

// =============================================================================
// 2. 2D x-z Non-Hydrostatic Compressible ECHO-GALE Crucible Dycore
//    - Charney-Phillips staggered levels over SLEVE terrain
//    - Semi-implicit off-centered Crank-Nicolson coupled to Gale2DHelmholtz
//    - Conservative 2D Strang-split FFSL transport for dry mass, momentum, & tracers
//    - Direct coupling to ECHO's shared ECHO_INLINE echo::microphysics::step_p3_column
// =============================================================================
struct Gale2DConfig {
    int    nx = 128;
    int    nz = 60;
    double dx = 2000.0;
    double z_top = 32000.0;
    bool   use_gale_stretch = true;   // z_top * (0.45*s + 0.55*s^2); false => uniform dz
    double sleve_s1 = 10000.0;
    double sleve_s2 = 3500.0;
    double dt = 60.0;

    // Upper-lid Klemp implicit Rayleigh w-sponge
    double rayleigh_depth = 8000.0;   // 0 disables sponge
    double rayleigh_amp   = 0.02;     // Peak damping rate [s^-1] at z = z_top

    // Explicit isotropic viscosity (e.g. K = 75 m^2/s for Straka) and Smagorinsky SGS
    double k_diff  = 0.0;
    double smag_cs = 0.0;

    // Shared 2M P3 microphysics (calls echo::microphysics::step_p3_column directly)
    bool   enable_microphysics = false;
    bool   enable_p3_ice       = true;
    double p3_nc0              = 1.0e8;
    double land_frac           = 1.0;

    // Solver options
    bool   use_pcg_reference   = false;  // false => zero-Allreduce Fused Chebyshev
    bool   fp16_local_modes    = true;
    bool   auto_spectral_bounds = true;  // Pre-estimate [lmin, lmax] once at init via Lanczos
    GaleSettings settings;
};

struct Gale2DState {
    int nx = 0;
    int nz = 0;

    // Core dynamical fields (column-contiguous: cell [i*nz + k], w-level [i*(nz+1) + k])
    std::vector<double> u;     // [nx * nz] horizontal velocity at face i+1/2 [m/s]
    std::vector<double> w;     // [nx * (nz + 1)] vertical velocity at half-level k [m/s]
    std::vector<double> thp;   // [nx * nz] potential temperature perturbation theta' [K]
    std::vector<double> pip;   // [nx * nz] Exner pressure perturbation pi'
    std::vector<double> rho;   // [nx * nz] total dry air density [kg m^-3]

    // Moisture & 2M P3 prognostic fields (FP32 Real to bind directly to step_p3_column)
    std::vector<Real> qv;
    std::vector<Real> qc;
    std::vector<Real> nc;
    std::vector<Real> qr;
    std::vector<Real> nr;
    std::vector<Real> qi;
    std::vector<Real> qir;
    std::vector<Real> bir;
    std::vector<Real> ni;

    // Surface accumulated precipitation [kg m^-2 = mm]
    std::vector<Real> precip_rain;
    std::vector<Real> precip_ice;

    void allocate(int nx_in, int nz_in);
};

struct Gale2DDiagnostics {
    double max_abs_u       = 0.0;
    double max_abs_w       = 0.0;
    double max_w           = 0.0;
    double min_theta_p     = 0.0;
    double max_theta_p     = 0.0;
    double total_dry_mass  = 0.0;
    double total_water_mass = 0.0;
    double total_precip_mass = 0.0;
    double max_qc          = 0.0;
    double max_qr          = 0.0;
    double max_qi          = 0.0;
    double min_q_all       = 0.0;
    double last_helm_rel_res = 0.0;
    double max_helm_rel_res  = 0.0;
    int    last_helm_iters   = 0;
};

class Gale2DDycore {
public:
    Gale2DConfig cfg;

    // 1D computational zeta levels
    std::vector<double> zeta_w;    // [nz + 1]
    std::vector<double> zeta_s;    // [nz]
    std::vector<double> dzeta_s;   // [nz]

    // 2D terrain & SLEVE geometry (column-contiguous)
    std::vector<double> h_topo;    // [nx]
    std::vector<double> h_topo1;   // [nx]
    std::vector<double> h_topo2;   // [nx]
    std::vector<double> z_w;       // [nx * (nz + 1)]
    std::vector<double> z_s;       // [nx * nz]
    std::vector<double> dz_s;      // [nx * nz]
    std::vector<double> dz_w;      // [nx * (nz + 1)]
    std::vector<double> gx_w;      // [nx * (nz + 1)] terrain slope at w-levels

    // 2D exact hydrostatic reference state evaluated on physical SLEVE z_s
    std::vector<double> theta_bar;   // [nx * nz]
    std::vector<double> thetav_bar;  // [nx * nz]
    std::vector<double> pi_bar;      // [nx * nz]
    std::vector<double> rho_bar;     // [nx * nz]
    std::vector<double> cs2_bar;     // [nx * nz]
    std::vector<double> qv_bar;      // [nx * nz]
    std::vector<double> dth_dz_s;    // [nx * nz] cell-centered d(theta_bar)/dz
    std::vector<double> N2_w;        // [nx * (nz - 1)] clamped N^2 >= 0 at interior w-levels
    std::vector<double> ray_w;       // [nx * (nz - 1)] Rayleigh damping at interior w-levels
    std::vector<double> Dw_w;        // [nx * (nz - 1)] 1 + a*dt*ray + (a*dt)^2 * N2_w
    std::vector<double> thv_w;       // [nx * (nz - 1)] theta_v_bar at interior w-levels
    std::vector<double> rhot_w;      // [nx * (nz - 1)] rho_bar * theta_v_bar at interior w-levels

    Gale2DHelmholtz helm;

    double last_helm_rel_res = 0.0;
    double max_helm_rel_res  = 0.0;
    int    last_helm_iters   = 0;

    explicit Gale2DDycore(const Gale2DConfig& config);

    // Set 1D terrain h(x) [nx] and rebuild SLEVE 2D metrics
    void set_terrain(const std::vector<double>& h_in);

    // Initialize exact FP64 hydrostatic reference state from 1D profiles theta(z), qv(z)
    void init_reference_from_profile(const std::function<double(double)>& theta_prof,
                                     const std::function<double(double)>& qv_prof,
                                     double p_sfc = phys::p0);
    void init_reference_constant_N(double theta0 = 300.0, double N = 0.01, double p_sfc = phys::p0);
    void init_reference_isentropic(double theta0 = 300.0, double p_sfc = phys::p0);

    // Initialize state at rest matching the current reference state
    void init_state_rest(Gale2DState& st) const;

    // Advance by one full semi-implicit ECHO-GALE step (dynamics + conservative FFSL + P3)
    void step(Gale2DState& st);

    // Advance by n_steps
    void advance(Gale2DState& st, int n_steps);

    // Compute conservation and physical diagnostics
    Gale2DDiagnostics compute_diagnostics(const Gale2DState& st) const;

private:
    void rebuild_geometry();
    void rebuild_helmholtz();
    void apply_diffusion(Gale2DState& st,
                         std::vector<double>& u_adv,
                         std::vector<double>& w_adv,
                         std::vector<double>& thp_adv) const;
    void step_microphysics(Gale2DState& st) const;
};

}  // namespace echo::gale
