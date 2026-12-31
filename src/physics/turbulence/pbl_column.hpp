#pragma once

#include "core/types.hpp"

namespace echo::turbulence {

constexpr int PBL_MAX_NZ = 128;

// Fast saturation mixing ratio over liquid water for moist N_m^2 inside cloudy PBL layers
ECHO_INLINE Real pbl_qsat_liquid(Real T_k, Real p_pa) {
    Real tc = T_k - Real(273.15);
    Real es = Real(611.2) * Kokkos::exp(Real(17.67) * tc / Kokkos::max(Real(30.0), tc + Real(243.5)));
    return static_cast<Real>(phys::eps_v) * es / Kokkos::max(Real(100.0), p_pa - es);
}

// Unified Wave 3.2 (MYNN-EDMF v4 / SHOC-lite) turbulence-driven subgrid scalar variance diagnostics.
// Shared identically between PBL EDMF-M and Correlated-k Radiation so both use the exact same
// saturation-deficit standard deviation sigma_s and C^0-continuous Chaboureau-Bechtold (2002) PDF.
struct SubgridVarianceDiag {
    Real l_mix;       // Buoyancy-limited Blackadar mixing length [m]
    Real f_stab;      // Stable-BL buoyancy variance suppression factor in (0, 1]
    Real a_l;         // Sommeria-Deardorff latent-heat factor 1 / (1 + (Lv/cp)*dqs/dT)
    Real thl_var;     // Equilibrium <theta_l'^2> [K^2]
    Real qt_var;      // Equilibrium <q_t'^2> [(kg/kg)^2]
    Real cov_thl_qt;  // Equilibrium <theta_l' q_t'> [K kg/kg]
    Real sigma_s;     // Total saturation-deficit standard deviation sigma_s [kg/kg]
};

// Compute local MYNN-EDMF v4 / SHOC-lite saturation-deficit variance sigma_s [kg/kg] from:
//   - mixing length l_mix (Blackadar + Deardorff buoyancy scale 0.76*sqrt(e)/N),
//   - local vertical gradients d(theta_l)/dz [K/m] and d(q_t)/dz [(kg/kg)/m],
//   - buoyancy-driven TKE/eddy-diffusivity equilibrium (thl_var, qt_var, cov_thl_qt),
//   - Ozmidov/Froude stable-BL variance suppression f_stab (suppresses fake fog in dry
//     cold surface inversions naturally without altitude or TKE cutoff hacks).
ECHO_INLINE SubgridVarianceDiag pbl_subgrid_sigma_s(Real T_k, Real pi_k, Real qs_k,
                                                    Real z_agl, Real e_k,
                                                    Real dthl_dz, Real dqt_dz,
                                                    Real n2_loc,
                                                    Real h_pbl_ref = Real(1000.0)) {
    const Real cp_r   = static_cast<Real>(phys::cp);
    const Real lv_r   = static_cast<Real>(phys::Lv);
    const Real rv_r   = static_cast<Real>(phys::Rv);
    const Real T_s    = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), T_k));
    const Real qs_s   = Kokkos::max(Real(1.0e-7), qs_k);
    const Real e_s    = Kokkos::max(Real(1.0e-4), e_k);
    const Real sqrt_e = Kokkos::sqrt(e_s);
    const Real n2_pos = Kokkos::max(Real(0.0), n2_loc);

    // Sommeria & Deardorff (1977) thermodynamic linearization around (theta_l, q_t)
    const Real dqs_dT  = (lv_r * qs_s) / (rv_r * T_s * T_s);
    const Real alpha_l = pi_k * dqs_dT;
    const Real a_l     = Real(1.0) / (Real(1.0) + (lv_r / cp_r) * dqs_dT);

    // Master Blackadar + Deardorff buoyancy mixing length (MYNN-consistent)
    const Real l_sfc = Real(0.4) * Kokkos::max(Real(5.0), z_agl);
    const Real l_inf = Kokkos::min(Real(120.0), Kokkos::max(Real(25.0), Real(0.08) * h_pbl_ref));
    Real l_mix = (l_sfc * l_inf) / (l_sfc + l_inf);
    if (n2_pos > Real(1.0e-6)) {
        const Real l_buoy = Real(0.76) * sqrt_e / Kokkos::sqrt(n2_pos);
        l_mix = Kokkos::min(l_mix, Kokkos::max(Real(1.5), l_buoy));
    }

    // Smooth C^inf stable-BL variance suppression via turbulent Froude/Ozmidov ratio against
    // fixed outer reference scale L_oz = 80 m (1.0 in neutral/convective mixed layers; << 1 in
    // strong calm surface inversions; monotonic d(sigma_s)/d(h_pbl_ref) >= 0 for shallow CBLs!)
    const Real beta_inv = (n2_pos * Real(6400.0)) / (e_s + Real(0.02));
    const Real f_stab   = Real(1.0) / (Real(1.0) + Real(0.25) * beta_inv);

    // MYNN Level-2.5 / SHOC-lite production-dissipation equilibrium variances & covariance
    // (c_var = c_k * f_h * c_tau ~= 1.5; r_{th,q} = 0.85 preserves Cauchy-Schwarz strict positivity
    // while giving constructive amplification at warm-dry capping inversions and destructive
    // cancellation in uniform-RH inversions)
    const Real c_var_l2   = Real(1.5) * f_stab * l_mix * l_mix;
    const Real thl_var    = c_var_l2 * dthl_dz * dthl_dz;
    const Real qt_var     = c_var_l2 * dqt_dz * dqt_dz;
    const Real cov_thl_qt = Real(0.85) * c_var_l2 * dthl_dz * dqt_dz;

    const Real var_s_grad = a_l * a_l * Kokkos::max(
        Real(0.0), qt_var - Real(2.0) * alpha_l * cov_thl_qt + alpha_l * alpha_l * thl_var);

    // Residual isotropic TKE/mesoscale subgrid variance (non-double-counted with var_s_grad,
    // smoothly damped by f_stab in strong surface inversions, with height-gated CBL boost)
    const Real z_pos = Kokkos::max(Real(0.0), z_agl);
    const Real f_z   = z_pos / (z_pos + Real(150.0));
    const Real sigma_rel_turb =
        Real(0.008) +
        f_stab * Kokkos::min(Real(0.055), Real(0.006) + (Real(0.018) + Real(0.022) * f_z) * sqrt_e);
    const Real sig_turb = a_l * sigma_rel_turb * qs_s;
    const Real sigma_raw = Kokkos::sqrt(var_s_grad + sig_turb * sig_turb);

    const Real sig_min = Kokkos::max(Real(1.0e-7), Real(0.008) * a_l * qs_s);
    const Real sig_max = Kokkos::max(sig_min, Real(0.09) * a_l * qs_s);
    const Real sigma_s = Kokkos::max(sig_min, Kokkos::min(sig_max, sigma_raw));

    return SubgridVarianceDiag{l_mix, f_stab, a_l, thl_var, qt_var, cov_thl_qt, sigma_s};
}

// Exact C^0-continuous Chaboureau & Bechtold (2002) subgrid cloud PDF vanishing at q1 = -2.2.
// Given normalized saturation deficit q1 = a_L * (q_t - q_s) / sigma_s, outputs:
//   cf_out      : subgrid cloud fraction in [0, 0.85] (or [0, 0.95] when allow_overcast_lift
//                 is enabled for resolved-condensate layers q_cond > 1e-6)
//   ql_norm_out : dimensionless subgrid condensate q_l / sigma_s (C^0 at q1=-2.2 and q1=0)
ECHO_INLINE void cb2002_cloud_pdf(Real q1, Real& cf_out, Real& ql_norm_out,
                                  bool allow_overcast_lift = false) {
    if (q1 <= Real(-2.2)) {
        cf_out      = Real(0.0);
        ql_norm_out = Real(0.0);
        return;
    }
    // atan(-3.41) ~= -1.2854911 -> exact C^0 zero at q1 = -2.2
    const Real cf_at_edge = Real(0.5) + Real(0.36) * Real(-1.2854911);
    const Real inv_norm   = Real(1.0) / (Real(1.0) - cf_at_edge);
    const Real cf_raw     = (Real(0.5) + Real(0.36) * Kokkos::atan(Real(1.55) * q1) - cf_at_edge) * inv_norm;
    // v5.4.2: Revert v5.4.0 RAD-1's 0.85 -> 0.95 cf_ceil lift strictly for subgrid-only layers
    // (q_cond <= 1e-6, allow_overcast_lift == false) to suppress qc==0 dawn-fog over-blocking,
    // while preserving 0-ULP overcast stratus ceiling for resolved clouds (q_cond > 1e-6).
    const Real cf_ceil    = allow_overcast_lift
                                ? (Real(0.85) +
                                   Real(0.10) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (q1 - Real(0.5)) / Real(1.0))))
                                : Real(0.85);
    cf_out = Kokkos::max(Real(0.0), Kokkos::min(cf_ceil, cf_raw));
    // Exact C^1-smooth condensate onset (d(ql/sigma_s)/dq1 -> 0 as cf -> 0 at q1 = -2.2)
    // and C^0-continuous transition into linear supersaturated regime (q1 > 0)
    const Real q1_pos = Kokkos::max(Real(0.0), q1);
    ql_norm_out = cf_out * (q1_pos + Real(1.10) * cf_out * Kokkos::exp(Real(-0.8) * q1_pos));
}

// Read-only 2-step Newton liquid condensation diagnosis for single-plume EDMF-M parcel
// (never mutates grid-scale qc; reuses pbl_qsat_liquid with zero microphysics header coupling).
ECHO_INLINE Real pbl_plume_condense(Real thl, Real qt, Real pi_k, Real p_pa) {
    constexpr Real lv_cp = static_cast<Real>(phys::Lv / phys::cp);
    constexpr Real lv2_cprv = static_cast<Real>((phys::Lv * phys::Lv) / (phys::cp * phys::Rv));
    const Real T_dry = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), thl * pi_k));
    const Real qs0   = pbl_qsat_liquid(T_dry, p_pa);
    if (qt <= qs0) return Real(0.0);
    Real ql = Real(0.5) * (qt - qs0);
    for (int it = 0; it < 2; ++it) {
        const Real T_it = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), T_dry + lv_cp * ql));
        const Real qs   = pbl_qsat_liquid(T_it, p_pa);
        const Real f    = qt - ql - qs;
        const Real df   = Real(1.0) + lv2_cprv * qs / (T_it * T_it);
        ql = Kokkos::max(Real(0.0), Kokkos::min(qt, ql + f / df));
    }
    return ql;
}

// Exact Durran & Klemp (1982) moist Brunt-Vaisala frequency N_m^2 between two saturated levels
// (namespace-scope helper: zero nested lambdas, 100% NVCC-safe).
ECHO_INLINE Real pbl_moist_n2_segment(Real th_lo, Real pi_lo, Real qv_lo, Real qc_lo,
                                      Real th_hi, Real pi_hi, Real qv_hi, Real qc_hi,
                                      Real inv_dz_seg) {
    constexpr Real cp_r  = static_cast<Real>(phys::cp);
    constexpr Real rd_r  = static_cast<Real>(phys::Rd);
    constexpr Real lv_r  = static_cast<Real>(phys::Lv);
    constexpr Real g_r   = static_cast<Real>(phys::g);
    constexpr Real p0_r  = static_cast<Real>(phys::p0);
    constexpr Real eps_v = static_cast<Real>(phys::eps_v);

    Real pi_m   = Real(0.5) * (pi_lo + pi_hi);
    Real th_m_s = Kokkos::max(Real(140.0), Real(0.5) * (th_lo + th_hi));
    Real T_m    = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th_m_s * pi_m));
    Real T_hi   = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th_hi * pi_hi));
    Real T_lo   = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th_lo * pi_lo));
    Real p_m    = p0_r * (pi_m  * pi_m  * pi_m  * Kokkos::sqrt(pi_m));
    Real p_hi   = p0_r * (pi_hi * pi_hi * pi_hi * Kokkos::sqrt(pi_hi));
    Real p_lo   = p0_r * (pi_lo * pi_lo * pi_lo * Kokkos::sqrt(pi_lo));
    Real qs_m   = pbl_qsat_liquid(T_m,  p_m);
    Real qs_hi  = pbl_qsat_liquid(T_hi, p_hi);
    Real qs_lo  = pbl_qsat_liquid(T_lo, p_lo);
    Real qt_hi  = qv_hi + Kokkos::max(Real(0.0), qc_hi);
    Real qt_lo  = qv_lo + Kokkos::max(Real(0.0), qc_lo);
    Real num_m  = Real(1.0) + (lv_r * qs_m) / (rd_r * T_m);
    Real den_m  = Real(1.0) + (eps_v * lv_r * lv_r * qs_m) / (cp_r * rd_r * T_m * T_m);
    Real dln_the_dz = ((th_hi - th_lo) / th_m_s + (lv_r / (cp_r * T_m)) * (qs_hi - qs_lo)) * inv_dz_seg;
    Real dqt_dz = (qt_hi - qt_lo) * inv_dz_seg;
    return g_r * ((num_m / den_m) * dln_the_dz - dqt_dz);
}

// Warp-strided shared-memory (0 B local-memory spill, 0 bank conflicts when stride % 32 == 0)
// or thread-local scratch buffers for PBL scalar/TKE, momentum, and OGWD column solvers.
ECHO_INLINE constexpr int pbl_scalar_smem_floats_per_thread(int nz) { return 4 * nz; }
ECHO_INLINE constexpr int pbl_mom_smem_floats_per_thread(int nz)    { return 2 * nz; }
ECHO_INLINE constexpr int pbl_ogwd_smem_floats_per_thread(int nz)   { return 5 * nz + 1; }

template <int MAX_K>
struct LocalPBLScalarScratch {
    Real c_p_b[MAX_K];
    Real d_th_b[MAX_K];
    Real d_qv_b[MAX_K];
    Real kh_col_b[MAX_K];

    ECHO_INLINE Real& c_p(int k)    { return c_p_b[k]; }
    ECHO_INLINE Real& d_th(int k)   { return d_th_b[k]; }
    ECHO_INLINE Real& d_qv(int k)   { return d_qv_b[k]; }
    ECHO_INLINE Real& kh_col(int k) { return kh_col_b[k]; }
};

struct SmemPBLScalarScratch {
    Real* base;
    int tid;
    int stride;
    int nz;

    ECHO_INLINE Real& slot(int s, int k) { return base[(s * nz + k) * stride + tid]; }
    ECHO_INLINE Real& c_p(int k)    { return slot(0, k); }
    ECHO_INLINE Real& d_th(int k)   { return slot(1, k); }
    ECHO_INLINE Real& d_qv(int k)   { return slot(2, k); }
    ECHO_INLINE Real& kh_col(int k) { return slot(3, k); }
};

template <int MAX_K>
struct LocalPBLMomScratch {
    Real c_p_b[MAX_K];
    Real d_p_b[MAX_K];

    ECHO_INLINE Real& c_p(int k) { return c_p_b[k]; }
    ECHO_INLINE Real& d_p(int k) { return d_p_b[k]; }
};

struct SmemPBLMomScratch {
    Real* base;
    int tid;
    int stride;
    int nz;

    ECHO_INLINE Real& c_p(int k) { return base[k * stride + tid]; }
    ECHO_INLINE Real& d_p(int k) { return base[(nz + k) * stride + tid]; }
};

template <int MAX_K>
struct LocalPBLOGWDScratch {
    Real u_b[MAX_K];
    Real v_b[MAX_K];
    Real rho_b[MAX_K];
    Real n_b[MAX_K];
    Real tau_b[MAX_K + 1];

    ECHO_INLINE Real& u_c(int k)   { return u_b[k]; }
    ECHO_INLINE Real& v_c(int k)   { return v_b[k]; }
    ECHO_INLINE Real& rho_c(int k) { return rho_b[k]; }
    ECHO_INLINE Real& n_c(int k)   { return n_b[k]; }
    ECHO_INLINE Real& tau(int k)   { return tau_b[k]; }
};

struct SmemPBLOGWDScratch {
    Real* base;
    int tid;
    int stride;
    int nz;

    ECHO_INLINE Real& u_c(int k)   { return base[k * stride + tid]; }
    ECHO_INLINE Real& v_c(int k)   { return base[(nz + k) * stride + tid]; }
    ECHO_INLINE Real& rho_c(int k) { return base[(2 * nz + k) * stride + tid]; }
    ECHO_INLINE Real& n_c(int k)   { return base[(3 * nz + k) * stride + tid]; }
    ECHO_INLINE Real& tau(int k)   { return base[(4 * nz + k) * stride + tid]; }
};

// Shared column-local scale-aware 1.5-order prognostic TKE PBL (MYNN-consistent constants)
// + Shin-Hong / YSU convective CBL K-profile + nonlocal counter-gradient / EDMF mixing for
// both theta and qv (plus moist N_m^2 in cloudy layers and optional nc mixing alongside qc).
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required PBLScalarColumnAccessor methods:
//   Real z_sfc() const;
//   Real z_s(int k) const;  Real z_w(int kh) const;
//   Real dz_s(int k) const; Real dz_w(int kh) const;
//   Real th_bar(int k) const; Real pi_bar(int k) const; Real rho_bar(int k) const;
//   Real u_col(int k) const;  Real v_col(int k) const;
//   Real pip(int k) const;
//   Real& thp(int k); Real& qv(int k); Real& qc(int k);
//   Optional: Real& nc(int k);
//   Real& tke(int k); Real& km(int k);
//   Real hfx() const; Real lhfx() const; Real ustar() const;
//   Real& pblh();
template <typename PBLColumnAccessor, typename ScalarScratch>
ECHO_INLINE void step_pbl_scalars_and_tke_column_impl(PBLColumnAccessor& col, ScalarScratch& scr,
                                                      int nz, double dt,
                                                      Real dx_eff, bool has_moist, bool has_sfc,
                                                      bool apply_rad_tend,
                                                      int* k_mom_top_out) {
    if (nz <= 0) return;
    const Real dt_r       = static_cast<Real>(dt);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr Real g_r    = static_cast<Real>(phys::g);
    constexpr Real rv_m1  = static_cast<Real>(phys::rv_rd_m1);
    constexpr Real kappa  = Real(0.4);
    // MYNN law-of-the-wall consistent TKE closure constants:
    //   e_eq / u_*^2 = c_k / c_eps = 0.50 / 0.14 = 3.57 (~3.6)
    //   K_m = c_k * l * sqrt(e_eq) = 0.50 * (kappa * z) * 1.89 * u_* ~= kappa * z * u_*
    constexpr Real c_k    = Real(0.50);
    constexpr Real c_eps  = Real(0.14);

    constexpr bool has_nc_acc     = requires(PBLColumnAccessor& c) { c.nc(0); };
    constexpr bool has_kh_acc     = requires(PBLColumnAccessor& c) { c.kh(0); };
    constexpr bool has_sigma_s_acc = requires(PBLColumnAccessor& c) { c.sigma_s(0); };
    constexpr bool has_rad_tend   = requires(const PBLColumnAccessor& c) { c.rad_tend(0); };
    constexpr bool has_latent_sfc = requires(const PBLColumnAccessor& c) { c.latent_sfc(); };
    constexpr bool has_spp_edmf   = requires(const PBLColumnAccessor& c) { c.spp_edmf_ent(); };
    constexpr bool has_land_mask  = requires(const PBLColumnAccessor& c) { c.land_mask(); };
    constexpr bool has_smoke_acc  = requires(PBLColumnAccessor& c) { c.q_smoke(0); };
    constexpr bool has_smoke_flag = requires(const PBLColumnAccessor& c) { c.has_smoke(); };

    // Scratch backed by either LocalPBLScalarScratch (CPU) or warp-strided SmemPBLScalarScratch (GPU)

    Real z_sfc = col.z_sfc();
    Real rho0  = Kokkos::max(Real(1.0e-4), col.rho_bar(0));
    Real pi0   = Kokkos::max(Real(0.2), col.pi_bar(0) + col.pip(0));
    Real th0   = col.th_bar(0) + col.thp(0);
    Real qv0   = has_moist ? Kokkos::max(Real(0.0), col.qv(0)) : Real(0.0);
    Real qc0   = has_moist ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(0))) : Real(0.0);
    Real qt0   = qv0 + qc0;
    Real thl0  = (has_moist && qc0 > Real(1.0e-12)) ? (th0 - (lv_r / (cp_r * pi0)) * qc0) : th0;
    Real thv0  = th0 * (Real(1.0) + rv_m1 * qv0);
    Real thvl0 = thl0 * (Real(1.0) + rv_m1 * qt0);
    Real thv0_s  = Kokkos::max(Real(140.0), thv0);
    Real thvl0_s = Kokkos::max(Real(140.0), thvl0);

    Real raw_hfx  = has_sfc ? col.hfx()  : Real(0.0);
    Real raw_lhfx = has_sfc ? col.lhfx() : Real(0.0);
    Real raw_us   = has_sfc ? col.ustar() : Real(0.1);
    Real sfc_hfx  = Kokkos::isfinite(raw_hfx)  ? raw_hfx  : Real(0.0);
    Real sfc_lhfx = Kokkos::isfinite(raw_lhfx) ? raw_lhfx : Real(0.0);
    Real us       = Kokkos::isfinite(raw_us)   ? Kokkos::max(Real(0.02), raw_us) : Real(0.1);

    // Surface buoyancy flux w'theta_v'|_0 [K m s^-1] (use Ls over snow/ice via optional latent_sfc())
    Real l_sfc_eff = lv_r;
    if constexpr (has_latent_sfc) {
        Real raw_lsfc = col.latent_sfc();
        if (Kokkos::isfinite(raw_lsfc) && raw_lsfc > Real(1.0e5)) l_sfc_eff = raw_lsfc;
    }
    Real wt0  = sfc_hfx / (rho0 * cp_r * pi0);
    Real wq0  = has_moist ? (sfc_lhfx / (rho0 * l_sfc_eff)) : Real(0.0);
    Real wtv0 = wt0 + rv_m1 * Kokkos::max(Real(140.0), th0) * wq0;

    // Diagnose internal PBL height h_pbl (level-0-relative shear; feeds l_inf, kh_cbl, EDMF,
    // gamma_c/q, sigma_s 100% unchanged) AND ground-relative diagnostic h_pbl_grnd (v5.3.2 P1-1
    // Option 1b: u(k)^2 + v(k)^2 + 1.0 + w_boost2, feeding col.pblh() diagnostic ONLY so winds,
    // T2m, and Q2m remain 0-ULP untouched!). Both use linearly interpolated Ri_b = 0.25 with
    // moist-conserved theta_vl inside shallow boundary-layer clouds (z <= 2.5 km, qc <= 1.2 g/kg).
    const Real h_pbl_min = (wtv0 > Real(0.0)) ? Real(50.0) : Real(100.0);
    Real h_pbl_grnd_min = Real(100.0);
    if constexpr (has_land_mask) {
        if (col.land_mask() >= Real(0.5)) {
            h_pbl_grnd_min = Real(35.0);
        }
    }
    Real h_pbl = h_pbl_min;
    Real h_pbl_grnd = h_pbl_grnd_min;
    Real u_ref = col.u_col(0);
    Real v_ref = col.v_col(0);
    Real thv_exc = (wtv0 > Real(0.0))
                       ? Kokkos::min(Real(0.5), Real(8.5) * wtv0 / Kokkos::max(Real(0.2), us))
                       : Real(0.0);
    Real thv_parcel = thvl0 + thv_exc;
    Real w_boost2 = (wtv0 > Real(0.0))
                        ? Kokkos::min(Real(4.0), Real(40.0) * wtv0)
                        : Real(0.0);
    Real z_prev = Kokkos::max(Real(5.0), col.z_s(0) - z_sfc);
    Real rib_prev = Real(0.0);
    Real rib_grnd_prev = Real(0.0);
    const Real f_uns_rib = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (wtv0 + Real(1.0e-4)) * Real(5000.0)));
    const Real rib_crit_grnd = Real(0.22) + Real(0.03) * f_uns_rib;
    bool found_pbl = false;
    bool found_pbl_grnd = false;
    for (int k = 1; k < nz; ++k) {
        Real z_agl = col.z_s(k) - z_sfc;
        if (z_agl > Real(5000.0)) break;
        Real th_k  = col.th_bar(k) + col.thp(k);
        Real qv_k  = has_moist ? Kokkos::max(Real(0.0), col.qv(k)) : Real(0.0);
        Real qc_kh = has_moist ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k))) : Real(0.0);
        Real thv_k = th_k * (Real(1.0) + rv_m1 * qv_k - qc_kh);
        if (has_moist && (wtv0 > Real(0.0) || qc0 > Real(1.0e-6)) &&
            qc_kh > Real(1.0e-7) && qc_kh <= Real(1.2e-3) && z_agl <= Real(2500.0)) {
            Real pi_kh  = Kokkos::max(Real(0.2), col.pi_bar(k) + col.pip(k));
            Real thl_kh = th_k - (lv_r / (cp_r * pi_kh)) * qc_kh;
            thv_k = thl_kh * (Real(1.0) + rv_m1 * (qv_k + qc_kh));
        }
        const Real uk = col.u_col(k);
        const Real vk = col.v_col(k);
        const Real buoy_num = (g_r * z_agl / thvl0_s) * (thv_k - thv_parcel);
        if (!found_pbl) {
            Real du = uk - u_ref;
            Real dv = vk - v_ref;
            Real spd2 = du * du + dv * dv + Real(1.0) + w_boost2;
            Real rib = buoy_num / spd2;
            if (rib >= Real(0.25)) {
                Real denom = Kokkos::max(Real(1.0e-6), rib - rib_prev);
                Real frac  = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(0.25) - rib_prev) / denom));
                Real z_int = z_prev + frac * (z_agl - z_prev);
                h_pbl = Kokkos::max(h_pbl_min, z_int);
                found_pbl = true;
            } else {
                h_pbl = Kokkos::max(h_pbl, z_agl);
                rib_prev = rib;
            }
        }
        if (!found_pbl_grnd) {
            Real spd2_grnd = uk * uk + vk * vk + Real(1.0) + w_boost2;
            Real rib_grnd = buoy_num / spd2_grnd;
            if (rib_grnd >= rib_crit_grnd) {
                Real denom = Kokkos::max(Real(1.0e-6), rib_grnd - rib_grnd_prev);
                Real frac  = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (rib_crit_grnd - rib_grnd_prev) / denom));
                Real z_int = z_prev + frac * (z_agl - z_prev);
                h_pbl_grnd = Kokkos::max(h_pbl_grnd_min, z_int);
                found_pbl_grnd = true;
            } else {
                h_pbl_grnd = Kokkos::max(h_pbl_grnd, z_agl);
                rib_grnd_prev = rib_grnd;
            }
        }
        if (found_pbl && found_pbl_grnd) break;
        z_prev = z_agl;
    }
    col.pblh() = h_pbl_grnd;

    // Convective velocity scale w*, Shin-Hong (2015) scale-awareness weights,
    // and nonlocal counter-gradient / EDMF terms for BOTH theta and qv!
    Real wstar  = (wtv0 > Real(0.0)) ? Kokkos::cbrt((g_r / thv0_s) * wtv0 * h_pbl) : Real(0.0);
    Real ws_mix = Kokkos::cbrt(us * us * us + Real(0.6) * wstar * wstar * wstar);

    Real dstar  = Kokkos::max(Real(0.05), dx_eff / Kokkos::max(Real(100.0), h_pbl));
    Real p_nl   = (Real(0.243) * dstar * dstar + Real(0.931) * dstar) /
                  (Real(0.243) * dstar * dstar + Real(0.931) * dstar + Real(1.0));
    Real p_loc  = (dstar * (dstar + Real(1.0))) / (dstar * dstar + dstar + Real(0.25));

    Real gamma_c = (wtv0 > Real(0.0) && wt0 > Real(0.0) && h_pbl > Real(50.0))
                       ? (p_nl * Kokkos::min(Real(0.005), Real(6.8) * wt0 / (Kokkos::max(Real(0.5), ws_mix) * h_pbl)))
                       : Real(0.0);
    Real gamma_q = (has_moist && wtv0 > Real(0.0) && wq0 > Real(0.0) && h_pbl > Real(50.0))
                       ? (p_nl * Kokkos::min(Real(5.0e-6), Real(6.8) * wq0 / (Kokkos::max(Real(0.5), ws_mix) * h_pbl)))
                       : Real(0.0);

    // v5.4.0 WIND-PBL1: Galilean-invariant continental CBL momentum mixing (0-ULP on water / Test 12.2,
    // 0-ULP nocturnal SBL, and 0-ULP on Galilean-shifted Test 23.3). Removes smooth-plains cd_sqrt > 0.052
    // starvation so daytime land CBL momentum mixes cleanly to k=0 with physical Pr_t ~ 0.80.
    Real f_rough = Real(1.0);
    if constexpr (has_land_mask) {
        f_rough = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    }
    const Real wstar_s = (wtv0 > Real(0.0) && wt0 > Real(0.0))
                             ? Kokkos::cbrt((g_r / thv0_s) * wt0 * h_pbl)
                             : Real(0.0);
    const Real ws3  = wstar_s * wstar_s * wstar_s;
    const Real us_s = Real(2.0) * us;
    const Real f_conv_cmt = (wt0 > Real(0.0)) ? Kokkos::min(Real(1.0), wt0 / Real(0.015)) : Real(0.0);
    const Real f_cmt = (ws3 > Real(0.0) && f_rough > Real(0.0))
                           ? (f_rough * f_conv_cmt *
                              (Real(0.55) + Real(0.45) * ws3 / Kokkos::max(Real(1.0e-6), ws3 + us_s * us_s * us_s)))
                           : Real(0.0);

    // Pass 1: Evolve prognostic 1.5-order TKE, blend Shin-Hong/YSU CBL K-profile, check cloud presence,
    //         using a sliding 3-register vertical window (cuts u,v,thp,qv HBM3 reads 3x!) AND
    //         1-level-lagged TKE Thomas forward sweep + immediate back-sub BEFORE Pass 2
    //         (eliminates Pass 3 global HBM3 re-reads of km & tke with 0 extra stack; 100% bit-exact!).
    const bool do_edmf    = (wtv0 > Real(0.0) && wstar > Real(0.1) && h_pbl > Real(150.0));
    const bool do_edmf_cu = do_edmf && has_moist && (h_pbl > Real(200.0));
    const Real z_cu_max   = do_edmf_cu ? Kokkos::min(Real(4000.0), Real(2.5) * h_pbl) : h_pbl;

    bool col_has_qc = false;
    int k_mix_hi = 0;
    int k_mom_hi = 0;
    int k_tke_hi = 0;
    int k_qc_hi  = 0;
    Real z_c   = col.z_s(0);
    Real u_c   = u_ref;
    Real v_c   = v_ref;
    Real th_c  = th0;
    Real qv_c  = qv0;
    Real thv_c = thv0;
    Real z_m   = z_c;
    Real u_m   = u_c;
    Real v_m   = v_c;
    Real th_m  = th_c;
    Real qv_m  = qv_c;
    Real thv_m = thv_c;
    Real qc_prev = Real(0.0);

    Real e_g_prev   = Real(0.0);
    Real e_rho_prev = Real(0.0);
    Real e_dzs_prev = Real(0.0);
    Real e_km_prev  = Real(0.0);
    Real e_val_prev = Real(0.0);

    for (int k = 0; k < nz; ++k) {
        const int km_i = (k > 0) ? (k - 1) : 0;
        const int kp_i = (k + 1 < nz) ? (k + 1) : (nz - 1);

        Real z_p   = z_c;
        Real u_p   = u_c;
        Real v_p   = v_c;
        Real th_p  = th_c;
        Real qv_p  = qv_c;
        Real thv_p = thv_c;
        if (k + 1 < nz) {
            z_p   = col.z_s(kp_i);
            u_p   = col.u_col(kp_i);
            v_p   = col.v_col(kp_i);
            th_p  = col.th_bar(kp_i) + col.thp(kp_i);
            qv_p  = has_moist ? Kokkos::max(Real(0.0), col.qv(kp_i)) : Real(0.0);
            thv_p = th_p * (Real(1.0) + rv_m1 * qv_p);
        }

        Real z_agl   = Kokkos::max(Real(5.0), z_c - z_sfc);
        Real dz_span = Kokkos::max(Real(1.0), z_p - z_m);
        Real inv_dz2 = Real(1.0) / dz_span;

        Real du_dz = (u_p - u_m) * inv_dz2;
        Real dv_dz = (v_p - v_m) * inv_dz2;
        Real shear2 = du_dz * du_dz + dv_dz * dv_dz;
        // Surface-layer law-of-the-wall shear scale at lowest model level:
        // In stable BLs (wtv0 < 0), align k=0 shear velocity with actual surface stress
        // |tau|/rho = Cd * wspd * |U1| = ustar^2 * (|U1|/wspd) so downward LLJ momentum
        // mixing never exceeds surface friction (restores Ekman backing & cuts V10m bias).
        if (k == 0 && has_sfc) {
            Real us_sfc = us;
            if (wtv0 < Real(0.0)) {
                const Real spd0   = Kokkos::sqrt(u_c * u_c + v_c * v_c);
                const Real wspd_s = Kokkos::sqrt(spd0 * spd0 + Real(0.50));
                us_sfc = us * Kokkos::sqrt(spd0 / wspd_s);
            }
            Real s_sfc = us_sfc / (kappa * z_agl);
            shear2 = Kokkos::max(shear2, s_sfc * s_sfc);
        }

        Real thv_c_s = Kokkos::max(Real(140.0), thv_c);
        Real n2 = (g_r / thv_c_s) * (thv_p - thv_m) * inv_dz2;

        Real qc_k = has_moist ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k))) : Real(0.0);
        Real qc_b = has_moist ? ((k > 0) ? qc_prev : qc_k) : Real(0.0);
        Real qc_t = has_moist ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(kp_i))) : Real(0.0);
        const bool cld_b = has_moist && (qc_b > Real(1.0e-5));
        const bool cld_k = has_moist && (qc_k > Real(1.0e-5));
        const bool cld_t = has_moist && (qc_t > Real(1.0e-5));
        // Exact Durran & Klemp (1982) moist Brunt-Vaisala frequency N_m^2:
        //   - Cloud interior (k-1, k, k+1 cloudy): centered saturated N_m^2
        //   - One-sided cloud base (!cld_b && cld_k && cld_t): 0.5 * (dry N_d^2(k-1,k) using theta_vl + moist N_m^2(k,k+1))
        //   - One-sided cloud top  (cld_b && cld_k && !cld_t): 0.5 * (moist N_m^2(k-1,k) + dry N_d^2(k,k+1))
        //   - Sub-cloud cell below LCL (!cld_k && cld_t): compare theta_vl(k+1) vs thv(k-1) to avoid fake LCL condensation kink!
        if (cld_k && cld_b && cld_t) {
            Real pi_t = Kokkos::max(Real(0.05), col.pi_bar(kp_i) + col.pip(kp_i));
            Real pi_b = Kokkos::max(Real(0.05), col.pi_bar(km_i) + col.pip(km_i));
            n2 = pbl_moist_n2_segment(th_m, pi_b, qv_m, qc_b, th_p, pi_t, qv_p, qc_t, inv_dz2);
        } else if (cld_k && cld_t && !cld_b && k > 0 && k + 1 < nz) {
            Real pi_k  = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
            Real pi_t  = Kokkos::max(Real(0.05), col.pi_bar(kp_i) + col.pip(kp_i));
            Real thv_lo_top = (z_agl <= h_pbl && qc_k <= Real(1.2e-3))
                                  ? ((th_c - (lv_r / (cp_r * pi_k)) * qc_k) * (Real(1.0) + rv_m1 * (qv_c + qc_k)))
                                  : thv_c;
            Real n2_lo = (g_r / thv_c_s) * (thv_lo_top - thv_m) / Kokkos::max(Real(1.0), z_c - z_m);
            Real n2_hi = pbl_moist_n2_segment(th_c, pi_k, qv_c, qc_k, th_p, pi_t, qv_p, qc_t,
                                              Real(1.0) / Kokkos::max(Real(1.0), z_p - z_c));
            n2 = Real(0.5) * (n2_lo + n2_hi);
        } else if (cld_k && cld_b && !cld_t && k > 0 && k + 1 < nz) {
            Real pi_k  = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
            Real pi_b  = Kokkos::max(Real(0.05), col.pi_bar(km_i) + col.pip(km_i));
            Real n2_lo = pbl_moist_n2_segment(th_m, pi_b, qv_m, qc_b, th_c, pi_k, qv_c, qc_k,
                                              Real(1.0) / Kokkos::max(Real(1.0), z_c - z_m));
            Real n2_hi = (g_r / thv_c_s) * (thv_p - thv_c) / Kokkos::max(Real(1.0), z_p - z_c);
            n2 = Real(0.5) * (n2_lo + n2_hi);
        } else if (!cld_k && cld_t && z_agl <= h_pbl && qc_t <= Real(1.2e-3) && k + 1 < nz) {
            Real pi_t   = Kokkos::max(Real(0.05), col.pi_bar(kp_i) + col.pip(kp_i));
            Real thvl_p = (th_p - (lv_r / (cp_r * pi_t)) * qc_t) * (Real(1.0) + rv_m1 * (qv_p + qc_t));
            n2 = (g_r / thv_c_s) * (thvl_p - thv_m) * inv_dz2;
        }

        constexpr Real e_floor = Real(1.0e-3);
        Real e_old  = Kokkos::max(e_floor, col.tke(k));
        Real sqrt_e = Kokkos::sqrt(e_old);

        // v5.4.0 WIND-SBL2: Momentum buoyancy frequency n2_mom (leaves scalar n2/Kh 0-ULP untouched):
        //   - At k==0 in nocturnal SBL (wtv0 < 0): include 0->z1 MOST surface-inversion N^2 parity,
        //     smoothly tapered under strong shear / warm advection (u* > 0.25 m/s) so nocturnal fronts
        //     propagate cleanly without stalling while preserving calm-night SBL decoupling (0-ULP u*<=0.25).
        Real n2_mom = n2;
        if (k == 0 && has_sfc && wtv0 < Real(0.0)) {
            const Real zeta_1 = Kokkos::min(
                Real(2.8),
                -(kappa * g_r * z_agl * wtv0) / (thv0_s * Kokkos::max(Real(1.0e-4), us * us * us)));
            const Real n2_sfc = (g_r / thv0_s) * (-wtv0 / Kokkos::max(Real(1.0e-3), kappa * z_agl * us)) *
                                (Real(1.0) + Real(5.0) * Kokkos::min(Real(1.0), zeta_1));
            const Real t_us_sbl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (us - Real(0.25)) / Real(0.30)));
            const Real f_sbl_taper = Real(1.0) - t_us_sbl * t_us_sbl * (Real(3.0) - Real(2.0) * t_us_sbl);
            n2_mom = Kokkos::max(n2_mom, f_sbl_taper * n2_sfc);
        }
        const bool in_cbl_k = (wtv0 > Real(0.0) && wstar > Real(0.05) && z_agl < h_pbl && h_pbl > Real(50.0));
        const Real om_sig_k = in_cbl_k ? (Real(1.0) - z_agl / h_pbl) : Real(0.0);

        // Blackadar + buoyancy + gray-zone scale-aware master mixing length (MYNN l_T ~= 0.08 * h_pbl)
        // v5.4.1: Calibrate SBL k=0 mixing length & surface buoyancy destruction for z_1 = 10 m
        // (dz_0 = 20 m): keep z_1 = 10 m for MOST & vertical grid, while flooring SBL k=0
        // effective height at 16 m so nocturnal cooling is not trapped in a 20 m slab.
        const Real z_sbl_k0 = (k == 0 && has_sfc && wtv0 < Real(0.0))
                                  ? Kokkos::max(z_agl, Real(16.0))
                                  : z_agl;
        Real l_sfc = kappa * z_sbl_k0;
        Real l_inf = Kokkos::min(Real(120.0), Kokkos::max(Real(15.0), Real(0.08) * h_pbl));
        Real l_mix_base = (l_sfc * l_inf) / (l_sfc + l_inf);
        Real l_gz  = Real(0.25) * dx_eff;
        l_mix_base = Kokkos::min(l_mix_base, l_gz);
        Real l_mix = l_mix_base;
        if (n2 > Real(1.0e-6)) {
            Real l_buoy = Real(0.76) * sqrt_e / Kokkos::sqrt(n2);
            l_mix = Kokkos::min(l_mix, Kokkos::max(Real(1.5), l_buoy));
        }
        Real l_mix_m = l_mix_base;
        if (n2_mom > Real(1.0e-6)) {
            Real l_buoy_m = Real(0.76) * sqrt_e / Kokkos::sqrt(n2_mom);
            l_mix_m = Kokkos::min(l_mix_m, Kokkos::max(Real(1.5), l_buoy_m));
        }

        // Operational long-tail MYNN/Louis stable damping for Ri > 0 (neutral/CBL n2 <= 0 untouched):
        //   - Standard MYNN/IFS stable momentum decay fm_s = 1/(1 + 5.5*Ri), fh_s = 1/(0.90*(1 + 8.0*Ri))
        //     curbs nocturnal LLJ over-mixing while keeping windy SBLs actively mixed without collapse.
        //   - Smooth critical-Ri buoyancy efficiency kh_buoy = km_k * (1 + 4*Ri) for n2 > 0
        //     matches exact neutral limit (1.0*km_k at Ri=0), crosses prod/eps = 1 at Ri_crit = 0.31
        //     (down from 0.45), and gives net buoyancy destruction (prod <= 0) for all Ri >= 0.39
        //     (down from 1.00), shutting down runaway shear TKE in capping inversions & nocturnal SBLs.
        Real ri_loc = (n2 > Real(0.0)) ? (n2 / Kokkos::max(Real(1.0e-5), shear2)) : Real(0.0);
        Real ri_mom = (n2_mom > Real(0.0)) ? (n2_mom / Kokkos::max(Real(1.0e-5), shear2)) : Real(0.0);
        Real fm_s   = Real(1.0);
        Real fh_s   = Real(1.0) / Real(0.70);
        if (n2_mom >= Real(0.0)) {
            fm_s = Real(1.0) / (Real(1.0) + Real(5.5) * ri_mom);
        }
        if (n2 >= Real(0.0)) {
            fh_s = Real(1.0) / (Real(0.90) * (Real(1.0) + Real(8.0) * ri_loc));
        }
        // In-cloud turbulent diffusivity caps: keep shallow PBL clouds well-mixed (Kh <= 50 m^2/s),
        // while capping resolved deep convection above h_pbl (Km <= 20, Kh <= 10 m^2/s) to preserve
        // 0-6 km storm shear and prevent non-conserved (theta, qv) updraft cooling / anvil pumping.
        const bool in_cloud_k = (has_moist && qc_k > Real(1.0e-5));
        const bool deep_cld_k = (in_cloud_k && z_agl > h_pbl);
        const Real km_cap = deep_cld_k ? Real(20.0) : Real(350.0);
        const Real kh_cap = deep_cld_k ? Real(10.0) : (in_cloud_k ? Real(50.0) : Real(400.0));
        Real km_k = Kokkos::min(km_cap, c_k * l_mix_m * sqrt_e * fm_s);
        Real kh_k = Kokkos::min(kh_cap, c_k * l_mix * sqrt_e * fh_s);

        // TKE shear production minus buoyancy destruction (Ri_crit = 0.31, prod <= 0 for Ri >= 0.39).
        // At k == 0, apply surface buoyancy flux for BOTH unstable (wtv0 > 0) and stable (wtv0 < 0):
        // scaling stable destruction by km_k / (kappa*z*u_*) yields exact MOST
        // P_s + B_0 = km_k * S_sfc^2 * (1 - z/L) for all e > 0, decoupling calm/strong inversions
        // (z/L >= 1) while preserving active startup & mixing in windy SBLs (z/L < 1).
        Real kh_buoy = (n2 > Real(0.0)) ? (km_k * (Real(1.0) + Real(4.0) * ri_loc)) : kh_k;
        Real prod = km_k * shear2 - kh_buoy * n2;
        if (k == 0 && has_sfc) {
            Real b_sfc = (g_r / thv0_s) * wtv0;
            if (wtv0 > Real(0.0)) {
                prod += b_sfc;
            } else if (wtv0 < Real(0.0)) {
                Real b_sfc_d = km_k * (-b_sfc) / Kokkos::max(Real(1.0e-3), kappa * z_sbl_k0 * us);
                Real b_rem = b_sfc_d - Kokkos::max(Real(0.0), kh_buoy * n2);
                if (b_rem > Real(0.0)) prod -= b_rem;
            }
        } else if (k > 0 && in_cbl_k && f_cmt > Real(0.0)) {
            prod += Real(0.50) * f_cmt * p_nl * (g_r / thv0_s) * wt0 * om_sig_k * om_sig_k;
        }
        Real rho_cur = col.rho_bar(k);
        Real dzs_cur = col.dz_s(k);
        // Cloud-top radiative LW cooling buoyancy production (Lock et al. 2000 / MoisTKE / MYNN-EDMF):
        // drives realistic winter stratocumulus & lake-effect boundary-layer mixing!
        if constexpr (has_rad_tend) {
            if (has_moist && (qc_k > Real(1.0e-6) || (k > 0 && qc_prev > Real(1.0e-6)))) {
                Real dth_rad = col.rad_tend(k);
                if (dth_rad < Real(0.0)) {
                    Real b_rad = Real(0.35) * (g_r / Kokkos::max(Real(150.0), thv_c)) *
                                 (-dth_rad) * dzs_cur;
                    prod += Kokkos::min(Real(0.02), b_rad);
                }
            }
        }
        Real eps_coef = c_eps * sqrt_e / Kokkos::max(Real(1.0), l_mix);
        Real e_new = (e_old + dt_r * Kokkos::max(Real(-0.5) * e_old / dt_r, prod)) /
                     (Real(1.0) + dt_r * eps_coef);
        e_new = Kokkos::max(e_floor, Kokkos::min(Real(25.0), e_new));

        // Guarded nocturnal SBL & free-troposphere floors: allow realistic nocturnal decoupling
        // when Ri > 0.25 without over-collapsing windy nocturnal layers or steep-terrain shear.
        Real km_min = (ri_mom > Real(0.25)) ? Real(0.02) : Real(0.15);
        Real km_upd = Kokkos::max(km_min, Kokkos::min(km_cap, c_k * l_mix_m * Kokkos::sqrt(e_new) * fm_s));
        if (k <= 1 && k + 1 < nz) {
            const Real spd_0 = Kokkos::sqrt(u_c * u_c + v_c * v_c);
            const Real spd_1 = Kokkos::sqrt(u_p * u_p + v_p * v_p);
            const Real d_inv = spd_0 - spd_1 - Real(1.0);
            if (d_inv > Real(0.0)) {
                const Real dz_kh = Kokkos::max(Real(20.0), z_p - z_c);
                km_upd = Kokkos::max(km_upd, Kokkos::min(Real(25.0), Real(0.1024) * dz_kh * d_inv));
            }
        }
        const bool above_sbl_clear = (wtv0 <= Real(0.0) && z_agl > h_pbl && !in_cloud_k);
        Real kh_min = (ri_loc > Real(0.25) || above_sbl_clear) ? Real(0.015) : Real(0.05);
        if (k == 0 && has_sfc && wtv0 < Real(0.0) && z_agl < Real(16.0)) {
            kh_min = Kokkos::max(kh_min, Real(0.06));
        }
        Real kh_upd = Kokkos::max(kh_min, Kokkos::min(kh_cap, c_k * l_mix * Kokkos::sqrt(e_new) * fh_s));

        // Scale-aware convective CBL K-profile for scalars inside z < h_PBL using pure buoyant w*
        // (never shear u*), plus roughness-coupled continental CBL momentum km_cbl (WIND-PBL1;
        // 0-ULP on marine/water columns via f_rough == 0).
        if (in_cbl_k) {
            Real sigma  = z_agl / h_pbl;
            Real om_sig = Real(1.0) - sigma;
            Real w_cbl  = Real(0.8434) * wstar;
            Real f_stab_cbl = Real(1.0);
            if (n2 > Real(0.0)) {
                const Real inv_l_cbl = Real(1.0) / Kokkos::max(Real(20.0), Real(0.08) * h_pbl);
                const Real s2_cbl    = shear2 + (wstar * inv_l_cbl) * (wstar * inv_l_cbl);
                const Real ri_cbl    = n2 / Kokkos::max(Real(1.0e-5), s2_cbl);
                const Real ri_ratio  = ri_cbl * Real(4.0);  // Ri_cbl / 0.25
                f_stab_cbl = Real(1.0) / (Real(1.0) + ri_ratio * ri_ratio);
            }
            Real kh_cbl = f_stab_cbl * (p_loc * kappa * w_cbl * z_agl * om_sig * om_sig) / Real(0.75);
            kh_upd = Kokkos::max(kh_upd, Kokkos::min(kh_cap, kh_cbl));
            if (f_cmt > Real(0.0)) {
                constexpr Real pr_t_cbl = Real(0.80);
                Real km_cbl = pr_t_cbl * f_stab_cbl * f_cmt *
                              (p_loc * kappa * (Real(0.8434) * wstar_s) * z_agl * om_sig * om_sig) / Real(0.75);
                km_upd = Kokkos::max(km_upd, Kokkos::min(km_cap, km_cbl));
            }
        }

        col.km(k) = km_upd;
        if constexpr (has_kh_acc) {
            col.kh(k) = kh_upd;
        }
        if constexpr (has_sigma_s_acc) {
            const Real pi_k  = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
            const Real pi_b  = Kokkos::max(Real(0.05), col.pi_bar(km_i) + col.pip(km_i));
            const Real pi_t  = Kokkos::max(Real(0.05), col.pi_bar(kp_i) + col.pip(kp_i));
            const Real T_k   = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), th_c * pi_k));
            const Real p_k   = static_cast<Real>(phys::p0) * (pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k));
            const Real qs_k  = pbl_qsat_liquid(T_k, p_k);
            const Real thl_b = (has_moist && qc_b > Real(1.0e-12)) ? (th_m - (lv_r / (cp_r * pi_b)) * qc_b) : th_m;
            const Real thl_t = (has_moist && qc_t > Real(1.0e-12)) ? (th_p - (lv_r / (cp_r * pi_t)) * qc_t) : th_p;
            const Real qt_b  = qv_m + qc_b;
            const Real qt_t  = qv_p + qc_t;
            const auto sv = pbl_subgrid_sigma_s(
                T_k, pi_k, qs_k, z_agl, e_new,
                (thl_t - thl_b) * inv_dz2, (qt_t - qt_b) * inv_dz2, n2,
                Kokkos::max(Real(100.0), h_pbl));
            col.sigma_s(k) = sv.sigma_s;
        }
        scr.kh_col(k) = kh_upd;
        const Real fo_thresh  = Real(5.0e-5) * dzs_cur * dzs_cur;
        const bool in_pbl_k   = (z_agl <= h_pbl);
        const bool in_pbl_mom = (z_agl <= Kokkos::max(Real(100.0), h_pbl));
        if (has_moist && qc_k > Real(1.0e-12)) {
            col_has_qc = true;
            k_qc_hi = k;
            k_mix_hi = k;
        }
        if (in_pbl_k || (do_edmf_cu && z_agl <= z_cu_max) || dt_r * kh_upd > fo_thresh) k_mix_hi = k;
        if (in_pbl_mom || dt_r * km_upd > fo_thresh) k_mom_hi = k;
        if (k == k_mom_hi || e_new > e_floor + Real(1.0e-5) || e_old > e_floor + Real(1.0e-5)) {
            k_tke_hi = k;
        }

        // 1-level-lagged implicit TKE Thomas forward sweep for row r = k - 1 (reuses c_p, d_th before Pass 2)
        if (k > 0) {
            const int r = k - 1;
            Real inv_cap_e = Real(1.0) / Kokkos::max(Real(1.0e-4), e_rho_prev * e_dzs_prev);
            Real a_e = (r > 0) ? (-dt_r * e_g_prev * inv_cap_e) : Real(0.0);
            Real g_t_e = Real(0.25) * (e_rho_prev + rho_cur) * (e_km_prev + km_upd) /
                         Kokkos::max(Real(1.0), col.dz_w(k));
            Real c_e = -dt_r * g_t_e * inv_cap_e;
            Real b_e = Real(1.0) - a_e - c_e;
            if (r == 0) {
                Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_e);
                scr.c_p(0)  = c_e * inv_b;
                scr.d_th(0) = e_val_prev * inv_b;
            } else {
                Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_e - a_e * scr.c_p(r - 1));
                scr.c_p(r)  = c_e * inv_den;
                scr.d_th(r) = (e_val_prev - a_e * scr.d_th(r - 1)) * inv_den;
            }
            e_g_prev = g_t_e;
        }
        e_rho_prev = rho_cur;
        e_dzs_prev = dzs_cur;
        e_km_prev  = km_upd;
        e_val_prev = e_new;

        z_m   = z_c;   z_c   = z_p;
        u_m   = u_c;   u_c   = u_p;
        v_m   = v_c;   v_c   = v_p;
        th_m  = th_c;  th_c  = th_p;
        qv_m  = qv_c;  qv_c  = qv_p;
        thv_m = thv_c; thv_c = thv_p;
        qc_prev = qc_k;
    }

    const int k_top_sc  = (nz > 1) ? Kokkos::min(nz - 1, Kokkos::max(1, k_mix_hi + 1)) : 0;
    const int k_top_mom = (nz > 1) ? Kokkos::min(nz - 1, Kokkos::max(1, k_mom_hi + 1)) : 0;
    const int k_top_tke = (nz > 1) ? Kokkos::min(nz - 1, Kokkos::max(1, k_tke_hi + 1)) : 0;
    if (k_mom_top_out != nullptr) *k_mom_top_out = k_top_mom;

    // Complete implicit TKE Thomas top row (r = nz - 1) & back-substitution (skips redundant HBM3
    // writes above k_top_tke where TKE is already at uniform e_floor and quiescent!)
    {
        const int r = nz - 1;
        Real inv_cap_e = Real(1.0) / Kokkos::max(Real(1.0e-4), e_rho_prev * e_dzs_prev);
        Real a_e = (r > 0) ? (-dt_r * e_g_prev * inv_cap_e) : Real(0.0);
        Real b_e = Real(1.0) - a_e;
        if (r == 0) {
            Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_e);
            scr.c_p(0)  = Real(0.0);
            scr.d_th(0) = e_val_prev * inv_b;
        } else {
            Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_e - a_e * scr.c_p(r - 1));
            scr.c_p(r)  = Real(0.0);
            scr.d_th(r) = (e_val_prev - a_e * scr.d_th(r - 1)) * inv_den;
        }
        Real e_next = scr.d_th(r);
        if (r <= k_top_tke) col.tke(r) = Kokkos::max(Real(1.0e-3), e_next);
        for (int k = r - 1; k >= 0; --k) {
            e_next = scr.d_th(k) - scr.c_p(k) * e_next;
            if (k <= k_top_tke) col.tke(k) = Kokkos::max(Real(1.0e-3), e_next);
        }
    }

    // Diagnostic-only SBL (wtv0 < 0) PBLH frame-consistency refinement:
    // Ground-relative Ri_b (h_pbl_grnd) mixes a ground-referenced wind denominator (u^2 + v^2)
    // with a level-0-referenced buoyancy numerator (thv - thvl0), over-deepening windy nocturnal
    // SBL diagnostics above the active turbulent layer. Smoothly blend h_pbl_grnd (C^1 as
    // wtv0 -> 0^-) with the MYNN TKE-decay height (e <= max(0.01, 0.05 * e_max)), capped at
    // h_pbl_grnd and floored at h_pbl_grnd_min (35 m land / 100 m water). Internal h_pbl and
    // all wtv0 >= 0 columns remain strictly 0-ULP untouched.
    if (wtv0 < Real(0.0)) {
        const Real z_scan_max = Kokkos::min(h_pbl_grnd, Real(300.0));
        Real e_max = Kokkos::max(Real(0.0), col.tke(0));
        int k_max  = 0;
        for (int k = 1; k < nz; ++k) {
            const Real z_agl = col.z_s(k) - z_sfc;
            const Real ek    = Kokkos::max(Real(0.0), col.tke(k));
            if (z_agl > z_scan_max || ek <= Kokkos::max(Real(0.01), Real(0.05) * e_max)) break;
            if (ek > e_max) {
                e_max = ek;
                k_max = k;
            }
        }
        const Real e_crit = Kokkos::max(Real(0.01), Real(0.05) * e_max);
        Real h_tke = h_pbl_grnd;
        if (e_max <= e_crit) {
            h_tke = h_pbl_grnd_min;
        } else {
            Real z_p = Kokkos::max(Real(5.0), col.z_s(k_max) - z_sfc);
            Real e_p = e_max;
            for (int k = k_max + 1; k < nz; ++k) {
                const Real z_agl = col.z_s(k) - z_sfc;
                const Real ek    = Kokkos::max(Real(0.0), col.tke(k));
                if (ek <= e_crit) {
                    const Real den  = Kokkos::max(Real(1.0e-6), e_p - ek);
                    const Real frac = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (e_p - e_crit) / den));
                    h_tke = Kokkos::max(h_pbl_grnd_min, z_p + frac * (z_agl - z_p));
                    break;
                }
                if (z_agl >= h_pbl_grnd) break;
                z_p = z_agl;
                e_p = ek;
            }
        }
        const Real t_sbl = Kokkos::min(Real(1.0), (-wtv0) / Real(2.5e-3));
        const Real w_sbl = t_sbl * t_sbl * (Real(3.0) - Real(2.0) * t_sbl);
        const Real h_sbl = h_pbl_grnd + w_sbl * (Kokkos::min(h_pbl_grnd, h_tke) - h_pbl_grnd);
        col.pblh() = Kokkos::max(h_pbl_grnd_min, h_sbl);
    }

    // Pass 2: Active-column implicit vertical mixing over k = 0..k_top_sc:
    //   - Clear columns (!col_has_qc): mix (theta, qv) directly (zero overhead, bit-identical)
    //   - Cloudy columns (col_has_qc): mix conserved liquid-water variables (theta_l, q_t = qv + qc)
    //     so well-mixed stratocumulus & cloud interiors suffer ZERO spurious moist-adiabat drift,
    //     then reconstruct (theta, qv, qc) cleanly in Pass 2b preserving exact total water & theta_l
    //     while leaving condensation/Twomey CCN/mixed-phase ice partitioning to P3!
    const Real sfc_flux_th = sfc_hfx / (cp_r * pi0);
    const Real sfc_flux_qv = has_moist ? (sfc_lhfx / l_sfc_eff) : Real(0.0);
    const Real inv_hpbl    = ((gamma_c > Real(0.0)) || (gamma_q > Real(0.0)))
                                 ? (Real(1.0) / h_pbl)
                                 : Real(0.0);
    Real eps_ent = do_edmf ? (Real(0.8) / h_pbl) : Real(0.0);
    // v5.3.4 P0-P1: Siebesma (2003) BOMEX shallow-Cu entrainment floor (2.5e-3 m^-1)
    Real eps_cu  = do_edmf_cu ? Kokkos::max(Real(0.8) / h_pbl, Real(2.5e-3)) : Real(0.0);
    if constexpr (has_spp_edmf) {
        const Real m_ent = col.spp_edmf_ent();
        if (m_ent != Real(1.0)) {
            eps_ent *= m_ent;
            eps_cu  *= m_ent;
        }
    }
    constexpr Real p0_r = static_cast<Real>(phys::p0);
    Real w2_up = do_edmf ? Kokkos::max(Real(0.25), Real(0.5) * wstar * wstar) : Real(0.0);
    bool plume_active = do_edmf;
    // Use non-negative sensible/latent surface plume excesses & virtual buoyancy so moist-driven
    // marine boundary layers (HFX < 0, LHFX > 0 -> wtv0 > 0) sustain physical EDMF transport!
    Real th_up = (col_has_qc ? thl0 : th0) +
                 (do_edmf ? Kokkos::min(Real(1.2), Real(1.5) * Kokkos::max(Real(0.0), wt0) / Kokkos::max(Real(0.3), ws_mix))
                          : Real(0.0));
    Real qv_up = (col_has_qc ? qt0 : qv0) +
                 (do_edmf && has_moist
                      ? Kokkos::min(Real(1.2e-3), Real(1.5) * Kokkos::max(Real(0.0), wq0) / Kokkos::max(Real(0.3), ws_mix))
                      : Real(0.0));

    Real g_prev     = Real(0.0);
    Real mf_prev    = Real(0.0);
    Real cg_th_prev = Real(0.0);
    Real cg_qv_prev = Real(0.0);
    Real rho_k      = col.rho_bar(0);
    Real kh_k       = scr.kh_col(0);

    for (int k = 0; k <= k_top_sc; ++k) {
        Real inv_cap = Real(1.0) / Kokkos::max(Real(1.0e-4), rho_k * col.dz_s(k));
        Real a_k = Real(0.0);
        Real c_k_mat = Real(0.0);

        Real th_k_env = col.th_bar(k) + col.thp(k);
        Real qv_k_env = has_moist ? Kokkos::max(Real(0.0), col.qv(k)) : Real(0.0);
        if (col_has_qc) {
            Real qc_k0 = Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k)));
            if (qc_k0 > Real(1.0e-12)) {
                Real pi_k0 = Kokkos::max(Real(0.2), col.pi_bar(k) + col.pip(k));
                th_k_env -= (lv_r / (cp_r * pi_k0)) * qc_k0;
                qv_k_env += qc_k0;
            }
        }
        Real rhs_th = th_k_env;
        Real rhs_qv = qv_k_env;

        if (k > 0) {
            a_k = -dt_r * g_prev * inv_cap;
            rhs_th += dt_r * cg_th_prev * inv_cap;
            if (has_moist) rhs_qv += dt_r * cg_qv_prev * inv_cap;
        } else {
            rhs_th += dt_r * sfc_flux_th * inv_cap;
            if (has_moist) rhs_qv += dt_r * sfc_flux_qv * inv_cap;
        }

        Real mf_cur = Real(0.0);
        if (k < k_top_sc) {
            Real rho_next = col.rho_bar(k + 1);
            Real kh_next  = scr.kh_col(k + 1);
            Real rho_t    = Real(0.5) * (rho_k + rho_next);
            // Patankar (1980) harmonic interface diffusivity for unstable BLs (wtv0 > 0) prevents
            // sharp capping inversions (high Kh below, laminar Kh above) from being breached by
            // arithmetic averaging while remaining ~identical inside smooth mixed layers and keeping
            // nocturnal stable BLs (wtv0 <= 0) 0-ULP bit-identical!
            Real kh_t     = (wtv0 > Real(0.0))
                                ? ((Real(2.0) * kh_k * kh_next) / Kokkos::max(Real(1.0e-6), kh_k + kh_next))
                                : (Real(0.5) * (kh_k + kh_next));
            // v5.4.1 PBL-1: Bounded Tennekes/YSU buoyancy + mechanical shear CBL-top inversion entrainment
            // strictly at the capping-inversion interface (z_s(k) <= h_pbl < z_s(k+1)) when wtv0 > 0 && wt0 > 0,
            // gated OFF for cloud/near-saturated tops (RH > 0.92 or qc > 1e-5 kg/kg) to stop low-cloud burn-off,
            // with smooth convective-onset shear ramp min(1, wt0/0.03), strong-inversion shear damping,
            // and 0.0040 m/s cap so clear CBLs recover warm daytime entrainment.
            if (wtv0 > Real(0.0) && wt0 > Real(0.0) &&
                (col.z_s(k) - z_sfc) <= h_pbl && (col.z_s(k + 1) - z_sfc) > h_pbl &&
                (!has_moist || static_cast<Real>(col.qc(k)) <= Real(1.0e-5))) {
                const Real th_k_raw = col.th_bar(k) + col.thp(k);
                const Real th_n_raw = col.th_bar(k + 1) + col.thp(k + 1);
                const Real qv_k_raw = has_moist ? Kokkos::max(Real(0.0), col.qv(k)) : Real(0.0);
                const Real qv_n_raw = has_moist ? Kokkos::max(Real(0.0), col.qv(k + 1)) : Real(0.0);
                bool near_sat_top = false;
                if (has_moist) {
                    const Real pi_k_e = Kokkos::max(Real(0.2), col.pi_bar(k) + col.pip(k));
                    const Real T_k_e  = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), th_k_raw * pi_k_e));
                    const Real p_k_e  = p0_r * (pi_k_e * pi_k_e * pi_k_e * Kokkos::sqrt(pi_k_e));
                    const Real qs_k_e = pbl_qsat_liquid(T_k_e, p_k_e);
                    near_sat_top = (qv_k_raw > Real(0.92) * qs_k_e);
                }
                const Real dthv_ent = th_n_raw * (Real(1.0) + rv_m1 * qv_n_raw) -
                                      th_k_raw * (Real(1.0) + rv_m1 * qv_k_raw);
                if (!near_sat_top && dthv_ent > Real(0.4)) {
                    const Real t_inv       = Kokkos::min(Real(1.0), (dthv_ent - Real(0.4)) / Real(0.6));
                    const Real f_inv       = t_inv * t_inv * (Real(3.0) - Real(2.0) * t_inv);
                    const Real dqv_d       = Kokkos::max(Real(0.0), qv_k_raw - qv_n_raw);
                    const Real f_q         = Real(1.0) / (Real(1.0) + dqv_d / Real(1.5e-3));
                    const Real dthv_lid    = Kokkos::max(Real(0.0), dthv_ent - Real(1.6));
                    const Real f_eml       = Real(1.0) / (Real(1.0) + Real(1.5) * dthv_lid * dthv_lid);
                    const Real f_onset     = Kokkos::min(Real(1.0), wt0 / Real(0.03));
                    const Real f_shear_inv = Real(1.0) / (Real(1.0) + Real(0.5) * dthv_ent * dthv_ent);
                    const Real shear_ent   = f_onset * f_shear_inv * Real(5.0) * (us * us * us) * thv0_s /
                                             (g_r * Kokkos::max(Real(80.0), h_pbl));
                    const Real w_e_raw     = (Real(0.18) * wt0 + shear_ent) / Kokkos::max(Real(0.75), dthv_ent);
                    const Real w_ent       = f_inv * f_q * f_eml * Kokkos::min(Real(0.0040), w_e_raw);
                    kh_t = Kokkos::max(kh_t, w_ent * Kokkos::max(Real(1.0), col.dz_w(k + 1)));
                }
            }
            const Real dz_w_next = Kokkos::max(Real(1.0), col.dz_w(k + 1));
            Real g_t      = rho_t * kh_t / dz_w_next;

            // Implicit upwind EDMF compensating subsidence on super-diagonal + conserved buoyant plume flux
            Real cg_th_t = Real(0.0);
            Real cg_qv_t = Real(0.0);
            Real z_f = col.z_w(k + 1) - z_sfc;
            if (plume_active && z_f > Real(0.0) && z_f < z_cu_max) {
                const bool in_subcloud = (z_f < h_pbl);
                // Raw environmental (th, qv, qc) at k and k+1 for exact virtual buoyancy & static stability
                const Real th_cur_raw   = col.th_bar(k) + col.thp(k);
                const Real qv_cur_raw   = has_moist ? Kokkos::max(Real(0.0), col.qv(k)) : Real(0.0);
                const Real qc_cur_raw   = (has_moist && col_has_qc) ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k))) : Real(0.0);
                const Real thv_env_cur  = th_cur_raw * (Real(1.0) + rv_m1 * qv_cur_raw - qc_cur_raw);
                const Real th_next_raw  = col.th_bar(k + 1) + col.thp(k + 1);
                const Real qv_next_raw  = has_moist ? Kokkos::max(Real(0.0), col.qv(k + 1)) : Real(0.0);
                const Real qc_next_raw  = (has_moist && col_has_qc) ? Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k + 1))) : Real(0.0);
                const Real thv_env_next = th_next_raw * (Real(1.0) + rv_m1 * qv_next_raw - qc_next_raw);

                // v5.3.6 PHYS-P1b: Buoyancy-sorting static-stability lateral entrainment boost above h_pbl
                // when dthv_env/dz exceeds +5.5 K/km (strong EML capping lids), keeping BOMEX trade-Cu
                // (~2.5 K/km) and uncapped convective initiation 0-ULP untouched.
                Real eps_cu_eff = eps_cu;
                if (!in_subcloud) {
                    const Real dthv_dz_env = (thv_env_next - thv_env_cur) / dz_w_next;
                    const Real stab_exc    = Kokkos::max(Real(0.0), dthv_dz_env - Real(0.0055));
                    eps_cu_eff += Real(1.8) * stab_exc;
                }
                const Real ent_f = in_subcloud
                                       ? Kokkos::min(Real(0.35), eps_ent * col.dz_s(k))
                                       : Kokkos::min(Real(0.80), eps_cu_eff * col.dz_s(k));
                // Entrain clean environmental (th_k_env, qv_k_env), never rhs_th which already includes cg_th_prev!
                th_up = (Real(1.0) - ent_f) * th_up + ent_f * th_k_env;
                if (has_moist) qv_up = (Real(1.0) - ent_f) * qv_up + ent_f * qv_k_env;

                Real ql_up  = Real(0.0);
                Real thv_up = th_up * (Real(1.0) + rv_m1 * qv_up);
                if (do_edmf_cu) {
                    const Real pi_n = Kokkos::max(Real(0.2), col.pi_bar(k + 1) + col.pip(k + 1));
                    const Real p_n  = p0_r * (pi_n * pi_n * pi_n * Kokkos::sqrt(pi_n));
                    ql_up = pbl_plume_condense(th_up, qv_up, pi_n, p_n);
                    if (ql_up > Real(1.0e-7)) {
                        const Real th_act_up = th_up + (lv_r / (cp_r * pi_n)) * ql_up;
                        thv_up = th_act_up * (Real(1.0) + rv_m1 * (qv_up - ql_up) - ql_up);
                    }
                }

                // Prognostic plume vertical kinetic energy w2_up (Soares 2004 / HRRR MYNN-EDMF)
                const Real b_up = g_r * (thv_up - thv_env_next) / Kokkos::max(Real(140.0), thv_env_next);
                w2_up = (w2_up + b_up * col.dz_s(k)) / (Real(1.0) + Real(2.0) * ent_f);

                Real mf_dry = Real(0.0);
                if (in_subcloud && thv_up > thv_env_next) {
                    const Real sig = z_f / h_pbl;
                    const Real w_u = Kokkos::min(Real(2.0), (p_nl * wstar) * Kokkos::cbrt(sig) * (Real(1.0) - sig));
                    mf_dry = rho_t * Real(0.035) * w_u;
                }

                Real mf_cu = Real(0.0);
                if (do_edmf_cu && (!in_subcloud || z_f >= Real(0.85) * h_pbl)) {
                    if (ql_up <= Real(1.0e-7) || w2_up <= Real(0.0)) {
                        if (!in_subcloud) plume_active = false;
                    } else {
                        const Real f_res = Kokkos::max(
                            Real(0.0), Kokkos::min(Real(1.0), Real(1.0) - qc_next_raw / Real(2.0e-4)));
                        const Real w_cu  = Kokkos::min(Real(2.0), Kokkos::sqrt(w2_up));
                        // v5.3.4 P0-P1: Physical Siebesma/Neggers shallow-Cu area (a_cu=0.005)
                        // with exponential cloud-layer detrainment decay (400 m e-folding above 0.85*h_pbl).
                        // Preserves 0-ULP on Km/winds, nocturnal SBL (wtv0<=0), dry CBL (ql_up==0),
                        // and resolved deep convection (qc >= 2e-4 -> f_res == 0).
                        const Real f_det = Kokkos::exp(
                            -Kokkos::max(Real(0.0), z_f - Real(0.85) * h_pbl) / Real(400.0));
                        mf_cu = rho_t * Real(0.005) * p_nl * f_res * f_det * w_cu;
                    }
                }

                // Smooth cloud-base bridge (z_f >= 0.85*h_pbl when saturated); dry CBL strictly < h_pbl
                mf_cur = in_subcloud ? Kokkos::max(mf_dry, mf_cu) : mf_cu;
                if (mf_cur > Real(0.0)) {
                    cg_th_t += mf_cur * th_up;
                    if (has_moist) cg_qv_t += mf_cur * qv_up;
                }
            }
            c_k_mat = -dt_r * (g_t + mf_cur) * inv_cap;

            if ((gamma_c > Real(0.0) || gamma_q > Real(0.0)) && z_f < h_pbl) {
                Real shape = Real(1.0) - z_f * inv_hpbl;
                Real cg_scale = (mf_cur > Real(0.0)) ? Real(0.25) : Real(1.0);
                if (gamma_c > Real(0.0)) {
                    cg_th_t += cg_scale * rho_t * kh_t * gamma_c * shape;
                }
                if (has_moist && gamma_q > Real(0.0)) {
                    cg_qv_t += cg_scale * rho_t * kh_t * gamma_q * shape;
                }
            }
            if (cg_th_t != Real(0.0)) {
                rhs_th -= dt_r * cg_th_t * inv_cap;
            }
            if (has_moist && cg_qv_t > Real(0.0)) {
                // Conservative positivity safeguard: cap total upward nonlocal qv flux at 50% cell moisture
                Real q_avail = Kokkos::max(Real(0.0), rhs_qv);
                Real max_cg  = Real(0.5) * q_avail / Kokkos::max(Real(1.0e-12), dt_r * inv_cap);
                if (cg_qv_t > max_cg) cg_qv_t = max_cg;
                rhs_qv -= dt_r * cg_qv_t * inv_cap;
            }

            g_prev     = g_t;
            cg_th_prev = cg_th_t;
            cg_qv_prev = cg_qv_t;
            rho_k      = rho_next;
            kh_k       = kh_next;
        }

        // Exact M-matrix diagonal: compensating subsidence enters from k+1 (-mf_cur) and exits to k-1 (+mf_prev)
        Real b_k = Real(1.0) - a_k - c_k_mat + dt_r * (mf_prev - mf_cur) * inv_cap;
        mf_prev = mf_cur;
        if (k == 0) {
            Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k);
            scr.c_p(0)  = c_k_mat * inv_b;
            scr.d_th(0) = rhs_th * inv_b;
            if (has_moist) scr.d_qv(0) = rhs_qv * inv_b;
        } else {
            Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k - a_k * scr.c_p(k - 1));
            scr.c_p(k)  = c_k_mat * inv_den;
            scr.d_th(k) = (rhs_th - a_k * scr.d_th(k - 1)) * inv_den;
            if (has_moist) scr.d_qv(k) = (rhs_qv - a_k * scr.d_qv(k - 1)) * inv_den;
        }
    }

    Real th_next = scr.d_th(k_top_sc);
    Real qv_next = has_moist ? scr.d_qv(k_top_sc) : Real(0.0);
    {
        Real th_out = th_next;
        if constexpr (has_rad_tend) {
            if (apply_rad_tend) th_out += dt_r * col.rad_tend(k_top_sc);
        }
        if (Kokkos::isfinite(th_out)) col.thp(k_top_sc) = th_out - col.th_bar(k_top_sc);
    }
    if (has_moist) col.qv(k_top_sc) = Kokkos::max(Real(0.0), qv_next);

    for (int k = k_top_sc - 1; k >= 0; --k) {
        Real cp_k = scr.c_p(k);
        th_next = scr.d_th(k) - cp_k * th_next;
        Real th_out = th_next;
        if constexpr (has_rad_tend) {
            if (apply_rad_tend) th_out += dt_r * col.rad_tend(k);
        }
        if (Kokkos::isfinite(th_out)) col.thp(k) = th_out - col.th_bar(k);
        if (has_moist) {
            qv_next = scr.d_qv(k) - cp_k * qv_next;
            col.qv(k) = Kokkos::max(Real(0.0), qv_next);
        }
    }
    if constexpr (has_rad_tend) {
        if (apply_rad_tend) {
            for (int k = k_top_sc + 1; k < nz; ++k) {
                Real th_out = col.thp(k) + dt_r * col.rad_tend(k);
                if (Kokkos::isfinite(th_out)) col.thp(k) = th_out;
            }
        }
    } else {
        (void)apply_rad_tend;
    }

    // Pass 2b: Cloudy columns only (~10% of domain) — reuse (c_p, d_th, d_qv) over active 0..k_top_qc!
    if (col_has_qc) {
        const int k_top_qc = (nz > 1) ? Kokkos::min(nz - 1, Kokkos::max(k_top_sc, k_qc_hi + 1)) : 0;
        g_prev = Real(0.0);
        rho_k  = col.rho_bar(0);
        kh_k   = scr.kh_col(0);
        for (int k = 0; k <= k_top_qc; ++k) {
            Real inv_cap = Real(1.0) / Kokkos::max(Real(1.0e-4), rho_k * col.dz_s(k));
            Real a_k = (k > 0) ? (-dt_r * g_prev * inv_cap) : Real(0.0);
            Real c_k_mat = Real(0.0);
            if (k < k_top_qc) {
                Real rho_next = col.rho_bar(k + 1);
                Real kh_next  = scr.kh_col(k + 1);
                // v5.3.3 P0-R2: Match Pass 2 Patankar (1980) harmonic kh_t for unstable BLs (wtv0 > 0)
                // so qc/nc do not leak across sharp stratus caps while keeping nocturnal SBLs (wtv0 <= 0)
                // exact 0-ULP bit-identical!
                Real g_t = (wtv0 > Real(0.0))
                               ? ((Real(0.5) * (rho_k + rho_next)) *
                                  ((Real(2.0) * kh_k * kh_next) / Kokkos::max(Real(1.0e-6), kh_k + kh_next)) /
                                  Kokkos::max(Real(1.0), col.dz_w(k + 1)))
                               : (Real(0.25) * (rho_k + rho_next) * (kh_k + kh_next) /
                                  Kokkos::max(Real(1.0), col.dz_w(k + 1)));
                c_k_mat = -dt_r * g_t * inv_cap;
                g_prev  = g_t;
                rho_k   = rho_next;
                kh_k    = kh_next;
            }
            Real b_k = Real(1.0) - a_k - c_k_mat;
            Real rhs_qc = static_cast<Real>(col.qc(k));
            Real rhs_nc = Real(0.0);
            if constexpr (has_nc_acc) rhs_nc = static_cast<Real>(col.nc(k));
            if (k == 0) {
                Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k);
                scr.c_p(0)  = c_k_mat * inv_b;
                scr.d_th(0) = rhs_qc * inv_b;
                if constexpr (has_nc_acc) scr.d_qv(0) = rhs_nc * inv_b;
            } else {
                Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k - a_k * scr.c_p(k - 1));
                scr.c_p(k)  = c_k_mat * inv_den;
                scr.d_th(k) = (rhs_qc - a_k * scr.d_th(k - 1)) * inv_den;
                if constexpr (has_nc_acc) scr.d_qv(k) = (rhs_nc - a_k * scr.d_qv(k - 1)) * inv_den;
            }
        }
        // Back-substitute (qc, nc) and reconstruct exact (theta, qv, qc) from conserved (theta_l, q_t):
        //   qc_new = min(qc_diff, q_t_new), qv_new = q_t_new - qc_new, theta_new = theta_l_new + alpha_k*qc_new
        // Preserves exact total water & liquid-water potential temperature across PBL+P3!
        Real qc_next = scr.d_th(k_top_qc);
        Real nc_next = Real(0.0);
        if constexpr (has_nc_acc) nc_next = scr.d_qv(k_top_qc);
        for (int k = k_top_qc; k >= 0; --k) {
            if (k < k_top_qc) {
                Real cp_k = scr.c_p(k);
                qc_next = scr.d_th(k) - cp_k * qc_next;
                if constexpr (has_nc_acc) nc_next = scr.d_qv(k) - cp_k * nc_next;
            }
            Real qc_diff = Kokkos::max(Real(0.0), qc_next);
            Real qt_k    = Kokkos::max(Real(0.0), col.qv(k));
            Real qc_new  = Kokkos::min(qc_diff, qt_k);
            col.qc(k)    = qc_new;
            const Real qc_st = static_cast<Real>(col.qc(k));
            const Real qv_new = Kokkos::max(Real(0.0), qt_k - qc_st);
            if (qc_st > Real(1.0e-12)) {
                Real pi_k   = Kokkos::max(Real(0.2), col.pi_bar(k) + col.pip(k));
                Real th_out = col.thp(k) + (lv_r / (cp_r * pi_k)) * qc_st;
                if (Kokkos::isfinite(th_out)) col.thp(k) = th_out;
            }
            col.qv(k) = qv_new;
            if constexpr (has_nc_acc) {
                Real nc_out = Kokkos::max(Real(0.0), nc_next);
                if (qc_new <= Real(1.0e-12)) {
                    nc_out = Real(0.0);
                } else if (qc_diff > Real(1.0e-12) && qc_new < qc_diff) {
                    nc_out *= Kokkos::sqrt(qc_new / qc_diff);
                }
                col.nc(k) = nc_out;
            }
        }
    }

    // Pass 2c (v5.3.8 P12-PHYS1): Optional zero-cost PBL Kh vertical mixing for wildfire smoke tracer
    // (0 HBM3 reads when has_smoke == false; reuses scr.c_p / scr.d_th with exact mass conservation).
    if constexpr (has_smoke_acc) {
        bool col_do_smoke = true;
        if constexpr (has_smoke_flag) col_do_smoke = col.has_smoke();
        if (col_do_smoke) {
            g_prev = Real(0.0);
            rho_k  = col.rho_bar(0);
            kh_k   = scr.kh_col(0);
            for (int k = 0; k <= k_top_sc; ++k) {
                Real inv_cap = Real(1.0) / Kokkos::max(Real(1.0e-4), rho_k * col.dz_s(k));
                Real a_k = (k > 0) ? (-dt_r * g_prev * inv_cap) : Real(0.0);
                Real c_k_mat = Real(0.0);
                if (k < k_top_sc) {
                    Real rho_next = col.rho_bar(k + 1);
                    Real kh_next  = scr.kh_col(k + 1);
                    Real kh_t = (wtv0 > Real(0.0))
                                    ? ((Real(2.0) * kh_k * kh_next) / Kokkos::max(Real(1.0e-6), kh_k + kh_next))
                                    : (Real(0.5) * (kh_k + kh_next));
                    Real g_t = Real(0.5) * (rho_k + rho_next) * kh_t / Kokkos::max(Real(1.0), col.dz_w(k + 1));
                    c_k_mat = -dt_r * g_t * inv_cap;
                    g_prev  = g_t;
                    rho_k   = rho_next;
                    kh_k    = kh_next;
                }
                Real b_k = Real(1.0) - a_k - c_k_mat;
                Real rhs_smk = Kokkos::max(Real(0.0), static_cast<Real>(col.q_smoke(k)));
                if (k == 0) {
                    Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k);
                    scr.c_p(0)  = c_k_mat * inv_b;
                    scr.d_th(0) = rhs_smk * inv_b;
                } else {
                    Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k - a_k * scr.c_p(k - 1));
                    scr.c_p(k)  = c_k_mat * inv_den;
                    scr.d_th(k) = (rhs_smk - a_k * scr.d_th(k - 1)) * inv_den;
                }
            }
            using SmokeT = std::remove_cvref_t<decltype(col.q_smoke(0))>;
            Real smk_next = scr.d_th(k_top_sc);
            col.q_smoke(k_top_sc) = static_cast<SmokeT>(Kokkos::max(Real(0.0), smk_next));
            for (int k = k_top_sc - 1; k >= 0; --k) {
                smk_next = scr.d_th(k) - scr.c_p(k) * smk_next;
                col.q_smoke(k) = static_cast<SmokeT>(Kokkos::max(Real(0.0), smk_next));
            }
        }
    }
}

// Backward-compatible default entry point (thread-local stack scratch, ideal for CPU OpenMP & unit tests)
template <int MAX_K = PBL_MAX_NZ, typename PBLColumnAccessor>
ECHO_INLINE void step_pbl_scalars_and_tke_column(PBLColumnAccessor& col, int nz, double dt,
                                                 Real dx_eff, bool has_moist, bool has_sfc,
                                                 bool apply_rad_tend = false,
                                                 int* k_mom_top_out = nullptr) {
    if (nz <= 0 || nz > MAX_K) return;
    LocalPBLScalarScratch<MAX_K> scr;
    step_pbl_scalars_and_tke_column_impl(col, scr, nz, dt, dx_eff, has_moist, has_sfc,
                                         apply_rad_tend, k_mom_top_out);
}

// TeamPolicy / GPU shared-memory entry point (PBL-4: 0 B thread-local spill, 0 bank conflicts)
template <typename PBLColumnAccessor>
ECHO_INLINE void step_pbl_scalars_and_tke_column_smem(PBLColumnAccessor& col, Real* smem_base,
                                                      int tid, int stride, int nz, double dt,
                                                      Real dx_eff, bool has_moist, bool has_sfc,
                                                      bool apply_rad_tend = false,
                                                      int* k_mom_top_out = nullptr) {
    if (nz <= 0 || nz > PBL_MAX_NZ) return;
    SmemPBLScalarScratch scr{smem_base, tid, stride, nz};
    step_pbl_scalars_and_tke_column_impl(col, scr, nz, dt, dx_eff, has_moist, has_sfc,
                                         apply_rad_tend, k_mom_top_out);
}

// Shared column-local implicit vertical momentum diffusion (Thomas solve) for u or v,
// with unconditionally stable implicit surface drag on the k=0 diagonal (zero lowest-level oscillation!).
//   sfc_drag_coeff: optional explicit drag coefficient rho0 * Cd * |U0| [kg m^-2 s^-1].
//                   If <= 0 and sfc_tau opposes vel(0), automatically linearizes c_imp = -sfc_tau / vel(0)
//                   onto the k=0 tridiagonal diagonal!
// Required MomColumnAccessor methods:
//   SolverReal rho(int k) const; SolverReal km(int k) const;
//   SolverReal dz_s(int k) const; SolverReal dz_w(int kh) const;
//   Real& vel(int k);
template <typename MomColumnAccessor, typename MomScratch>
ECHO_INLINE void step_pbl_momentum_column_impl(MomColumnAccessor& col, MomScratch& scr,
                                               int nz, double dt,
                                               SolverReal sfc_tau,
                                               SolverReal sfc_drag_coeff,
                                               int k_top_hint) {
    if (nz <= 0) return;
    const int k_min_top = (nz > 1) ? 1 : 0;
    const int k_top = (k_top_hint >= 0) ? Kokkos::min(nz - 1, Kokkos::max(k_min_top, k_top_hint)) : (nz - 1);
    const Real dt_r = static_cast<Real>(dt);
    const Real tau_r = static_cast<Real>(sfc_tau);
    const Real drag_r = static_cast<Real>(sfc_drag_coeff);

    Real rho_k  = static_cast<Real>(col.rho(0));
    Real km_k   = static_cast<Real>(col.km(0));
    Real g_prev = Real(0.0);

    for (int k = 0; k <= k_top; ++k) {
        Real inv_cap   = Real(1.0) / Kokkos::max(Real(1.0e-4), rho_k * static_cast<Real>(col.dz_s(k)));
        Real a_k       = (k > 0) ? (-dt_r * g_prev * inv_cap) : Real(0.0);
        Real c_k       = Real(0.0);
        Real rhs       = col.vel(k);
        Real drag_diag = Real(0.0);

        if (k == 0) {
            if (drag_r > Real(0.0)) {
                drag_diag = dt_r * drag_r * inv_cap;
            } else if (tau_r != Real(0.0)) {
                // Aerodynamic surface drag is strictly dissipative: only implicitly damp when
                // tau_r opposes vel(0). Never explicitly add co-directional neighbor stress on a
                // staggered wind-reversal/rotor face (causes quadratic blowup on steep peaks!).
                if (tau_r * rhs < Real(0.0) && Kokkos::abs(rhs) > Real(1.0e-6)) {
                    Real c_imp = -tau_r / rhs;
                    drag_diag = dt_r * c_imp * inv_cap;
                }
            }
        }

        if (k < k_top) {
            Real rho_next = static_cast<Real>(col.rho(k + 1));
            Real km_next  = static_cast<Real>(col.km(k + 1));
            // v5.4.3 F4b: Pure Patankar harmonic interface momentum diffusivity across all SBL/neutral
            // columns (0-ULP nocturnal SBL preservation) and k >= 1; at k = 0 -> 1 strictly in unstable
            // CBL (wtv0 > 0), use arithmetic mean 0.5*(km_0 + km_1) to relieve the k=0 momentum bottleneck.
            Real km_t = (Real(2.0) * km_k * km_next) / Kokkos::max(Real(1.0e-6), km_k + km_next);
            if (k == 0) {
                bool unstable_cbl = false;
                if constexpr (requires(const MomColumnAccessor& c) { c.is_cbl_unstable(); }) {
                    unstable_cbl = col.is_cbl_unstable();
                } else if constexpr (requires(const MomColumnAccessor& c) { c.wtv0(); }) {
                    unstable_cbl = (col.wtv0() > Real(0.0));
                }
                if (unstable_cbl) {
                    km_t = Real(0.5) * (km_k + km_next);
                }
            }
            Real g_t = Real(0.5) * (rho_k + rho_next) * km_t / Kokkos::max(Real(1.0), static_cast<Real>(col.dz_w(k + 1)));
            c_k    = -dt_r * g_t * inv_cap;
            g_prev = g_t;
            rho_k  = rho_next;
            km_k   = km_next;
        }

        Real b_k = Real(1.0) - a_k - c_k + drag_diag;
        if (k == 0) {
            Real inv_b = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k);
            scr.c_p(0) = c_k * inv_b;
            scr.d_p(0) = rhs * inv_b;
        } else {
            Real inv_den = Real(1.0) / Kokkos::max(Real(1.0e-6), b_k - a_k * scr.c_p(k - 1));
            scr.c_p(k) = c_k * inv_den;
            scr.d_p(k) = (rhs - a_k * scr.d_p(k - 1)) * inv_den;
        }
    }

    constexpr bool has_tofd = requires(const MomColumnAccessor& c, int k, Real v) { c.apply_tofd(k, v); };
    Real v_next = scr.d_p(k_top);
    {
        Real v_out = v_next;
        if constexpr (has_tofd) v_out = col.apply_tofd(k_top, v_out);
        col.vel(k_top) = v_out;
    }
    for (int k = k_top - 1; k >= 0; --k) {
        v_next = scr.d_p(k) - scr.c_p(k) * v_next;
        Real v_out = v_next;
        if constexpr (has_tofd) v_out = col.apply_tofd(k, v_out);
        col.vel(k) = v_out;
    }
}

template <int MAX_K = PBL_MAX_NZ, typename MomColumnAccessor>
ECHO_INLINE void step_pbl_momentum_column(MomColumnAccessor& col, int nz, double dt,
                                          SolverReal sfc_tau,
                                          SolverReal sfc_drag_coeff = SolverReal(0.0),
                                          int k_top_hint = -1) {
    if (nz <= 0 || nz > MAX_K) return;
    LocalPBLMomScratch<MAX_K> scr;
    step_pbl_momentum_column_impl(col, scr, nz, dt, sfc_tau, sfc_drag_coeff, k_top_hint);
}

template <typename MomColumnAccessor>
ECHO_INLINE void step_pbl_momentum_column_smem(MomColumnAccessor& col, Real* smem_base,
                                               int tid, int stride, int nz, double dt,
                                               SolverReal sfc_tau,
                                               SolverReal sfc_drag_coeff = SolverReal(0.0),
                                               int k_top_hint = -1) {
    if (nz <= 0 || nz > PBL_MAX_NZ) return;
    SmemPBLMomScratch scr{smem_base, tid, stride, nz};
    step_pbl_momentum_column_impl(col, scr, nz, dt, sfc_tau, sfc_drag_coeff, k_top_hint);
}

// Scale-aware Lott & Miller (1997) / McFarlane (1987) Orographic Gravity-Wave Drag + Low-Level Blocking.
// - Exits on line 1 when sig_h <= 10 m (0 FLOPs on ocean/plains/flat tests).
// - Source level k_src requires U_||(k_src) > 0.5 m/s; critical level U_||(k) <= 0.5 sets tau[k] = 0
//   so sub-critical layer k - 1 absorbs tau[k - 1] - 0 (exact sum_k Delta(tau) === tau_0, zero leak!).
// - Backward-Euler vector split damps U_|| by (lam_blk + lam_gw) and U_perp by lam_blk only (0 sign flip).
//
// Required OGWDColumnAccessor methods:
//   Real u_val(int k) const; Real v_val(int k) const; Real thv(int k) const;
//   Real rho(int k) const;   Real z_agl(int k) const; Real dz_s(int k) const;
//   void write_face(int k, Real val) const;
template <typename OGWDColumnAccessor, typename OGWDScratch>
ECHO_INLINE void step_pbl_ogwd_column_impl(const OGWDColumnAccessor& col, OGWDScratch& scr,
                                           int nz, double dt,
                                           Real dx_eff, Real sig_h, bool is_u_face) {
    if (sig_h <= Real(10.0) || nz <= 1) return;

    const Real dt_r     = static_cast<Real>(dt);
    constexpr Real g_r  = static_cast<Real>(phys::g);
    constexpr Real fr_c = Real(0.8);
    const Real h_eff    = Kokkos::min(Real(300.0), sig_h);
    const Real f_gz     = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), dx_eff / Real(4000.0)));
    const Real k_eff    = Real(5.0e-5) * f_gz;
    const Real h0_src   = Kokkos::max(Real(200.0), Real(2.0) * h_eff);

    // Sliding 3-register (thv, z) window computes N(k) in Pass 1 -> trims scratch from 8 to 5 arrays!
    Real z_cur   = Kokkos::max(Real(0.0), col.z_agl(0));
    Real thv_cur = Kokkos::max(Real(140.0), col.thv(0));
    Real z_m     = z_cur;
    Real thv_m   = thv_cur;

    Real w_sum = Real(0.0), u0_sum = Real(0.0), v0_sum = Real(0.0), rho0_sum = Real(0.0);
    int k_src_hi = 0;
    for (int k = 0; k < nz; ++k) {
        Real z_p   = z_cur;
        Real thv_p = thv_cur;
        if (k + 1 < nz) {
            z_p   = Kokkos::max(Real(0.0), col.z_agl(k + 1));
            thv_p = Kokkos::max(Real(140.0), col.thv(k + 1));
        }
        const Real uk   = col.u_val(k);
        const Real vk   = col.v_val(k);
        const Real rhok = Kokkos::max(Real(1.0e-4), col.rho(k));
        const Real dzk  = Kokkos::max(Real(1.0), col.dz_s(k));
        scr.u_c(k)   = uk;
        scr.v_c(k)   = vk;
        scr.rho_c(k) = rhok;
        scr.tau(k)   = Real(0.0);

        const Real dz_span = Kokkos::max(Real(1.0), z_p - z_m);
        const Real n2      = Kokkos::max(Real(1.0e-6), (g_r / thv_cur) * (thv_p - thv_m) / dz_span);
        scr.n_c(k)         = Kokkos::sqrt(n2);

        if (k == 0 || z_cur <= h0_src) {
            const Real wk = rhok * dzk;
            w_sum    += wk;
            u0_sum   += wk * uk;
            v0_sum   += wk * vk;
            rho0_sum += wk * rhok;
            k_src_hi  = k;
        }
        z_m   = z_cur;   z_cur   = z_p;
        thv_m = thv_cur; thv_cur = thv_p;
    }
    scr.tau(nz) = Real(0.0);

    const Real inv_w = Real(1.0) / Kokkos::max(Real(1.0e-6), w_sum);
    const Real u0    = u0_sum * inv_w;
    const Real v0    = v0_sum * inv_w;
    const Real s0    = Kokkos::sqrt(u0 * u0 + v0 * v0);
    if (s0 < Real(0.5)) {
        for (int k = 0; k < nz; ++k) col.write_face(k, is_u_face ? scr.u_c(k) : scr.v_c(k));
        return;
    }
    const Real rho0  = rho0_sum * inv_w;
    const Real e0x   = u0 / s0;
    const Real e0y   = v0 / s0;

    Real n0_sum = Real(0.0);
    for (int k = 0; k <= k_src_hi; ++k) {
        const Real dzk = Kokkos::max(Real(1.0), col.dz_s(k));
        n0_sum += scr.rho_c(k) * dzk * scr.n_c(k);
    }
    const Real n0 = Kokkos::max(Real(1.0e-3), n0_sum * inv_w);

    // Low-level blocking depth Z_blk (Lott & Miller 1997)
    const Real fr    = s0 / Kokkos::max(Real(1.0e-3), n0 * h_eff);
    const Real z_blk = Kokkos::max(Real(0.0), Real(2.0) * h_eff * (Real(1.0) - fr / fr_c));

    // Upward gravity-wave stress & Lindzen/McFarlane saturation (strictly conserving tau_0!)
    int k_src = -1;
    for (int k = k_src_hi; k >= 0; --k) {
        if (k < nz - 1 && (scr.u_c(k) * e0x + scr.v_c(k) * e0y) > Real(0.5)) {
            k_src = k;
            break;
        }
    }
    if (k_src >= 0) {
        const Real h_gw = Kokkos::min(h_eff, fr_c * s0 / n0);
        const Real tau0 = Real(0.5) * rho0 * k_eff * n0 * s0 * h_gw * h_gw;
        scr.tau(k_src) = tau0;
        for (int k = k_src; k < nz; ++k) {
            const Real u_par = scr.u_c(k) * e0x + scr.v_c(k) * e0y;
            if (u_par <= Real(0.5)) {
                // Critical level (k > k_src guaranteed): zero interface k-1/2 below k so layer k-1 absorbs tau[k-1]
                scr.tau(k) = Real(0.0);
                break;
            }
            const Real tau_sat = Real(0.5) * scr.rho_c(k) * k_eff * (u_par * u_par * u_par) * (fr_c * fr_c) /
                                 Kokkos::max(Real(1.0e-3), scr.n_c(k));
            scr.tau(k + 1) = Kokkos::min(scr.tau(k), tau_sat);
        }
        // Linearly taper any residual top-of-domain wave stress to 0 across top 5 levels (monotonic)
        if (scr.tau(nz) > Real(0.0)) {
            const int k_tap0 = Kokkos::max(k_src, nz - 5);
            const Real inv_n = Real(1.0) / static_cast<Real>(Kokkos::max(1, nz - k_tap0));
            for (int k = k_tap0; k < nz; ++k) {
                const Real frac = static_cast<Real>(nz - 1 - k) * inv_n;
                scr.tau(k + 1) = Kokkos::min(scr.tau(k), scr.tau(k + 1) * frac);
            }
        }
    }

    // Unconditionally stable Backward-Euler vector split (zero sign reversal, U_perp untouched by GWD)
    for (int k = 0; k < nz; ++k) {
        const Real uk = scr.u_c(k), vk = scr.v_c(k);
        const Real zk = Kokkos::max(Real(0.0), col.z_agl(k));
        const Real dzk = Kokkos::max(Real(1.0), col.dz_s(k));
        const Real u_par = uk * e0x + vk * e0y;
        const Real u_px  = uk - u_par * e0x;
        const Real u_py  = vk - u_par * e0y;
        Real lam_blk = Real(0.0);
        if (zk < z_blk) {
            const Real spd = Kokkos::sqrt(uk * uk + vk * vk);
            lam_blk = k_eff * spd * Kokkos::sqrt((z_blk - zk) / (zk + h_eff));
        }
        const Real dtau   = Kokkos::max(Real(0.0), scr.tau(k) - scr.tau(k + 1));
        const Real lam_gw = (dtau > Real(0.0) && u_par > Real(0.5))
                                ? (dtau / (scr.rho_c(k) * dzk * u_par))
                                : Real(0.0);
        const Real u_par_new = u_par / (Real(1.0) + dt_r * (lam_blk + lam_gw));
        const Real inv_blk   = Real(1.0) / (Real(1.0) + dt_r * lam_blk);
        const Real u_new     = u_par_new * e0x + u_px * inv_blk;
        const Real v_new     = u_par_new * e0y + u_py * inv_blk;
        col.write_face(k, is_u_face ? u_new : v_new);
    }
}

template <int MAX_K = PBL_MAX_NZ, typename OGWDColumnAccessor>
ECHO_INLINE void step_pbl_ogwd_column(const OGWDColumnAccessor& col, int nz, double dt,
                                      Real dx_eff, Real sig_h, bool is_u_face) {
    if (sig_h <= Real(10.0) || nz <= 1 || nz > MAX_K) return;
    LocalPBLOGWDScratch<MAX_K> scr;
    step_pbl_ogwd_column_impl(col, scr, nz, dt, dx_eff, sig_h, is_u_face);
}

template <typename OGWDColumnAccessor>
ECHO_INLINE void step_pbl_ogwd_column_smem(const OGWDColumnAccessor& col, Real* smem_base,
                                           int tid, int stride, int nz, double dt,
                                           Real dx_eff, Real sig_h, bool is_u_face) {
    if (sig_h <= Real(10.0) || nz <= 1 || nz > PBL_MAX_NZ) return;
    SmemPBLOGWDScratch scr{smem_base, tid, stride, nz};
    step_pbl_ogwd_column_impl(col, scr, nz, dt, dx_eff, sig_h, is_u_face);
}

}  // namespace echo::turbulence
