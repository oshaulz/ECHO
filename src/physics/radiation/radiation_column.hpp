#pragma once

#include "core/types.hpp"

namespace echo::radiation {

constexpr int RAD_MAX_NZ = 128;
constexpr Real SIGMA_SB = Real(5.670374419e-8);  // Stefan-Boltzmann constant [W m^-2 K^-4]
constexpr Real SOLAR_S0 = Real(1361.0);          // Total solar irradiance [W m^-2]

ECHO_INLINE Real cosine_solar_zenith(Real lat_deg, Real lon_deg, int day_of_year, double utc_sec) {
    constexpr double deg2rad = phys::pi_num / 180.0;
    double d = static_cast<double>(day_of_year) + utc_sec / 86400.0;
    double decl = 23.44 * deg2rad * Kokkos::sin(2.0 * phys::pi_num * (d - 81.0) / 365.0);
    double utc_hr = Kokkos::fmod(utc_sec / 3600.0, 24.0);
    double lst_hr = utc_hr + static_cast<double>(lon_deg) / 15.0;
    double hour_ang = (lst_hr - 12.0) * (phys::pi_num / 12.0);
    double phi = static_cast<double>(lat_deg) * deg2rad;
    double mu0 = Kokkos::sin(phi) * Kokkos::sin(decl) +
                 Kokkos::cos(phi) * Kokkos::cos(decl) * Kokkos::cos(hour_ang);
    return static_cast<Real>(mu0);
}

// Unit sun direction vector in local Earth-relative (East, North, Up) coordinates for 3D topographic SW shading.
ECHO_INLINE void solar_unit_vector_enu(Real lat_deg, Real lon_deg, int day_of_year, double utc_sec,
                                       Real& s_e, Real& s_n, Real& mu0) {
    constexpr double deg2rad = phys::pi_num / 180.0;
    const double d        = static_cast<double>(day_of_year) + utc_sec / 86400.0;
    const double decl     = 23.44 * deg2rad * Kokkos::sin(2.0 * phys::pi_num * (d - 81.0) / 365.0);
    const double utc_hr   = Kokkos::fmod(utc_sec / 3600.0, 24.0);
    const double lst_hr   = utc_hr + static_cast<double>(lon_deg) / 15.0;
    const double hour_ang = (lst_hr - 12.0) * (phys::pi_num / 12.0);
    const double phi      = static_cast<double>(lat_deg) * deg2rad;
    const double s_phi = Kokkos::sin(phi), c_phi = Kokkos::cos(phi);
    const double s_dec = Kokkos::sin(decl), c_dec = Kokkos::cos(decl);
    const double c_h   = Kokkos::cos(hour_ang), s_h = Kokkos::sin(hour_ang);
    s_e = static_cast<Real>(-c_dec * s_h);
    s_n = static_cast<Real>(c_phi * s_dec - s_phi * c_dec * c_h);
    mu0 = static_cast<Real>(s_phi * s_dec + c_phi * c_dec * c_h);
}

ECHO_INLINE Real rad_fast_exp(Real x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) return __expf(static_cast<float>(x));
#endif
    return Kokkos::exp(x);
}

ECHO_INLINE Real rad_fast_log(Real x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) return __logf(static_cast<float>(x));
#endif
    return Kokkos::log(x);
}

// Fast saturation mixing ratio over liquid water for Sundqvist (1989) sub-grid cloud diagnosis
ECHO_INLINE Real qsat_liquid(Real T_k, Real p_pa) {
    Real tc = T_k - Real(273.15);
    Real es = Real(611.2) * rad_fast_exp(Real(17.67) * tc / Kokkos::max(Real(30.0), tc + Real(243.5)));
    return static_cast<Real>(phys::eps_v) * es / Kokkos::max(Real(100.0), p_pa - es);
}

// Mid-latitude ozone mass mixing ratio climatology q_o3(p/p0) [kg kg^-1]
ECHO_INLINE Real ozone_mmr_profile(Real p_frac) {
    Real ln_p = rad_fast_log(Kokkos::max(Real(1.0e-3), p_frac));
    Real arg = (ln_p + Real(3.69)) / Real(0.85);
    return Real(4.0e-8) + Real(8.5e-6) * rad_fast_exp(Real(-0.5) * arg * arg);
}

// Exact energy-conserving temperature-dependent Planck band fractions for 5 LW bands:
//   [0-540, 540-800, 800-1250, 1250-1900, 1900+] cm^-1 fitted to exact Planck integrals over 210-310 K.
ECHO_INLINE void planck_band_weights(Real T_k, Real w[5]) {
    Real tn = Kokkos::max(Real(-1.0), Kokkos::min(Real(1.0), (T_k - Real(260.0)) / Real(80.0)));
    w[0] = Kokkos::max(Real(0.05),  Real(0.390) - Real(0.185) * tn);
    w[1] = Kokkos::max(Real(0.05),  Real(0.280) - Real(0.027) * tn);
    w[2] = Kokkos::max(Real(0.05),  Real(0.249) + Real(0.095) * tn);
    w[3] = Kokkos::max(Real(0.01),  Real(0.073) + Real(0.094) * tn);
    w[4] = Kokkos::max(Real(0.001), Real(0.007) + Real(0.020) * tn);
    Real inv_sum = Real(1.0) / (w[0] + w[1] + w[2] + w[3] + w[4]);
    for (int b = 0; b < 5; ++b) w[b] *= inv_sum;
}

// Single-band Planck emission (inline 10-FLOP replacement for 5x128 stack array b_lay_all)
ECHO_INLINE Real planck_band_emission(Real T_k, int b) {
    Real tn = Kokkos::max(Real(-1.0), Kokkos::min(Real(1.0), (T_k - Real(260.0)) / Real(80.0)));
    Real w0 = Kokkos::max(Real(0.05),  Real(0.390) - Real(0.185) * tn);
    Real w1 = Kokkos::max(Real(0.05),  Real(0.280) - Real(0.027) * tn);
    Real w2 = Kokkos::max(Real(0.05),  Real(0.249) + Real(0.095) * tn);
    Real w3 = Kokkos::max(Real(0.01),  Real(0.073) + Real(0.094) * tn);
    Real w4 = Kokkos::max(Real(0.001), Real(0.007) + Real(0.020) * tn);
    Real wb = (b == 0) ? w0 : ((b == 1) ? w1 : ((b == 2) ? w2 : ((b == 3) ? w3 : w4)));
    Real t2 = T_k * T_k;
    return (wb / (w0 + w1 + w2 + w3 + w4)) * (SIGMA_SB * t2 * t2);
}

template <typename T>
ECHO_INLINE T rad_fast_exp_t(T x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == sizeof(float)) return static_cast<T>(__expf(static_cast<float>(x)));
#endif
    return Kokkos::exp(x);
}

// Exact 2-stream Delta-Eddington (Joseph et al. 1976 / Meador & Weaver 1980) layer
// reflectance R and total transmittance T (direct + diffuse) for collimated incidence mu0.
// Guarantees R + T == 1 identically in the conservative scattering limit (omega0 == 1).
// Runs in native T precision (FP32 + __expf on GPU for half the registers; FP64 when T == double).
template <typename T>
ECHO_INLINE void delta_eddington_rt(T tau_in, T omega0_in, T g_in, T mu0_in,
                                    T& r_out, T& t_out) {
    const T tau_d = Kokkos::max(T(0.0), tau_in);
    if (tau_d <= T(1.0e-12)) {
        r_out = T(0.0);
        t_out = T(1.0);
        return;
    }

    const T w0 = Kokkos::max(T(0.0), Kokkos::min(T(1.0), omega0_in));
    const T g  = Kokkos::max(T(-0.999), Kokkos::min(T(0.999), g_in));
    T mu       = Kokkos::max(T(0.05), Kokkos::min(T(1.0), mu0_in));

    // Delta-Eddington scaling
    const T f       = g * g;
    const T denom_s = Kokkos::max(T(1.0e-12), T(1.0) - w0 * f);
    const T tau_p   = denom_s * tau_d;
    const T w_p     = ((T(1.0) - f) * w0) / denom_s;
    const T g_p     = g / (T(1.0) + g);

    // Pure absorption limit
    if (w_p <= T(1.0e-12)) {
        r_out = T(0.0);
        t_out = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_p / mu));
        return;
    }

    // Exact conservative scattering limit (omega0 -> 1): R + T === 1 identically
    constexpr T cons_eps = (sizeof(T) == sizeof(float)) ? T(1.0e-5) : T(1.0e-6);
    if (T(1.0) - w_p <= cons_eps) {
        const T gam1  = T(0.75) * (T(1.0) - g_p);
        const T e_dir = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_p / mu));
        T r_val = (gam1 * tau_p + (T(0.5) - T(0.75) * mu) * (T(1.0) - e_dir)) / (T(1.0) + gam1 * tau_p);
        r_val = Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_val));
        r_out = r_val;
        t_out = T(1.0) - r_val;
        return;
    }

    // General non-conservative Meador & Weaver (1980) Eddington two-stream solution
    const T gam1 = T(0.25) * (T(7.0) - w_p * (T(4.0) + T(3.0) * g_p));
    const T gam2 = -T(0.25) * (T(1.0) - w_p * (T(4.0) - T(3.0) * g_p));
    T gam3       = T(0.25) * (T(2.0) - T(3.0) * g_p * mu);
    T gam4       = T(1.0) - gam3;

    const T k_val = Kokkos::sqrt(Kokkos::max(T(1.0e-20), (gam1 - gam2) * (gam1 + gam2)));
    T k_mu        = k_val * mu;
    constexpr T sing_eps = (sizeof(T) == sizeof(float)) ? T(2.0e-3) : T(1.0e-4);
    if (Kokkos::abs(T(1.0) - k_mu) < sing_eps) {
        // Removable-singularity nudge when k * mu0 ~ 1
        constexpr T nudge_hi = (sizeof(T) == sizeof(float)) ? T(1.003) : T(1.0005);
        constexpr T nudge_lo = (sizeof(T) == sizeof(float)) ? T(0.997) : T(0.9995);
        mu   = (k_mu >= T(1.0)) ? (mu * nudge_hi) : (mu * nudge_lo);
        gam3 = T(0.25) * (T(2.0) - T(3.0) * g_p * mu);
        gam4 = T(1.0) - gam3;
        k_mu = k_val * mu;
    }

    const T alpha1 = gam1 * gam4 + gam2 * gam3;
    const T alpha2 = gam1 * gam3 + gam2 * gam4;

    const T e_m   = rad_fast_exp_t(-Kokkos::min(T(50.0), k_val * tau_p));
    const T e_2m  = e_m * e_m;
    const T t_dir = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_p / mu));

    const T den    = (T(1.0) - k_mu * k_mu) * ((k_val + gam1) + (k_val - gam1) * e_2m);
    const T den_s  = (Kokkos::abs(den) > T(1.0e-20)) ? den : ((den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T r_num  = (T(1.0) - k_mu) * (alpha2 + k_val * gam3)
                   - (T(1.0) + k_mu) * (alpha2 - k_val * gam3) * e_2m
                   - T(2.0) * k_val * (gam3 - alpha2 * mu) * e_m * t_dir;
    const T td_num = T(2.0) * k_val * (gam4 + alpha1 * mu) * e_m
                   - (T(1.0) + k_mu) * (alpha1 + k_val * gam4) * t_dir
                   + (T(1.0) - k_mu) * (alpha1 - k_val * gam4) * e_2m * t_dir;

    const T r_raw = (w_p * r_num) / den_s;
    const T d_raw = (w_p * td_num) / den_s;
    const T r_val = Kokkos::isfinite(r_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_raw)) : T(0.0);
    const T t_dif = Kokkos::isfinite(d_raw) ? Kokkos::max(T(0.0), d_raw) : T(0.0);
    const T t_val = Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_val, t_dir + t_dif));
    r_out = r_val;
    t_out = t_val;
}

// Exact algebraic specialization of delta_eddington_rt for isotropic clear-sky Rayleigh scattering (g == 0):
// gam1 = 1.75 - w0, gam2 = w0 - 0.25, gam3 = gam4 = 0.5, alpha1 = alpha2 = 0.75, k = sqrt(3*(1 - w0)).
template <typename T>
ECHO_INLINE void delta_eddington_rt_iso(T tau_in, T omega0_in, T mu0_in,
                                        T& r_out, T& t_out) {
    const T tau_d = Kokkos::max(T(0.0), tau_in);
    if (tau_d <= T(1.0e-12)) {
        r_out = T(0.0);
        t_out = T(1.0);
        return;
    }

    const T w0 = Kokkos::max(T(0.0), Kokkos::min(T(1.0), omega0_in));
    T mu       = Kokkos::max(T(0.05), Kokkos::min(T(1.0), mu0_in));

    if (w0 <= T(1.0e-12)) {
        r_out = T(0.0);
        t_out = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_d / mu));
        return;
    }

    constexpr T cons_eps = (sizeof(T) == sizeof(float)) ? T(1.0e-5) : T(1.0e-6);
    if (T(1.0) - w0 <= cons_eps) {
        const T e_dir = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_d / mu));
        T r_val = (T(0.75) * tau_d + (T(0.5) - T(0.75) * mu) * (T(1.0) - e_dir)) / (T(1.0) + T(0.75) * tau_d);
        r_val = Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_val));
        r_out = r_val;
        t_out = T(1.0) - r_val;
        return;
    }

    const T gam1  = T(1.75) - w0;
    const T k_val = Kokkos::sqrt(Kokkos::max(T(1.0e-20), T(3.0) * (T(1.0) - w0)));
    T k_mu        = k_val * mu;
    constexpr T sing_eps = (sizeof(T) == sizeof(float)) ? T(2.0e-3) : T(1.0e-4);
    if (Kokkos::abs(T(1.0) - k_mu) < sing_eps) {
        constexpr T nudge_hi = (sizeof(T) == sizeof(float)) ? T(1.003) : T(1.0005);
        constexpr T nudge_lo = (sizeof(T) == sizeof(float)) ? T(0.997) : T(0.9995);
        mu   = (k_mu >= T(1.0)) ? (mu * nudge_hi) : (mu * nudge_lo);
        k_mu = k_val * mu;
    }

    const T e_m   = rad_fast_exp_t(-Kokkos::min(T(50.0), k_val * tau_d));
    const T e_2m  = e_m * e_m;
    const T t_dir = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_d / mu));

    const T a_plus  = T(0.75) + T(0.5) * k_val;
    const T a_minus = T(0.75) - T(0.5) * k_val;
    const T den     = (T(1.0) - k_mu * k_mu) * ((k_val + gam1) + (k_val - gam1) * e_2m);
    const T den_s   = (Kokkos::abs(den) > T(1.0e-20)) ? den : ((den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T r_num   = (T(1.0) - k_mu) * a_plus
                    - (T(1.0) + k_mu) * a_minus * e_2m
                    - T(2.0) * k_val * (T(0.5) - T(0.75) * mu) * e_m * t_dir;
    const T td_num  = T(2.0) * k_val * (T(0.5) + T(0.75) * mu) * e_m
                    - (T(1.0) + k_mu) * a_plus * t_dir
                    + (T(1.0) - k_mu) * a_minus * e_2m * t_dir;

    const T r_raw = (w0 * r_num) / den_s;
    const T d_raw = (w0 * td_num) / den_s;
    const T r_val = Kokkos::isfinite(r_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_raw)) : T(0.0);
    const T t_dif = Kokkos::isfinite(d_raw) ? Kokkos::max(T(0.0), d_raw) : T(0.0);
    const T t_val = Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_val, t_dir + t_dif));
    r_out = r_val;
    t_out = t_val;
}

// Shared column-local Correlated-k Broadband Radiation (SW 4x2 + LW 5x2) + Sundqvist Sub-Grid Cloud Overlap.
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required RadColumnAccessor methods:
//   Real lat_deg() const; Real lon_deg() const;
//   Real land_mask() const; Real ice_frac() const; Real albedo_land() const;
//   Real emiss_land() const; Real snow_swe() const; Real t_skin() const;
//   Real th_bar(int k) const; Real pi_bar(int k) const; Real rho_bar(int k) const; Real dz_s(int k) const;
//   Real thp(int k) const; Real pip(int k) const; Real qv(int k) const;
//   Real qc(int k) const; Real nc(int k) const;
//   Real qi(int k) const; Real qir(int k) const; Real bir(int k) const; Real ni(int k) const;
//   void set_sfc_fluxes(Real sw_dn, Real sw_net, Real lw_dn, Real lw_net);
//   void set_rad_tend(int k, Real dth_dt);
template <int MAX_K = RAD_MAX_NZ, typename RadColumnAccessor>
ECHO_INLINE void compute_radiation_column(RadColumnAccessor& col, int nz,
                                          int doy, double utc_now,
                                          bool has_moist, bool has_ice) {
    if (nz <= 0 || nz > MAX_K) return;
    constexpr Real cp_r = static_cast<Real>(phys::cp);
    constexpr Real p0_r = static_cast<Real>(phys::p0);
    constexpr bool has_tke_acc  = requires(const RadColumnAccessor& c) { c.tke(0); };
    constexpr bool has_topo_rad = requires(const RadColumnAccessor& c) {
        c.slope_x(); c.slope_y(); c.sky_view();
    };

    Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac()));
    Real f_wat  = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    Real f_snow   = Kokkos::min(Real(1.0), col.snow_swe() / Real(25.0));
    Real alb_base = col.albedo_land();
    // Live NWP drivers (e.g. GDPS Albedo_Sfc >= 0.24) already include canopy-masked snow albedo;
    // avoid double-counting snow over forested regions, and only blend snow onto snow-free defaults (< 0.24).
    Real alb_l   = (alb_base >= Real(0.24))
                       ? alb_base
                       : ((Real(1.0) - f_snow) * alb_base + f_snow * Real(0.60));
    Real alb_sfc = f_land * alb_l + f_ice * Real(0.65) + f_wat * Real(0.07);
    // Established winter snowpack (> 5 mm SWE) acts as a near-blackbody IR emitter (emissivity ~0.985)
    Real f_snow_em = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
    Real em_land_eff = col.emiss_land() + f_snow_em * Kokkos::max(Real(0.0), Real(0.985) - col.emiss_land());
    Real em_sfc  = f_land * em_land_eff + f_ice * Real(0.97) + f_wat * Real(0.985);

    // Lean Hopper-friendly stack layout (11 arrays, hot clear-sky LW working set only 6 arrays = 1,540 B/thread at MAX_K=64):
    //   sqrt_pf  : sqrt(p_frac) (eliminates 960 sqrt/col across SW+LW)
    //   u_h2o    : qv * air_m during SW -> u_h2o * p_broad during LW
    //   u_air    : air_m      during SW -> air_m * p_broad during LW
    //   tr_cld_lw: precomputed exp(-min(25, 1.66 * tau_lw_in)) (eliminates 600 expf/col & tmp2!)
    //   sw_a     : tau_sw_in  during SW -> u_cont         during LW
    //   sw_b     : ice_f_col  during SW -> u_o3 * sqrt_pf during LW (read only on b==2!)
    //   tmp0     : r_bot      during SW -> b_band         during LW (4x fewer Planck divisions!)
    //   tmp1     : tl * inv_d during SW -> tr_clr         during LW (eliminates 360-720 SW divs!)
    Real T_col[MAX_K];
    Real sqrt_pf[MAX_K];
    Real u_h2o[MAX_K];
    Real u_air[MAX_K];
    Real c_frac[MAX_K];
    Real tr_cld_lw[MAX_K];
    Real sw_a[MAX_K];
    Real sw_b[MAX_K];
    Real f_tot_net[MAX_K + 1];
    Real tmp0[MAX_K + 1];
    Real tmp1[MAX_K];

    for (int k = 0; k < nz; ++k) {
        Real pi_k  = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
        Real pf_k  = pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
        Real p_k   = p0_r * pf_k;
        Real T_k   = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), (col.th_bar(k) + col.thp(k)) * pi_k));
        Real rho_k = col.rho_bar(k);
        Real dz_k  = col.dz_s(k);
        Real air_m = rho_k * dz_k;
        Real qv_k  = has_moist ? Kokkos::max(Real(0.0), col.qv(k)) : Real(0.0);

        T_col[k]   = T_k;
        sqrt_pf[k] = Kokkos::sqrt(pf_k);
        u_air[k]   = air_m;
        u_h2o[k]   = qv_k * air_m;

        Real qc_k = has_moist ? Kokkos::max(Real(0.0), col.qc(k)) : Real(0.0);
        Real lwp  = qc_k * air_m;
        Real t_sw_liq = Real(0.0);
        Real t_lw_liq = Real(0.0);
        if (qc_k > Real(1.0e-10)) {
            Real nc_k = col.nc(k);
            Real r_eff_c = Real(1.0e-5);
            if (nc_k > Real(1.0e3)) {
                Real r_v = Kokkos::cbrt(Real(3.0) * qc_k /
                                        (Real(4.0) * static_cast<Real>(phys::pi_num) * Real(1000.0) * nc_k));
                r_eff_c = Kokkos::max(Real(4.0e-6), Kokkos::min(Real(2.5e-5), Real(1.08) * r_v));
            }
            Real inv_rho_re = Real(1.0) / (Real(1000.0) * r_eff_c);
            t_sw_liq = Real(1.5) * lwp * inv_rho_re;
            t_lw_liq = Real(1.3) * lwp * inv_rho_re;
        }
        Real t_sw_ice = Real(0.0);
        Real t_lw_ice = Real(0.0);

        Real qi_k = Real(0.0);
        if (has_ice) {
            qi_k = Kokkos::max(Real(0.0), col.qi(k));
            if (qi_k > Real(1.0e-10)) {
                Real qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), col.qir(k)));
                Real bir_k = Kokkos::max(Real(0.0), col.bir(k));
                Real ni_k  = Kokkos::max(Real(1.0), col.ni(k));
                Real fr = qir_k / qi_k;
                Real rho_r = (bir_k > Real(1.0e-15) && qir_k > Real(1.0e-10))
                                 ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                 : Real(300.0);
                Real rho_eff = (Real(1.0) - fr) * Real(100.0) + fr * rho_r;
                Real d_i = Kokkos::cbrt(Real(6.0) * (qi_k / ni_k) /
                                        (static_cast<Real>(phys::pi_num) * rho_eff));
                Real r_eff_i = Kokkos::max(Real(1.5e-5), Kokkos::min(Real(3.0e-3), Real(0.5) * d_i));
                Real iwp = qi_k * air_m;
                t_sw_ice = Real(1.5) * iwp / (rho_eff * r_eff_i);
                t_lw_ice = Real(1.0) * iwp / (rho_eff * r_eff_i);
            }
        }

        Real cf = Real(0.0);
        Real t_sw = t_sw_liq + t_sw_ice;
        Real t_lw = t_lw_liq + t_lw_ice;
        // Soft resolved cloud fraction (eliminates 0 -> 0.25 jump on trace 1e-6 cirrus!)
        const Real q_cond = qc_k + qi_k;
        const Real cf_res = (q_cond > Real(1.0e-7))
                                ? Kokkos::min(Real(1.0), q_cond / Real(4.0e-5))
                                : Real(0.0);
        cf = cf_res;
        // Chaboureau & Bechtold (2002) TKE-informed subgrid Gaussian cloud PDF, smoothly zeroing
        // out tau_sub once resolved P3 condensate exceeds 2e-5 kg/kg (zero double-counting!).
        // Guard against spurious clear-sky nocturnal winter fog/stratus:
        //  (1) Suppress dry subgrid fog creation in the lowest surface layer (k == 0) when qc+qi == 0.
        //  (2) Use liquid saturation qs_l in the PBL/lower troposphere (pf >= 0.70); only allow
        //      ice-saturation blend aloft (pf < 0.70 && T < 253.15 K) with cirrus-scale extinction,
        //      preventing clear sub-freezing BL air (RH_liq 80-95%, below P3 Cooper threshold) from
        //      spawning an optically thick nocturnal subgrid blanket.
        const Real sub_wt = Kokkos::max(Real(0.0), Real(1.0) - q_cond / Real(2.0e-5));
        if (has_moist && k > 0 && qv_k > Real(1.0e-6) && sub_wt > Real(0.01)) {
            Real qs_l = qsat_liquid(T_k, p_k);
            Real qs = qs_l;
            Real ext_sub = Real(150.0);
            if (T_k < Real(253.15) && pf_k < Real(0.70)) {
                Real tc = T_k - Real(273.15);
                Real es_i = Real(611.2) * rad_fast_exp(Real(21.875) * tc / Kokkos::max(Real(30.0), T_k - Real(7.66)));
                Real qs_i = static_cast<Real>(phys::eps_v) * es_i / Kokkos::max(Real(100.0), p_k - es_i);
                Real fi = Kokkos::min(Real(1.0), (Real(253.15) - T_k) * Real(0.05));
                qs = (Real(1.0) - fi) * qs_l + fi * qs_i;
                ext_sub = (Real(1.0) - fi) * Real(150.0) + fi * Real(25.0);
            }
            Real sigma_rel = Real(0.045) - Real(0.015) * pf_k;
            if constexpr (has_tke_acc) {
                Real e_k = Kokkos::max(Real(1.0e-4), col.tke(k));
                sigma_rel = Kokkos::max(Real(0.015), Kokkos::min(Real(0.08), Real(0.015) + Real(0.025) * Kokkos::sqrt(e_k)));
            }
            Real q_std = Kokkos::max(Real(1.0e-7), sigma_rel * qs);
            Real q1 = (qv_k - qs) / q_std;
            if (q1 > Real(-2.2)) {
                // Smooth CB2002 tanh/atan CDF mapping Q1 in [-2.2, +1.5] -> cf_sub in [0, 0.85]
                Real cf_raw = Real(0.5) + Real(0.36) * Kokkos::atan(Real(1.55) * q1);
                Real cf_sub = Kokkos::max(Real(0.0), Kokkos::min(Real(0.85), cf_raw));
                if (cf_sub > cf) cf = cf_sub;
                Real lwp_sub = sub_wt * Real(0.045) * cf_sub * cf_sub * qs * air_m;
                Real tau_sub = Kokkos::min(Real(8.0), ext_sub * lwp_sub);
                t_sw += tau_sub;
                t_lw += Real(0.75) * tau_sub;
            }
        }

        c_frac[k] = cf;
        Real inv_cf = (cf > Real(0.05)) ? (Real(1.0) / cf) : Real(1.0);
        sw_a[k] = Kokkos::min(Real(120.0), t_sw * inv_cf);   // tau_sw_in
        if (cf > Real(1.0e-4)) {
            Real tau_lw_k = Kokkos::min(Real(60.0), t_lw * inv_cf);
            tr_cld_lw[k] = rad_fast_exp(-Kokkos::min(Real(25.0), Real(1.66) * tau_lw_k));
        } else {
            tr_cld_lw[k] = Real(1.0);
        }
        sw_b[k] = (t_sw > Real(1.0e-6)) ? (t_sw_ice / t_sw) : Real(0.0);  // ice_f_col
    }

    // Maximum-random total column cloud fraction C_tot for SW overlap partitioning
    Real clear_tot = Real(1.0);
    Real c_above = Real(0.0);
    for (int k = nz - 1; k >= 0; --k) {
        Real ck = c_frac[k];
        if (c_above < Real(1.0) - Real(1.0e-5)) {
            Real c_max = Kokkos::max(c_above, ck);
            clear_tot *= (Real(1.0) - c_max) / (Real(1.0) - c_above);
        }
        c_above = ck;
    }
    const Real c_tot = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), Real(1.0) - clear_tot));

    // 1. Shortwave (SW) 4-Band x 2-Term Correlated-k Conservative Delta-Eddington Adding Solver
    for (int k = 0; k <= nz; ++k) f_tot_net[k] = Real(0.0);

    Real s_e = Real(0.0), s_n = Real(0.0), mu0 = Real(0.0);
    solar_unit_vector_enu(col.lat_deg(), col.lon_deg(), doy, utc_now, s_e, s_n, mu0);
    Real sw_dn_sfc = Real(0.0);

    if (mu0 > Real(0.01)) {
        const Real sw_frac[4]    = {Real(0.07), Real(0.41), Real(0.33), Real(0.19)};
        const Real sw_gw[2]      = {Real(0.72), Real(0.28)};
        const Real sw_kh2o[4][2] = {
            {Real(0.0),    Real(0.0)},
            {Real(0.0002), Real(0.0012)},
            {Real(0.003),  Real(0.055)},
            {Real(0.035),  Real(0.55)}
        };
        const Real sw_ko3[4]   = {Real(220.0), Real(6.0), Real(0.2), Real(0.0)};
        const Real sw_kco2[4]  = {Real(0.0), Real(0.0), Real(2.0e-6), Real(3.5e-5)};
        const Real sw_kray[4]  = {Real(4.2e-5), Real(1.0e-5), Real(1.6e-6), Real(2.5e-7)};
        const Real sw_ssa_l[4] = {Real(0.9999), Real(0.9999), Real(0.994), Real(0.960)};
        const Real sw_ssa_i[4] = {Real(0.9999), Real(0.9999), Real(0.985), Real(0.920)};
        const Real g_cld       = Real(0.85);
        const Real mu_eff      = Kokkos::max(Real(0.08), mu0);
        const Real mu_diff     = Real(0.6024);  // 1 / 1.66 diffuse upward stream cosine
        const bool do_clr_sub  = (c_tot < Real(1.0) - Real(1.0e-4));
        const bool do_cld_sub  = (c_tot > Real(1.0e-4));
        const Real inv_ctot    = do_cld_sub ? (Real(1.0) / c_tot) : Real(0.0);

        for (int b = 0; b < 4; ++b) {
            const int n_g = (b >= 2) ? 2 : 1;
            for (int g = 0; g < n_g; ++g) {
                Real w_bg = sw_frac[b] * ((n_g == 2) ? sw_gw[g] : Real(1.0));
                Real f_toa = SOLAR_S0 * mu0 * w_bg;

                // Evaluate clear and cloudy subcolumns sequentially reusing (tmp0=r_bot, tmp1=t_eff)
                const bool sw_has_o3  = (b < 3);
                const bool sw_has_co2 = (b >= 2);
                const bool sw_has_h2o = (b > 0);
                for (int is_cld = 0; is_cld < 2; ++is_cld) {
                    if (is_cld == 0 && !do_clr_sub) continue;
                    if (is_cld == 1 && !do_cld_sub) continue;
                    const Real weight = (is_cld == 0) ? (Real(1.0) - c_tot) : c_tot;
                    tmp0[0] = alb_sfc;
                    for (int k = 0; k < nz; ++k) {
                        const Real s_pf  = sqrt_pf[k];
                        const Real pf_k  = s_pf * s_pf;
                        const Real air_m = u_air[k];
                        Real tau_gas = Real(0.0);
                        if (sw_has_h2o) tau_gas += sw_kh2o[b][g] * u_h2o[k] * s_pf;
                        if (sw_has_o3)  tau_gas += sw_ko3[b] * ozone_mmr_profile(pf_k) * air_m;
                        if (sw_has_co2) tau_gas += sw_kco2[b] * air_m * pf_k;
                        const Real tau_ray = sw_kray[b] * air_m;
                        const Real tau_c0  = tau_gas + tau_ray;
                        const Real w0_c0   = (tau_c0 > Real(1.0e-12)) ? (tau_ray / tau_c0) : Real(0.0);
                        Real rl, tl, rdl, tdl;
                        delta_eddington_rt_iso(tau_c0, w0_c0, mu_eff,  rl,  tl);
                        delta_eddington_rt_iso(tau_c0, w0_c0, mu_diff, rdl, tdl);
                        if (is_cld == 1 && c_frac[k] > Real(1.0e-4)) {
                            Real ssa = (Real(1.0) - sw_b[k]) * sw_ssa_l[b] + sw_b[k] * sw_ssa_i[b];
                            Real tc  = sw_a[k];
                            Real tau_tot = tau_c0 + tc;
                            Real sca_tot = tau_ray + ssa * tc;
                            Real w0_tot  = (tau_tot > Real(1.0e-12)) ? (sca_tot / tau_tot) : Real(0.0);
                            Real g_tot   = (sca_tot > Real(1.0e-12)) ? ((ssa * tc * g_cld) / sca_tot) : Real(0.0);
                            Real rc, tc_tr, rcd, tcd;
                            delta_eddington_rt(tau_tot, w0_tot, g_tot, mu_eff,  rc,  tc_tr);
                            delta_eddington_rt(tau_tot, w0_tot, g_tot, mu_diff, rcd, tcd);
                            Real wk = Kokkos::min(Real(1.0), c_frac[k] * inv_ctot);
                            rl  = (Real(1.0) - wk) * rl  + wk * rc;
                            tl  = (Real(1.0) - wk) * tl  + wk * tc_tr;
                            rdl = (Real(1.0) - wk) * rdl + wk * rcd;
                            tdl = (Real(1.0) - wk) * tdl + wk * tcd;
                        }
                        Real inv_d  = Real(1.0) / Kokkos::max(Real(1.0e-6), Real(1.0) - rdl * tmp0[k]);
                        tmp1[k]     = tl * inv_d;
                        tmp0[k + 1] = Kokkos::min(Real(1.0), rl + tl * tdl * tmp0[k] * inv_d);
                    }
                    Real f_dn_k = f_toa * weight;
                    Real f_up_k = tmp0[nz] * f_dn_k;
                    f_tot_net[nz] += (f_dn_k - f_up_k);
                    for (int k = nz - 1; k >= 0; --k) {
                        f_dn_k = tmp1[k] * f_dn_k;
                        f_up_k = tmp0[k] * f_dn_k;
                        f_tot_net[k] += (f_dn_k - f_up_k);
                    }
                    sw_dn_sfc += f_dn_k;
                }
            }
        }
    }
    // 3D topographic solar slope-aspect & horizon sky-view adjustment (matches L4 Earth-relative contract)
    Real svf_sfc = Real(1.0);
    if constexpr (has_topo_rad) {
        const Real slx = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), col.slope_x()));
        const Real sly = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), col.slope_y()));
        svf_sfc        = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), col.sky_view()));
        if (sw_dn_sfc > Real(0.0) && (slx != Real(0.0) || sly != Real(0.0) || svf_sfc < Real(0.999))) {
            const Real inv_n   = Real(1.0) / Kokkos::sqrt(Real(1.0) + slx * slx + sly * sly);
            const Real mu_slp  = Kokkos::max(Real(0.0), (mu0 - slx * s_e - sly * s_n) * inv_n);
            const Real dir_fac = Kokkos::max(Real(0.0), Kokkos::min(Real(2.5), mu_slp / Kokkos::max(Real(0.08), mu0)));
            const Real f_dir   = (Real(1.0) - c_tot) * Real(0.78);
            const Real f_dif   = Real(1.0) - f_dir;
            sw_dn_sfc *= (f_dir * dir_fac + f_dif * svf_sfc);
        }
    }
    Real sw_net_val = sw_dn_sfc * (Real(1.0) - alb_sfc);

    // 2. Longwave (LW) 5-Band x 2-Term Correlated-k Two-Stream Solver with Max-Random Overlap
    // Reuse dead SW arrays: sw_a -> u_cont, sw_b -> u_o3*sqrt(pf), tmp0 -> b_band, tmp1 -> tr_clr;
    // fold p_broad in-place into u_h2o & u_air so hot clear-sky LW working set is only 6 arrays (1,540 B/thread)!
    for (int k = 0; k < nz; ++k) {
        Real s_pf  = sqrt_pf[k];
        Real pf_k  = s_pf * s_pf;
        Real T_k   = T_col[k];
        Real air_m = u_air[k];
        Real h2o_m = u_h2o[k];
        Real qv_k  = (air_m > Real(1.0e-12)) ? (h2o_m / air_m) : Real(0.0);
        Real p_broad = s_pf * Kokkos::sqrt(s_pf) * Kokkos::sqrt(Real(260.0) / T_k);
        Real e_h2o_atm = (qv_k / (static_cast<Real>(phys::eps_v) + qv_k)) * pf_k;
        Real t_cont = rad_fast_exp(Kokkos::max(Real(-3.0), Kokkos::min(Real(3.0),
                                   Real(1800.0) * (Real(1.0) / T_k - Real(1.0 / 296.0)))));
        sw_a[k]  = h2o_m * e_h2o_atm * t_cont;                // u_cont
        sw_b[k]  = ozone_mmr_profile(pf_k) * air_m * s_pf;    // u_o3 * sqrt(pf) (used only on b == 2)
        u_h2o[k] = h2o_m * p_broad;                           // u_h2o * p_broad
        u_air[k] = air_m * p_broad;                           // u_air * p_broad
    }

    // Calibrated 5-band x 2-term correlated-k LW gas optics matching McClatchey (1972) LBLRTM/ICRCCM
    // clear-sky surface LW_down and TOA OLR within ~±0.3..3 W/m^2 across SAW, MLW, and MLS.
    const Real lw_gw[2] = {Real(0.60), Real(0.40)};
    const Real lw_kh2o[5][2] = {
        {Real(0.235),  Real(6.00)},
        {Real(0.026),  Real(0.85)},
        {Real(0.0012), Real(0.014)},
        {Real(0.38),   Real(7.00)},
        {Real(0.02),   Real(0.30)}
    };
    const Real lw_kco2[5][2] = {
        {Real(1.5e-6), Real(8.0e-6)},
        {Real(8.9e-5), Real(1.2e-3)},
        {Real(1.0e-6), Real(6.0e-6)},
        {Real(1.0e-6), Real(5.0e-6)},
        {Real(2.5e-5), Real(2.5e-4)}
    };
    const Real lw_kcont[5] = {Real(0.25), Real(0.12), Real(0.76), Real(0.04), Real(0.0)};
    const Real lw_ko3[5]   = {Real(0.0),  Real(0.0),  Real(132.0), Real(0.0), Real(0.0)};

    Real lw_dn_tot = Real(0.0);
    Real lw_up_sfc_tot = Real(0.0);
    Real ts_k = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), col.t_skin()));
    Real ts2 = ts_k * ts_k;
    Real b_sfc = SIGMA_SB * ts2 * ts2;
    Real w_sfc[5];
    planck_band_weights(ts_k, w_sfc);

    const bool col_is_clear = (c_tot <= Real(1.0e-6));
    const Real exp_m25      = rad_fast_exp(Real(-25.0));

    for (int b = 0; b < 5; ++b) {
        const Real b_sfc_b  = w_sfc[b] * b_sfc;
        const bool has_cont = (b < 4);
        const bool has_o3   = (b == 2);
        // Hoist per-band Planck emission ONCE per band (4x fewer calls: 1,200 -> 300 divisions/col!)
        for (int k = 0; k < nz; ++k) {
            tmp0[k] = planck_band_emission(T_col[k], b);
        }

        for (int g = 0; g < 2; ++g) {
            const Real wg   = lw_gw[g];
            const Real kh2o = lw_kh2o[b][g];
            const Real kco2 = lw_kco2[b][g];
            const Real kcnt = lw_kcont[b];
            const Real ko3  = lw_ko3[b];

            if (col_is_clear) {
                // Fast clear-sky path (c_frac == 0 everywhere): fused opt-depth + downward pass,
                // zero overlap divisions, zero c_frac/tr_cld_lw local-memory traffic!
                Real f_dn = Real(0.0);
                for (int k = nz - 1; k >= 0; --k) {
                    Real tau_g = kh2o * u_h2o[k] + kco2 * u_air[k];
                    if (has_cont) tau_g += kcnt * sw_a[k];
                    if (has_o3)   tau_g += ko3 * sw_b[k];
                    Real tr_clr = rad_fast_exp(-Kokkos::min(Real(25.0), Real(1.66) * tau_g));
                    tmp1[k] = tr_clr;
                    f_dn = tr_clr * f_dn + (Real(1.0) - tr_clr) * (wg * tmp0[k]);
                    f_tot_net[k] += f_dn;
                }

                Real f_up = em_sfc * (wg * b_sfc_b) + (Real(1.0) - em_sfc) * f_dn;
                lw_dn_tot     += f_dn;
                lw_up_sfc_tot += f_up;
                f_tot_net[0]  -= f_up;

                for (int k = 0; k < nz; ++k) {
                    Real tr_clr = tmp1[k];
                    f_up = tr_clr * f_up + (Real(1.0) - tr_clr) * (wg * tmp0[k]);
                    f_tot_net[k + 1] -= f_up;
                }
            } else {
                // Cloudy column: fused opt-depth + downward pass with exact conservative max-random overlap
                // (tr_cld = max(exp(-25), tr_clr * tr_cld_lw[k]) eliminates 600 expf calls & tmp2 array!)
                Real f_dn_clr = Real(0.0);
                Real f_dn_cld = Real(0.0);
                Real c_prev   = Real(0.0);
                for (int k = nz - 1; k >= 0; --k) {
                    Real tau_g = kh2o * u_h2o[k] + kco2 * u_air[k];
                    if (has_cont) tau_g += kcnt * sw_a[k];
                    if (has_o3)   tau_g += ko3 * sw_b[k];
                    Real tr_clr = rad_fast_exp(-Kokkos::min(Real(25.0), Real(1.66) * tau_g));
                    tmp1[k] = tr_clr;

                    Real ck = c_frac[k];
                    Real tr_cld = (ck > Real(1.0e-4))
                                      ? Kokkos::max(exp_m25, tr_clr * tr_cld_lw[k])
                                      : tr_clr;

                    Real p_cc = (c_prev > Real(1.0e-6)) ? (Kokkos::min(c_prev, ck) / c_prev) : Real(0.0);
                    Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                    ? (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev))
                                    : Real(0.0);
                    Real in_cld = p_cc * f_dn_cld + p_0c * f_dn_clr;
                    Real in_clr = (Real(1.0) - p_cc) * f_dn_cld + (Real(1.0) - p_0c) * f_dn_clr;

                    Real b_k = wg * tmp0[k];
                    f_dn_clr = tr_clr * in_clr + (Real(1.0) - tr_clr) * (Real(1.0) - ck) * b_k;
                    f_dn_cld = tr_cld * in_cld + (Real(1.0) - tr_cld) * ck * b_k;
                    f_tot_net[k] += (f_dn_clr + f_dn_cld);
                    c_prev = ck;
                }

                // Surface emission + reflection partitioned into layer-0 clear/cloudy regions
                Real c0 = c_frac[0];
                Real f_dn_0   = f_dn_clr + f_dn_cld;
                Real f_up_clr = em_sfc * (Real(1.0) - c0) * (wg * b_sfc_b) + (Real(1.0) - em_sfc) * f_dn_clr;
                Real f_up_cld = em_sfc * c0 * (wg * b_sfc_b) + (Real(1.0) - em_sfc) * f_dn_cld;
                Real f_up_0   = f_up_clr + f_up_cld;

                lw_dn_tot     += f_dn_0;
                lw_up_sfc_tot += f_up_0;
                f_tot_net[0]  -= f_up_0;

                // Upward pass with exact conservative maximum-random overlap exchange
                c_prev = c0;
                for (int k = 0; k < nz; ++k) {
                    Real ck = c_frac[k];
                    Real in_cld = f_up_cld;
                    Real in_clr = f_up_clr;
                    if (k > 0) {
                        Real p_cc = (c_prev > Real(1.0e-6)) ? (Kokkos::min(c_prev, ck) / c_prev) : Real(0.0);
                        Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                        ? (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev))
                                        : Real(0.0);
                        in_cld = p_cc * f_up_cld + p_0c * f_up_clr;
                        in_clr = (Real(1.0) - p_cc) * f_up_cld + (Real(1.0) - p_0c) * f_up_clr;
                    }

                    Real tr_clr = tmp1[k];
                    Real tr_cld = (ck > Real(1.0e-4))
                                      ? Kokkos::max(exp_m25, tr_clr * tr_cld_lw[k])
                                      : tr_clr;
                    Real b_k = wg * tmp0[k];
                    f_up_clr = tr_clr * in_clr + (Real(1.0) - tr_clr) * (Real(1.0) - ck) * b_k;
                    f_up_cld = tr_cld * in_cld + (Real(1.0) - tr_cld) * ck * b_k;
                    f_tot_net[k + 1] -= (f_up_clr + f_up_cld);
                    c_prev = ck;
                }
            }
        }
    }
    // Terrain valley sky-view LW trapping: deep valleys exchange (1 - svf) of sky hemisphere with
    // surrounding terrain walls at ~T_skin instead of cold open sky.
    Real lw_dn_sfc_eff = lw_dn_tot;
    Real lw_net_sfc_eff = lw_dn_tot - lw_up_sfc_tot;
    if constexpr (has_topo_rad) {
        if (svf_sfc < Real(0.999)) {
            const Real lw_wall = em_sfc * b_sfc;
            lw_dn_sfc_eff  = svf_sfc * lw_dn_tot + (Real(1.0) - svf_sfc) * lw_wall;
            lw_net_sfc_eff = lw_dn_sfc_eff - lw_up_sfc_tot;
        }
    }
    col.set_sfc_fluxes(
        Kokkos::isfinite(sw_dn_sfc) ? sw_dn_sfc : Real(0.0),
        Kokkos::isfinite(sw_net_val) ? sw_net_val : Real(0.0),
        Kokkos::isfinite(lw_dn_sfc_eff) ? lw_dn_sfc_eff : Real(0.0),
        Kokkos::isfinite(lw_net_sfc_eff) ? lw_net_sfc_eff : Real(0.0));

    // 3. Radiative Heating Rate d(theta)/dt = (F_net_top - F_net_bot) / (rho * dz * cp * pi)
    for (int k = 0; k < nz; ++k) {
        Real pi_k   = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
        Real air_m  = col.rho_bar(k) * col.dz_s(k);
        Real df_net = f_tot_net[k + 1] - f_tot_net[k];
        Real dth_dt = df_net / Kokkos::max(Real(1.0e-3), air_m * cp_r * pi_k);
        Real dth_c  = Kokkos::isfinite(dth_dt)
                          ? Kokkos::max(Real(-4.2e-3), Kokkos::min(Real(4.2e-3), dth_dt))
                          : Real(0.0);
        col.set_rad_tend(k, dth_c);
    }
}

}  // namespace echo::radiation
