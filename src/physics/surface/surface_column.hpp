#pragma once

#include "core/types.hpp"
#include "physics/microphysics/p3.hpp"

namespace echo::surface {

// Integrated Monin-Obukhov stability functions psi_m(zeta) and psi_h(zeta):
// - Unstable (zeta < 0): Businger-Dyer / Paulson blended to free-convection limit
// - Stable   (zeta >= 0): Beljaars & Holtslag (1991, JAM 30, 327-336; ECMWF IFS / WRF MYNN),
//   preserving monotonic nocturnal decoupling in strong inversions (unlike log-asymptotic functions)
ECHO_INLINE Real psi_m(Real zeta) {
    if (zeta < Real(0.0)) {
        // Unstable (Businger-Dyer / Paulson blended to free-convection limit)
        Real z = Kokkos::max(Real(-10.0), zeta);
        Real x = Kokkos::sqrt(Kokkos::sqrt(Real(1.0) - Real(16.0) * z));
        Real psi_k = Real(2.0) * Kokkos::log(Real(0.5) * (Real(1.0) + x)) +
                     Kokkos::log(Real(0.5) * (Real(1.0) + x * x)) -
                     Real(2.0) * Kokkos::atan(x) + static_cast<Real>(0.5 * phys::pi_num);
        return Kokkos::min(Real(4.0), psi_k);
    } else {
        // Stable (Beljaars & Holtslag 1991: a=1, b=2/3, c=5, d=0.35; c/d = 100/7, bc/d = 200/21)
        // Operational long-tail cap z <= 1.3 (ECMWF IFS / Sandu et al. 2013) prevents calm-wind turbulent collapse & cold runaway
        constexpr Real b_bh      = Real(2.0 / 3.0);
        constexpr Real c_over_d  = Real(5.0 / 0.35);
        constexpr Real bc_over_d = b_bh * c_over_d;
        Real z  = Kokkos::min(Real(1.3), zeta);
        Real ez = Kokkos::exp(Real(-0.35) * z);
        return -(z + b_bh * (z - c_over_d) * ez + bc_over_d);
    }
}

ECHO_INLINE Real psi_h(Real zeta) {
    if (zeta < Real(0.0)) {
        Real z = Kokkos::max(Real(-10.0), zeta);
        Real y = Kokkos::sqrt(Real(1.0) - Real(16.0) * z);
        return Kokkos::min(Real(4.5), Real(2.0) * Kokkos::log(Real(0.5) * (Real(1.0) + y)));
    } else {
        // Stable (Beljaars & Holtslag 1991: -(1 + 2/3*z)^1.5 - b*(z - c/d)*exp(-d*z) - bc/d + 1)
        constexpr Real b_bh      = Real(2.0 / 3.0);
        constexpr Real c_over_d  = Real(5.0 / 0.35);
        constexpr Real bc_over_d = b_bh * c_over_d;
        Real z  = Kokkos::min(Real(1.3), zeta);
        Real u  = Real(1.0) + b_bh * z;
        Real ez = Kokkos::exp(Real(-0.35) * z);
        return -(u * Kokkos::sqrt(u) + b_bh * (z - c_over_d) * ez + bc_over_d - Real(1.0));
    }
}

struct UsdaSoilProps {
    Real k_dry, k_sat, c_dry, theta_wilt, theta_fc, theta_sat;
};

// Cosby (1984) / Noah-MP USDA 12-class soil texture thermal & hydraulic LUT (1=Sand .. 12=Clay).
ECHO_INLINE UsdaSoilProps usda_soil_props(int st) {
    switch (st) {
        case 1:  return {Real(0.30), Real(2.50), Real(1.47e6), Real(0.04), Real(0.16), Real(0.395)}; // Sand
        case 2:  return {Real(0.32), Real(2.35), Real(1.50e6), Real(0.06), Real(0.20), Real(0.410)}; // Loamy sand
        case 3:  return {Real(0.35), Real(2.15), Real(1.54e6), Real(0.08), Real(0.25), Real(0.435)}; // Sandy loam
        case 4:  return {Real(0.27), Real(1.70), Real(1.42e6), Real(0.10), Real(0.36), Real(0.485)}; // Silt loam
        case 5:  return {Real(0.26), Real(1.65), Real(1.40e6), Real(0.09), Real(0.35), Real(0.480)}; // Silt
        case 6:  return {Real(0.30), Real(1.90), Real(1.48e6), Real(0.10), Real(0.32), Real(0.451)}; // Loam
        case 7:  return {Real(0.33), Real(2.05), Real(1.52e6), Real(0.14), Real(0.31), Real(0.420)}; // Sandy clay loam
        case 8:  return {Real(0.25), Real(1.60), Real(1.42e6), Real(0.16), Real(0.38), Real(0.477)}; // Silty clay loam
        case 9:  return {Real(0.27), Real(1.70), Real(1.45e6), Real(0.15), Real(0.36), Real(0.476)}; // Clay loam
        case 10: return {Real(0.30), Real(1.95), Real(1.50e6), Real(0.18), Real(0.35), Real(0.426)}; // Sandy clay
        case 11: return {Real(0.23), Real(1.55), Real(1.40e6), Real(0.20), Real(0.40), Real(0.492)}; // Silty clay
        case 12: return {Real(0.22), Real(1.50), Real(1.38e6), Real(0.21), Real(0.41), Real(0.482)}; // Clay
        default: return {Real(0.27), Real(1.70), Real(1.42e6), Real(0.10), Real(0.36), Real(0.485)};
    }
}

// Shared land evapotranspiration beta (used identically by step_surface_column & refresh_u10m_v10m_column).
// gvf_val < 0 (sentinel) reproduces legacy bit-identical Jarvis SW-gated beta; gvf_val in [0, 1]
// partitions bare-soil direct evaporation (1 - g) vs. SW-gated canopy transpiration (g).
ECHO_INLINE Real compute_land_beta_evap(Real soil_avail, Real qs0, bool has_qs0,
                                        Real sw_dn_stom, bool apply_sw_gate, Real f_snow,
                                        Real gvf_val, Real theta_wilt, Real theta_fc) {
    Real beta_day = soil_avail;
    if (has_qs0 && qs0 > Real(0.0)) {
        const Real q_fac = Kokkos::max(Real(0.70), Kokkos::min(Real(1.25),
                                       Real(0.65) + Real(1.6) * (qs0 - Real(0.05))));
        beta_day = Kokkos::max(Real(0.02), Kokkos::min(Real(1.0), beta_day * q_fac));
    }
    Real beta_veg = beta_day;
    if (apply_sw_gate) {
        const Real f_sw       = Kokkos::min(Real(1.0), (sw_dn_stom / (sw_dn_stom + Real(80.0))) * Real(1.4));
        const Real beta_night = Kokkos::min(beta_day, Real(0.04));
        beta_veg = beta_night + f_sw * (beta_day - beta_night);
    }
    Real beta_land = beta_veg;
    if (gvf_val >= Real(0.0)) {
        const Real g = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val));
        const Real bare_wet = (has_qs0 && qs0 > Real(0.0))
                                  ? Kokkos::max(Real(0.02),
                                                Kokkos::min(Real(1.0),
                                                            (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)))
                                  : Real(0.5);
        const Real beta_bare = Kokkos::min(beta_day, bare_wet);
        beta_land = (Real(1.0) - g) * beta_bare + g * beta_veg;
    }
    return (Real(1.0) - f_snow) * beta_land + f_snow * Real(1.0);
}

struct TileFlux {
    Real hfx;      // Sensible heat flux [W m^-2]
    Real lhfx;     // Latent heat flux [W m^-2]
    Real ustar;    // Friction velocity [m s^-1]
    Real cd;       // Drag coefficient
    Real ch;       // Heat/moisture exchange coefficient
    Real t2;       // Tile 2m temperature [K]
    Real q2;       // Tile 2m mixing ratio [kg kg^-1]
    Real u10_fac;  // Ratio U_10m / U_1
};

// Solve MOST surface exchange for a single homogeneous surface tile (water, ice, or land).
// When dt_over_dz > 0, applies exact Backward-Euler implicit-exchange relaxation
// 1 / (1 + dt * C_h * U / dz0) so strong mountain/hurricane winds on thin k=0 cells
// can never trigger explicit 2*dt thermal oscillations or drive T_1 <= 0!
ECHO_INLINE TileFlux compute_most_tile(Real z1, Real u1_spd, Real th1, Real thv1, Real qv1,
                                       Real rho1, Real p1, Real pi1,
                                       Real t_sfc, Real z0m, Real z0h,
                                       Real beta_evap, bool is_ice_or_snow,
                                       Real dt_over_dz = Real(0.0)) {
    constexpr Real kappa = Real(0.4);
    constexpr Real cp_r  = static_cast<Real>(phys::cp);
    constexpr Real g_r   = static_cast<Real>(phys::g);

    Real th1_s   = Kokkos::max(Real(140.0), th1);
    Real thv1_s  = Kokkos::max(Real(140.0), thv1);
    Real z1_safe = Kokkos::max(Real(5.0), z1);
    Real es_sfc  = is_ice_or_snow ? microphysics::esat_ice(t_sfc) : microphysics::esat_liquid(t_sfc);
    Real qs_sfc  = microphysics::qsat_from_es(es_sfc, p1);
    Real q_sfc   = beta_evap * qs_sfc + (Real(1.0) - beta_evap) * Kokkos::min(qv1, qs_sfc);
    // Hydrostatic Exner pressure at the surface (z = 0) from level 1 (z = z1_safe)
    Real pi_sfc  = pi1 + (g_r / (cp_r * Kokkos::max(Real(150.0), thv1_s))) * z1_safe;
    Real th_sfc  = t_sfc / pi_sfc;
    Real thv_sfc = th_sfc * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * q_sfc);

    // Convective gustiness velocity w* prevents zero-flux collapse over warm lakes in light winds
    Real dthv = thv1_s - thv_sfc;
    Real w_gust = (dthv < Real(0.0))
                      ? Kokkos::cbrt(Kokkos::max(Real(0.0), -g_r / thv1_s * dthv * Real(600.0) * Real(0.002)))
                      : Real(0.0);
    Real wspd = Kokkos::sqrt(u1_spd * u1_spd + w_gust * w_gust + Real(1.44));

    Real z0m_c = Kokkos::max(Real(1.0e-4), Kokkos::min(Real(0.25) * z1_safe, z0m));
    Real z0h_c = Kokkos::max(Real(1.0e-6), Kokkos::min(z0m_c, z0h));

    // Bulk Richardson number Rib
    Real rib = (g_r * z1_safe / thv1_s) * dthv / (wspd * wspd);
    rib = Kokkos::max(Real(-10.0), Kokkos::min(Real(1.2), rib));

    Real ln_zm = Kokkos::log(z1_safe / z0m_c);
    Real ln_zh = Kokkos::log(z1_safe / z0h_c);

    // Damped fixed-point iterations for stability parameter zeta = z1 / L
    Real zeta = (rib < Real(0.0))
                    ? Kokkos::max(Real(-5.0), rib * ln_zm)
                    : Kokkos::min(Real(1.3), rib * ln_zm / Kokkos::max(Real(0.1), Real(1.0) - Real(4.5) * Kokkos::min(Real(0.20), rib)));

    Real fm = ln_zm;
    Real fh = ln_zh;
    for (int it = 0; it < 6; ++it) {
        Real psim1 = psi_m(zeta);
        Real psih1 = psi_h(zeta);
        Real psim0 = psi_m(zeta * (z0m_c / z1_safe));
        Real psih0 = psi_h(zeta * (z0h_c / z1_safe));
        fm = Kokkos::max(Real(1.5), ln_zm - psim1 + psim0);
        fh = Kokkos::max(Real(1.5), ln_zh - psih1 + psih0);
        Real zeta_new = Kokkos::max(Real(-10.0), Kokkos::min(Real(1.3), rib * (fm * fm) / fh));
        zeta = (rib > Real(0.0)) ? (Real(0.35) * zeta + Real(0.65) * zeta_new) : zeta_new;
    }
    fm = Kokkos::max(Real(1.5), ln_zm - psi_m(zeta) + psi_m(zeta * (z0m_c / z1_safe)));
    fh = Kokkos::max(Real(1.5), ln_zh - psi_h(zeta) + psi_h(zeta * (z0h_c / z1_safe)));

    Real cd = (kappa * kappa) / (fm * fm);
    Real ch = (kappa * kappa) / (fm * fh);
    Real ustar = Kokkos::max(Real(0.02), Kokkos::sqrt(cd) * wspd);

    Real inv_imp = Real(1.0) / (Real(1.0) + Kokkos::max(Real(0.0), ch * wspd * dt_over_dz));
    Real ch_eff  = ch * inv_imp;
    Real latent  = is_ice_or_snow ? static_cast<Real>(phys::Ls) : static_cast<Real>(phys::Lv);
    Real hfx     = rho1 * cp_r * pi1 * ch_eff * wspd * (th_sfc - th1_s);
    Real lhfx    = rho1 * latent * ch_eff * wspd * (q_sfc - qv1);

    // Diagnose 2m T/q and 10m wind factor via MOST log-stability profile
    Real z2_eff = Kokkos::max(z0h_c * Real(2.0), Real(2.0));
    Real f2 = Kokkos::max(Real(0.5), Kokkos::log(z2_eff / z0h_c) - psi_h(zeta * (z2_eff / z1_safe)) + psi_h(zeta * (z0h_c / z1_safe)));
    Real frac_2m = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f2 / fh));
    Real th2 = th_sfc + frac_2m * (th1_s - th_sfc);
    Real q2  = q_sfc + frac_2m * (qv1 - q_sfc);
    // Hydrostatic Exner adjustment from z1 (~30 m AGL) down to 2 m AGL (~+0.27 K adiabatic warming)
    Real pi_2m = pi1 + (g_r / (cp_r * Kokkos::max(Real(150.0), thv1_s))) * Kokkos::max(Real(0.0), z1_safe - Real(2.0));
    Real t2  = th2 * pi_2m;

    Real z10_eff = Kokkos::max(z0m_c * Real(2.0), Real(10.0));
    Real f10 = Kokkos::max(Real(0.5), Kokkos::log(z10_eff / z0m_c) - psi_m(zeta * (z10_eff / z1_safe)) + psi_m(zeta * (z0m_c / z1_safe)));
    Real u10_fac = Kokkos::max(Real(0.2), Kokkos::min(Real(1.2), f10 / fm));

    return TileFlux{hfx, lhfx, ustar, cd, ch_eff, t2, Kokkos::max(Real(0.0), q2), u10_fac};
}

// Shared column-local MOST + fractional Water/Ice/Land tiling + 4-layer implicit soil + 1-layer snowpack kernel.
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required SurfaceColumnAccessor methods:
//   Real dz0() const;  Real u1() const;  Real v1() const;
//   Real pi1() const;  Real rho1() const; Real th1() const; Real qv1() const;
//   Real land_mask() const; Real z0_land() const; Real soil_avail() const;
//   Real sst() const; Real ice_frac() const;
//   Real sw_net() const; Real lw_net() const (or Real& lw_net());
//   Optional: Real lw_down() const; Real emiss_land() const; Real q_soil0() const;
//   Real& t_soil(int l); Real& snow_swe(); Real& t_ice(); Real& t_skin();
//   Real& hfx(); Real& lhfx(); Real& ustar(); Real& taux(); Real& tauy();
//   Real& t2m(); Real& q2m(); Real& u10m(); Real& v10m();
template <typename SurfaceColumnAccessor>
ECHO_INLINE void step_surface_column(SurfaceColumnAccessor& col, double dt,
                                     Real d_precip_ice_mm = Real(0.0),
                                     Real d_precip_rain_mm = Real(0.0)) {
    constexpr Real p0_r     = static_cast<Real>(phys::p0);
    constexpr Real g_r      = static_cast<Real>(phys::g);
    constexpr Real t0_r     = static_cast<Real>(phys::T0);
    constexpr Real sigma_sb = Real(5.670374419e-8);
    constexpr Real nu_air   = Real(1.5e-5);
    const Real dt_r = static_cast<Real>(dt);

    constexpr bool has_lw_down   = requires(const SurfaceColumnAccessor& c) { c.lw_down(); };
    constexpr bool has_sw_down   = requires(const SurfaceColumnAccessor& c) { c.sw_down(); };
    constexpr bool has_emiss     = requires(const SurfaceColumnAccessor& c) { c.emiss_land(); };
    constexpr bool has_lw_ref    = requires(SurfaceColumnAccessor& c) { c.lw_net() = Real(0.0); };
    constexpr bool has_qsoil0    = requires(const SurfaceColumnAccessor& c) { c.q_soil0(); };
    constexpr bool has_qsoil_mut = requires(SurfaceColumnAccessor& c) { c.q_soil(0) = Real(0.0); };
    constexpr bool has_gvf       = requires(const SurfaceColumnAccessor& c) { c.gvf(); };
    constexpr bool has_soil_type = requires(const SurfaceColumnAccessor& c) { c.soil_type(); };

    Real dz0_safe   = Kokkos::max(Real(5.0), col.dz0());
    Real dt_over_dz = dt_r / dz0_safe;
    Real z1         = Real(0.5) * dz0_safe;
    Real u1_v   = col.u1();
    Real v1_v   = col.v1();
    Real u1_s   = Kokkos::isfinite(u1_v) ? Kokkos::max(Real(-500.0), Kokkos::min(Real(500.0), u1_v)) : Real(0.0);
    Real v1_s   = Kokkos::isfinite(v1_v) ? Kokkos::max(Real(-500.0), Kokkos::min(Real(500.0), v1_v)) : Real(0.0);
    Real u1_spd = Kokkos::sqrt(u1_s * u1_s + v1_s * v1_s);

    Real pi1_v = Kokkos::max(Real(0.2), col.pi1());
    Real p1    = p0_r * (pi1_v * pi1_v * pi1_v * Kokkos::sqrt(pi1_v));
    Real rho1  = col.rho1();
    Real th1   = col.th1();
    Real qv1   = Kokkos::max(Real(0.0), col.qv1());
    Real thv1  = th1 * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv1);

    Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac()));
    Real f_wat  = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);

    Real em_land_v = Real(0.96);
    if constexpr (has_emiss) em_land_v = col.emiss_land();
    Real em_land_out = em_land_v;
    constexpr Real em_ice_v = Real(0.97);
    constexpr Real em_wat_v = Real(0.985);
    Real lw_dn_v = Real(0.0);
    bool use_live_lw = false;
    if constexpr (has_lw_down) {
        Real raw_lwd = col.lw_down();
        lw_dn_v = Kokkos::isfinite(raw_lwd) ? raw_lwd : Real(0.0);
        use_live_lw = (lw_dn_v > Real(1.0));
    }

    Real tot_hfx = Real(0.0);
    Real tot_lhfx = Real(0.0);
    Real tot_cd = Real(0.0);
    Real tot_ustar = Real(0.0);
    Real tot_t2 = Real(0.0);
    Real tot_q2 = Real(0.0);
    Real tot_u10f = Real(0.0);
    Real tot_tskin = Real(0.0);
    Real ts_w_used = t0_r;
    Real ts_i_prev = t0_r;

    Real raw_swn = col.sw_net();
    Real raw_lwn = col.lw_net();
    Real sw_net_v = Kokkos::isfinite(raw_swn) ? raw_swn : Real(0.0);
    Real r_net_cached = sw_net_v + (Kokkos::isfinite(raw_lwn) ? raw_lwn : Real(0.0));

    // 1. Open Water Tile (Great Lakes / Ocean SST with Charnock + COARE 3.5 / Donelan drag & scalar caps)
    if (f_wat > Real(1.0e-4)) {
        Real us_prev = Kokkos::max(Real(0.05), col.ustar());
        // Cap ocean momentum roughness at 2.85e-3 m (Donelan 2004 / COARE 3.5 / WRF isftcflx=1 / IFS):
        // leaves U1 <= 20 m/s bit-identical while preventing 2x Cd runaway in hurricanes/bomb cyclones!
        Real z0_w = Kokkos::min(Real(2.85e-3),
                                Kokkos::max(Real(1.5e-4),
                                            Real(0.11) * nu_air / us_prev + Real(0.018) * us_prev * us_prev / g_r));
        Real rr_w = Kokkos::max(Real(1.0e-3), z0_w * us_prev / nu_air);
        // COARE 3.5 scalar roughness z0h capped at 1.1e-4 m (prevents high-wind flux runaway)
        Real z0h_w = Kokkos::max(Real(1.0e-6),
                                 Kokkos::min(Real(1.1e-4), Real(5.5e-5) * Kokkos::pow(rr_w, Real(-0.6))));
        Real raw_sst = col.sst();
        Real ts_w = Kokkos::isfinite(raw_sst) ? Kokkos::max(Real(265.0), Kokkos::min(Real(320.0), raw_sst)) : t0_r;
        ts_w_used = ts_w;
        TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                        ts_w, z0_w, z0h_w, Real(1.0), false, dt_over_dz);
        tot_hfx   += f_wat * tf.hfx;
        tot_lhfx  += f_wat * tf.lhfx;
        tot_cd    += f_wat * tf.cd;
        tot_ustar += f_wat * tf.ustar;
        tot_t2    += f_wat * tf.t2;
        tot_q2    += f_wat * tf.q2;
        tot_u10f  += f_wat * tf.u10_fac;
        tot_tskin += f_wat * ts_w;
    }

    // 2. Lake / Sea Ice Tile (prognostic ice skin temp capped at 273.15 K)
    if (f_ice > Real(1.0e-4)) {
        Real raw_ti = col.t_ice();
        Real ts_i = Kokkos::isfinite(raw_ti) ? Kokkos::max(Real(200.0), Kokkos::min(t0_r, raw_ti)) : t0_r;
        ts_i_prev = ts_i;
        TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                        ts_i, Real(0.003), Real(0.001), Real(1.0), true, dt_over_dz);
        Real r_net_ice = r_net_cached;
        if (use_live_lw) {
            Real ti2 = ts_i * ts_i;
            // Kirchhoff's Law: absorbed LW = em * lw_dn, emitted = em * sigma * T^4 (reflects (1-em)*lw_dn)
            r_net_ice = sw_net_v + em_ice_v * (lw_dn_v - sigma_sb * ti2 * ti2);
        }
        Real c_ice = Real(2.0e5);
        // 1.5 m snow-covered Arctic/Hudson Bay winter sea-ice conductance (~1.5 W m^-2 K^-1, IFS / Noah)
        Real g_cond = Real(1.5) * (t0_r - ts_i);
        Real ts_i_new = ts_i + dt_r * (r_net_ice - tf.hfx - tf.lhfx + g_cond) / c_ice;
        ts_i_new = Kokkos::max(Real(210.0), Kokkos::min(t0_r, ts_i_new));
        col.t_ice() = ts_i_new;

        tot_hfx   += f_ice * tf.hfx;
        tot_lhfx  += f_ice * tf.lhfx;
        tot_cd    += f_ice * tf.cd;
        tot_ustar += f_ice * tf.ustar;
        tot_t2    += f_ice * tf.t2;
        tot_q2    += f_ice * tf.q2;
        tot_u10f  += f_ice * tf.u10_fac;
        tot_tskin += f_ice * ts_i_new;
    }

    // 3. Land Tile (5-layer fully-implicit [T_skin, 4-layer soil] + snow thermal insulation + Zilitinkevich z0h)
    if (f_land > Real(1.0e-4)) {
        Real swe = col.snow_swe();
        if (d_precip_ice_mm > Real(0.0)) {
            swe += d_precip_ice_mm;
            col.snow_swe() = swe;
        }
        Real f_snow = Kokkos::min(Real(1.0), swe / Real(25.0));
        // Established winter snowpack (> 5 mm SWE) acts as a near-blackbody IR emitter (~0.985)
        Real f_snow_em = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
        Real em_land_eff = em_land_v + f_snow_em * Kokkos::max(Real(0.0), Real(0.985) - em_land_v);
        em_land_out = em_land_eff;
        // On pure-land and mixed coastal cells (f_land > 0.01), invert the previous tiled
        // t_skin = f_wat*ts_w + f_ice*ts_i + f_land*ts_l so coastal land skin temperature
        // persists cleanly across steps without SST contamination; fall back to t_soil(0) on slivers.
        Real ts_cur = col.t_skin();
        const Real t_air_safe = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th1 * pi1_v));
        const Real t_soil0_raw = col.t_soil(0);
        Real ts_l = (Kokkos::isfinite(t_soil0_raw) && t_soil0_raw > Real(150.0) && t_soil0_raw < Real(360.0))
                        ? t_soil0_raw
                        : t_air_safe;
        if (f_land > Real(0.01) && Kokkos::isfinite(ts_cur)) {
            Real ts_l_rec = (f_land > Real(0.99))
                                ? ts_cur
                                : ((ts_cur - f_wat * ts_w_used - f_ice * ts_i_prev) / f_land);
            if (ts_l_rec > Real(180.0) && ts_l_rec < Real(350.0)) ts_l = ts_l_rec;
        }
        ts_l = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), ts_l));
        // Physical snowpack skin cannot exceed 0 C (273.15 K): enforce melt-point cap BEFORE
        // computing MOST sensible/latent fluxes and T2m so warm-init snow never superheats the PBL!
        if (f_snow > Real(0.25) && ts_l > t0_r) {
            ts_l = t0_r;
        }
        // Snow smooths herbaceous understory but preserves forest/building/subgrid-terrain form drag
        Real z0_snow = Kokkos::max(Real(0.005), Real(0.55) * col.z0_land());
        Real z0_eff = (Real(1.0) - f_snow) * col.z0_land() + f_snow * z0_snow;
        // Zilitinkevich (1995) thermal roughness length over land (C_zil = 0.1).
        // Decouple orographic momentum roughness (up to 2.5 m) from thermal roughness z0h (cap <= 0.35 m)
        // matching ECMWF IFS / WRF-MYNN so steep mountains don't collapse z0h by 1000x!
        Real us_prev = Kokkos::max(Real(0.05), col.ustar());
        Real z0_for_h = Kokkos::min(Real(0.35), z0_eff);
        Real re_star = us_prev * z0_for_h / nu_air;
        Real z0h_eff = Kokkos::max(
            Real(1.0e-5),
            z0_for_h * Kokkos::exp(-Real(0.4) * Real(0.1) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_star))));

        Real qs0_val = Real(0.0);
        if constexpr (has_qsoil0) qs0_val = col.q_soil0();
        Real gvf_val = Real(-1.0);
        if constexpr (has_gvf) gvf_val = col.gvf();
        int soil_cls = 0;
        if constexpr (has_soil_type) soil_cls = col.soil_type();
        const bool use_usda = (soil_cls >= 1 && soil_cls <= 12);
        const UsdaSoilProps sp = usda_soil_props(soil_cls);

        Real sw_dn_stom = Kokkos::max(Real(0.0), sw_net_v * Real(1.25));
        if constexpr (has_sw_down) {
            Real raw_swd = col.sw_down();
            if (Kokkos::isfinite(raw_swd)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swd);
        }
        Real beta_eff = compute_land_beta_evap(
            col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true, f_snow,
            gvf_val, sp.theta_wilt, sp.theta_fc);

        TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                        ts_l, z0_eff, z0h_eff, beta_eff, f_snow > Real(0.5), dt_over_dz);

        Real r_net_land = r_net_cached;
        if (use_live_lw) {
            Real tl2 = ts_l * ts_l;
            // Kirchhoff's Law: LW_net = em * (LW_dn - sigma * T^4), consistent with radiation_column.hpp
            r_net_land = sw_net_v + em_land_eff * (lw_dn_v - sigma_sb * tl2 * tl2);
        }

        // 5x5 fully-implicit coupled [T_skin, T_soil(0..3)] tridiagonal solver with linearized
        // radiative + sensible + latent feedback on the skin diagonal (unconditionally stable for any dt!)
        const SolverReal dz_soil[4] = {0.10, 0.30, 0.60, 1.00};
        SolverReal q_moist = SolverReal(0.28);
        if constexpr (has_qsoil0) {
            const Real qs0 = col.q_soil0();
            if (qs0 > Real(0.0)) {
                q_moist = Kokkos::max(SolverReal(0.05), Kokkos::min(SolverReal(0.45), static_cast<SolverReal>(qs0)));
            }
        }
        const SolverReal q_norm = (q_moist - SolverReal(0.05)) / SolverReal(0.40);
        // Soil thermal properties: sentinel soil_type==0 preserves legacy bit-identical silt loam;
        // soil_type in 1..12 evaluates Kersten conductivity & de Vries heat capacity from USDA LUT.
        SolverReal k_soil = SolverReal(1.30) + SolverReal(0.75) * q_norm;
        SolverReal c_vol  = SolverReal(2.20e6) + SolverReal(0.65e6) * q_norm;
        if (use_usda) {
            const SolverReal se = Kokkos::max(
                SolverReal(0.0),
                Kokkos::min(SolverReal(1.0),
                            (q_moist - static_cast<SolverReal>(sp.theta_wilt)) /
                                Kokkos::max(SolverReal(0.05), static_cast<SolverReal>(sp.theta_sat - sp.theta_wilt))));
            k_soil = static_cast<SolverReal>(sp.k_dry) +
                     static_cast<SolverReal>(sp.k_sat - sp.k_dry) * Kokkos::sqrt(se);
            c_vol  = static_cast<SolverReal>(sp.c_dry) + SolverReal(4.184e6) * q_moist;
        }
        const SolverReal dt_s = static_cast<SolverReal>(dt);
        const SolverReal ts0  = static_cast<SolverReal>(ts_l);
        const SolverReal fs_s = static_cast<SolverReal>(f_snow);

        const SolverReal c_snow_eff = Kokkos::min(SolverReal(6.5e4),
                                                  SolverReal(4.5e4) + SolverReal(250.0) * static_cast<SolverReal>(swe));
        const SolverReal g_clamped  = (gvf_val >= Real(0.0))
                                          ? static_cast<SolverReal>(Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val)))
                                          : SolverReal(-1.0);
        const SolverReal c_bare_eff = (g_clamped >= SolverReal(0.0))
                                          ? (SolverReal(9.0e4) + SolverReal(5.5e4) * g_clamped)
                                          : SolverReal(1.10e5);
        const SolverReal c_skin  = (SolverReal(1.0) - fs_s) * c_bare_eff + fs_s * c_snow_eff;
        const SolverReal d_snow  = static_cast<SolverReal>(swe) / SolverReal(200.0);
        const SolverReal r_soil0 = SolverReal(0.5) * dz_soil[0] / k_soil;
        const SolverReal pi_sfc_l = static_cast<SolverReal>(pi1_v) +
                                    (static_cast<SolverReal>(g_r) /
                                     (static_cast<SolverReal>(phys::cp) * Kokkos::max(SolverReal(150.0), static_cast<SolverReal>(thv1)))) *
                                    static_cast<SolverReal>(Kokkos::max(Real(5.0), z1));
        const SolverReal dth_sk = static_cast<SolverReal>(th1) - ts0 / pi_sfc_l;
        const SolverReal s_stab = Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                  (dth_sk + SolverReal(0.5)) / SolverReal(2.0)));
        const SolverReal r_skin_bare =
            (g_clamped >= SolverReal(0.0))
                ? ((SolverReal(1.0) - fs_s) * ((SolverReal(0.002) + SolverReal(0.003) * g_clamped) +
                                               (SolverReal(0.003) + SolverReal(0.005) * g_clamped) * s_stab))
                : ((SolverReal(1.0) - fs_s) * (SolverReal(0.003) + SolverReal(0.005) * s_stab));
        const SolverReal r_snow  = Kokkos::min(SolverReal(0.5) * d_snow, SolverReal(0.035)) / SolverReal(0.30);
        const SolverReal g_skin  = SolverReal(1.0) / (r_soil0 + r_skin_bare + r_snow);

        const SolverReal d_lw = use_live_lw
                                    ? (SolverReal(4.0) * static_cast<SolverReal>(em_land_eff) *
                                       static_cast<SolverReal>(sigma_sb) * ts0 * ts0 * ts0)
                                    : SolverReal(0.0);
        const Real es_s    = (f_snow > Real(0.5)) ? microphysics::esat_ice(ts_l) : microphysics::esat_liquid(ts_l);
        const Real qs_s    = microphysics::qsat_from_es(es_s, p1);
        const Real q_sfc_l = beta_eff * qs_s + (Real(1.0) - beta_eff) * Kokkos::min(qv1, qs_s);
        const SolverReal thv1_fb = Kokkos::max(SolverReal(140.0), static_cast<SolverReal>(thv1));
        const SolverReal thv_sfc_fb = (ts0 / pi_sfc_l) *
                                      (SolverReal(1.0) + static_cast<SolverReal>(phys::rv_rd_m1) * static_cast<SolverReal>(q_sfc_l));
        const SolverReal dthv_fb = thv1_fb - thv_sfc_fb;
        const SolverReal w_gust_fb =
            (dthv_fb < SolverReal(0.0))
                ? Kokkos::cbrt(Kokkos::max(SolverReal(0.0),
                                           -static_cast<SolverReal>(g_r) / thv1_fb * dthv_fb * SolverReal(600.0) * SolverReal(0.002)))
                : SolverReal(0.0);
        const SolverReal wspd_fb = Kokkos::sqrt(static_cast<SolverReal>(u1_spd * u1_spd) +
                                                w_gust_fb * w_gust_fb + SolverReal(1.44));
        const SolverReal g_exch  = static_cast<SolverReal>(rho1 * tf.ch) * wspd_fb;
        const SolverReal d_h     = g_exch * static_cast<SolverReal>(phys::cp);
        const SolverReal lat_s = static_cast<SolverReal>((f_snow > Real(0.5)) ? phys::Ls : phys::Lv);
        const SolverReal dqs_dt = static_cast<SolverReal>(qs_s) * lat_s /
                                  (static_cast<SolverReal>(phys::Rv) * ts0 * ts0);
        // During dew condensation (qv1 > qs_s), compute_most_tile sets q_sfc = qs_s (effective beta = 1.0)
        const SolverReal beta_le_fb = (qv1 > qs_s) ? SolverReal(1.0) : static_cast<SolverReal>(beta_eff);
        const SolverReal d_le = g_exch * beta_le_fb * lat_s * dqs_dt;
        const SolverReal g_fb = Kokkos::max(SolverReal(0.0), d_lw + d_h + d_le);

        SolverReal a[5] = {0, 0, 0, 0, 0};
        SolverReal b[5] = {0, 0, 0, 0, 0};
        SolverReal c[5] = {0, 0, 0, 0, 0};
        SolverReal d[5] = {0, 0, 0, 0, 0};

        // Row 0: Thin skin / snowpack interface layer
        a[0] = SolverReal(0.0);
        c[0] = -dt_s * g_skin / c_skin;
        b[0] = SolverReal(1.0) + dt_s * (g_skin + g_fb) / c_skin;
        d[0] = ts0 + dt_s * (static_cast<SolverReal>(r_net_land - tf.hfx - tf.lhfx) + g_fb * ts0) / c_skin;

        // Rows 1..4: 4-layer soil column coupled conservatively to skin
        for (int l = 0; l < 4; ++l) {
            const int m = l + 1;
            const SolverReal cap  = c_vol * dz_soil[l];
            const SolverReal g_up = (l == 0) ? g_skin : (k_soil / (SolverReal(0.5) * (dz_soil[l - 1] + dz_soil[l])));
            const SolverReal g_dn = (l < 3)  ? (k_soil / (SolverReal(0.5) * (dz_soil[l] + dz_soil[l + 1]))) : SolverReal(0.0);
            a[m] = -dt_s * g_up / cap;
            c[m] = -dt_s * g_dn / cap;
            b[m] = SolverReal(1.0) + dt_s * (g_up + g_dn) / cap;
            const Real t_soil_l = col.t_soil(l);
            const Real t_soil_safe =
                (Kokkos::isfinite(t_soil_l) && t_soil_l > Real(150.0) && t_soil_l < Real(360.0))
                    ? t_soil_l
                    : ts_l;
            d[m] = static_cast<SolverReal>(t_soil_safe);
        }

        for (int m = 1; m < 5; ++m) {
            SolverReal mult = a[m] / b[m - 1];
            b[m] -= mult * c[m - 1];
            d[m] -= mult * d[m - 1];
        }
        SolverReal t_new[5];
        t_new[4] = d[4] / b[4];
        for (int m = 3; m >= 0; --m) {
            t_new[m] = (d[m] - c[m] * t_new[m + 1]) / b[m];
        }

        if (swe > Real(0.01) && t_new[0] > static_cast<SolverReal>(t0_r)) {
            SolverReal excess_e = (t_new[0] - static_cast<SolverReal>(t0_r)) * c_skin;
            SolverReal melt_mm = excess_e / static_cast<SolverReal>(phys::Lf);
            if (melt_mm >= static_cast<SolverReal>(swe)) {
                SolverReal swe_prev = static_cast<SolverReal>(swe);
                swe = Real(0.0);
                t_new[0] = static_cast<SolverReal>(t0_r) +
                           (excess_e - swe_prev * static_cast<SolverReal>(phys::Lf)) / c_skin;
            } else {
                swe -= static_cast<Real>(melt_mm);
                t_new[0] = static_cast<SolverReal>(t0_r);
            }
            col.snow_swe() = swe;
        }

        const Real ts_l_new = static_cast<Real>(Kokkos::max(SolverReal(200.0), Kokkos::min(SolverReal(340.0), t_new[0])));
        for (int l = 0; l < 4; ++l) {
            col.t_soil(l) = static_cast<Real>(Kokkos::max(SolverReal(200.0), Kokkos::min(SolverReal(340.0), t_new[l + 1])));
        }
        // Prognostic top-2-layer soil-moisture bucket (unfrozen snow-free land: rain infiltration,
        // bare/root ET partitioning, and water-conserving vertical relaxation in [theta_wilt, theta_sat])
        if constexpr (has_qsoil_mut) {
            if ((dt_r > Real(0.0) || d_precip_rain_mm > Real(0.0)) &&
                f_snow < Real(0.5) && ts_l_new > t0_r && col.t_soil(0) > t0_r &&
                col.q_soil(0) > Real(0.0) && col.q_soil(1) > Real(0.0)) {
                const Real q0_lo   = Kokkos::min(col.q_soil(0), sp.theta_wilt);
                const Real q1_lo   = Kokkos::min(col.q_soil(1), sp.theta_wilt);
                const Real g_et    = (gvf_val >= Real(0.0)) ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val)) : Real(0.5);
                const Real evap_mm = Kokkos::max(Real(0.0), tf.lhfx) * dt_r / static_cast<Real>(phys::Lv);
                const Real rain_mm = Kokkos::max(Real(0.0), d_precip_rain_mm);
                Real q0 = col.q_soil(0) + (rain_mm - (Real(1.0) - g_et) * evap_mm) / Real(100.0);
                Real q1 = col.q_soil(1) - (g_et * evap_mm) / Real(300.0);
                const Real dq_d = Kokkos::min(Real(0.25), dt_r / Real(86400.0)) * (q0 - q1);
                q0 -= dq_d;
                q1 += dq_d * (Real(100.0) / Real(300.0));
                col.q_soil(0) = Kokkos::max(q0_lo, Kokkos::min(sp.theta_sat, q0));
                col.q_soil(1) = Kokkos::max(q1_lo, Kokkos::min(sp.theta_sat, q1));
            }
        }

        tot_hfx   += f_land * tf.hfx;
        tot_lhfx  += f_land * tf.lhfx;
        tot_cd    += f_land * tf.cd;
        tot_ustar += f_land * tf.ustar;
        tot_t2    += f_land * tf.t2;
        tot_q2    += f_land * tf.q2;
        tot_u10f  += f_land * tf.u10_fac;
        tot_tskin += f_land * ts_l_new;
    }

    col.hfx()    = tot_hfx;
    col.lhfx()   = tot_lhfx;
    col.ustar()  = tot_ustar;
    col.taux()   = -rho1 * tot_cd * u1_spd * u1_s;
    col.tauy()   = -rho1 * tot_cd * u1_spd * v1_s;
    col.t_skin() = tot_tskin;
    if constexpr (has_lw_ref) {
        if (use_live_lw) {
            Real em_sfc = f_land * em_land_out + f_ice * em_ice_v + f_wat * em_wat_v;
            Real ts2 = tot_tskin * tot_tskin;
            col.lw_net() = em_sfc * (lw_dn_v - sigma_sb * ts2 * ts2);
        }
    }
    col.t2m()    = tot_t2;
    col.q2m()    = tot_q2;
    col.u10m()   = tot_u10f * u1_s;
    col.v10m()   = tot_u10f * v1_s;
}

// Lightweight diagnostic refresh of 10 m winds (u10m, v10m) — and optionally 2 m (t2m, q2m)
// when col exposes t2m()/q2m() — AFTER PBL drag, TOFD, radiation, and Davies have updated k=0.
template <typename SurfaceColumnAccessor>
ECHO_INLINE void refresh_u10m_v10m_column(SurfaceColumnAccessor& col) {
    constexpr Real p0_r   = static_cast<Real>(phys::p0);
    constexpr Real g_r    = static_cast<Real>(phys::g);
    constexpr Real nu_air = Real(1.5e-5);
    constexpr bool has_qsoil0    = requires(const SurfaceColumnAccessor& c) { c.q_soil0(); };
    constexpr bool has_sw_down   = requires(const SurfaceColumnAccessor& c) { c.sw_down(); };
    constexpr bool has_sw_net    = requires(const SurfaceColumnAccessor& c) { c.sw_net(); };
    constexpr bool has_tskin_c   = requires(SurfaceColumnAccessor& c) { c.t_skin(); };
    constexpr bool has_t2m_ref   = requires(SurfaceColumnAccessor& c) { c.t2m() = Real(0.0); };
    constexpr bool has_q2m_ref   = requires(SurfaceColumnAccessor& c) { c.q2m() = Real(0.0); };
    constexpr bool has_gvf       = requires(const SurfaceColumnAccessor& c) { c.gvf(); };
    constexpr bool has_soil_type = requires(const SurfaceColumnAccessor& c) { c.soil_type(); };

    const Real dz0_safe = Kokkos::max(Real(5.0), col.dz0());
    const Real z1       = Real(0.5) * dz0_safe;
    const Real u1_v     = col.u1();
    const Real v1_v     = col.v1();
    const Real u1_s     = Kokkos::isfinite(u1_v) ? Kokkos::max(Real(-500.0), Kokkos::min(Real(500.0), u1_v)) : Real(0.0);
    const Real v1_s     = Kokkos::isfinite(v1_v) ? Kokkos::max(Real(-500.0), Kokkos::min(Real(500.0), v1_v)) : Real(0.0);
    const Real u1_spd   = Kokkos::sqrt(u1_s * u1_s + v1_s * v1_s);

    const Real pi1_v = Kokkos::max(Real(0.2), col.pi1());
    const Real p1    = p0_r * (pi1_v * pi1_v * pi1_v * Kokkos::sqrt(pi1_v));
    const Real rho1  = col.rho1();
    const Real th1   = col.th1();
    const Real qv1   = Kokkos::max(Real(0.0), col.qv1());
    const Real thv1  = th1 * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv1);

    const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    const Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac()));
    const Real f_wat  = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    const Real us_prev = Kokkos::max(Real(0.05), col.ustar());

    Real tot_u10f = Real(0.0);
    Real tot_t2   = Real(0.0);
    Real tot_q2   = Real(0.0);
    Real ts_w_ref = static_cast<Real>(phys::T0);
    Real ts_i_ref = static_cast<Real>(phys::T0);

    if (f_wat > Real(1.0e-4)) {
        const Real z0_w = Kokkos::min(Real(2.85e-3),
                                      Kokkos::max(Real(1.5e-4),
                                                  Real(0.11) * nu_air / us_prev + Real(0.018) * us_prev * us_prev / g_r));
        const Real rr_w = Kokkos::max(Real(1.0e-3), z0_w * us_prev / nu_air);
        const Real z0h_w = Kokkos::max(Real(1.0e-6),
                                       Kokkos::min(Real(1.1e-4), Real(5.5e-5) * Kokkos::pow(rr_w, Real(-0.6))));
        const Real raw_sst = col.sst();
        ts_w_ref = Kokkos::isfinite(raw_sst) ? Kokkos::max(Real(265.0), Kokkos::min(Real(320.0), raw_sst))
                                             : static_cast<Real>(phys::T0);
        const TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                              ts_w_ref, z0_w, z0h_w, Real(1.0), false);
        tot_u10f += f_wat * tf.u10_fac;
        tot_t2   += f_wat * tf.t2;
        tot_q2   += f_wat * tf.q2;
    }

    if (f_ice > Real(1.0e-4)) {
        const Real raw_ti = col.t_ice();
        ts_i_ref = Kokkos::isfinite(raw_ti) ? Kokkos::max(Real(200.0), Kokkos::min(static_cast<Real>(phys::T0), raw_ti))
                                            : static_cast<Real>(phys::T0);
        const TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                              ts_i_ref, Real(0.003), Real(0.001), Real(1.0), true);
        tot_u10f += f_ice * tf.u10_fac;
        tot_t2   += f_ice * tf.t2;
        tot_q2   += f_ice * tf.q2;
    }

    if (f_land > Real(1.0e-4)) {
        const Real f_snow  = Kokkos::min(Real(1.0), col.snow_swe() / Real(25.0));
        const Real z0_snow = Kokkos::max(Real(0.005), Real(0.55) * col.z0_land());
        const Real z0_eff  = (Real(1.0) - f_snow) * col.z0_land() + f_snow * z0_snow;
        const Real z0_for_h = Kokkos::min(Real(0.35), z0_eff);
        const Real re_star = us_prev * z0_for_h / nu_air;
        const Real z0h_eff = Kokkos::max(
            Real(1.0e-5),
            z0_for_h * Kokkos::exp(-Real(0.4) * Real(0.1) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_star))));
        Real qs0_val = Real(0.0);
        if constexpr (has_qsoil0) qs0_val = col.q_soil0();
        Real gvf_val = Real(-1.0);
        if constexpr (has_gvf) gvf_val = col.gvf();
        int soil_cls = 0;
        if constexpr (has_soil_type) soil_cls = col.soil_type();
        const UsdaSoilProps sp = usda_soil_props(soil_cls);
        Real sw_dn_stom = Real(0.0);
        constexpr bool has_sw_any = has_sw_down || has_sw_net;
        if constexpr (has_sw_any) {
            if constexpr (has_sw_down) {
                const Real raw_swd = col.sw_down();
                if (Kokkos::isfinite(raw_swd)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swd);
            } else {
                const Real raw_swn = col.sw_net();
                if (Kokkos::isfinite(raw_swn)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swn * Real(1.25));
            }
        }
        const Real beta_eff = compute_land_beta_evap(
            col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, has_sw_any, f_snow,
            gvf_val, sp.theta_wilt, sp.theta_fc);
        Real ts_l = col.t_soil(0);
        if constexpr (has_tskin_c) {
            const Real ts_c = col.t_skin();
            if (f_land > Real(0.01) && Kokkos::isfinite(ts_c)) {
                const Real ts_l_rec = (f_land > Real(0.99))
                                          ? ts_c
                                          : ((ts_c - f_wat * ts_w_ref - f_ice * ts_i_ref) / f_land);
                if (ts_l_rec > Real(180.0) && ts_l_rec < Real(350.0)) ts_l = ts_l_rec;
            }
        }
        if (f_snow > Real(0.25) && ts_l > static_cast<Real>(phys::T0)) {
            ts_l = static_cast<Real>(phys::T0);
        }
        const TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                              ts_l, z0_eff, z0h_eff, beta_eff, f_snow > Real(0.5));
        tot_u10f += f_land * tf.u10_fac;
        tot_t2   += f_land * tf.t2;
        tot_q2   += f_land * tf.q2;
    }

    col.u10m() = tot_u10f * u1_s;
    col.v10m() = tot_u10f * v1_s;
    if constexpr (has_t2m_ref) col.t2m() = tot_t2;
    if constexpr (has_q2m_ref) col.q2m() = tot_q2;
}

}  // namespace echo::surface
