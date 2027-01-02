#pragma once

#include "core/types.hpp"
#include "physics/microphysics/p3.hpp"

namespace echo::surface {

// Decoupled stable-BL Monin-Obukhov stability caps and minimum wind-speed floor:
// - Momentum cap (zeta_m <= 2.8): restores nocturnal LLJ decoupling & Ekman backing
// - Heat/moisture cap (zeta_h <= 1.3): operational short-tail cap preserving nocturnal T2m skill
// - Wind-speed floor (0.25 m^2/s^2 -> 0.50 m/s): allows calm SBL momentum decoupling
//   while Beljaars (1995) 1.2 * w_* handles unstable free-convection gustiness
ECHO_INLINE constexpr Real stable_zeta_m_cap() { return Real(2.8); }
ECHO_INLINE constexpr Real stable_zeta_h_cap() { return Real(1.3); }
ECHO_INLINE constexpr Real min_wspd_sq()       { return Real(0.25); }

// Integrated Monin-Obukhov stability functions psi_m(zeta) and psi_h(zeta):
// - Unstable (zeta < 0): Businger-Dyer / Paulson blended to free-convection limit
// - Stable   (zeta >= 0): Beljaars & Holtslag (1991, JAM 30, 327-336; ECMWF IFS / WRF MYNN),
//   with decoupled momentum (zeta_m <= 2.8) vs heat/moisture (zeta_h <= 1.3) caps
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
        // Restored momentum stability cap z <= 2.8 decouples nocturnal LLJ without turbulent shutdown
        constexpr Real b_bh      = Real(2.0 / 3.0);
        constexpr Real c_over_d  = Real(5.0 / 0.35);
        constexpr Real bc_over_d = b_bh * c_over_d;
        Real z  = Kokkos::min(stable_zeta_m_cap(), zeta);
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
        // Operational short-tail heat/moisture cap z <= 1.3 preserves nocturnal T2m skill & prevents cold runaway
        constexpr Real b_bh      = Real(2.0 / 3.0);
        constexpr Real c_over_d  = Real(5.0 / 0.35);
        constexpr Real bc_over_d = b_bh * c_over_d;
        Real z  = Kokkos::min(stable_zeta_h_cap(), zeta);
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

struct UsdaHydProps {
    Real b_ch;   // Clapp-Hornberger (1978) retention exponent [-]
    Real k_sat;  // Saturated hydraulic conductivity [m s^-1]
};

// Cosby (1984) / Noah-MP USDA 12-class soil hydraulic LUT (1=Sand .. 12=Clay).
ECHO_INLINE UsdaHydProps usda_hyd_props(int st) {
    switch (st) {
        case 1:  return {Real(2.79),  Real(1.76e-4)}; // Sand
        case 2:  return {Real(4.26),  Real(1.56e-4)}; // Loamy sand
        case 3:  return {Real(4.74),  Real(3.47e-5)}; // Sandy loam
        case 4:  return {Real(5.33),  Real(7.20e-6)}; // Silt loam
        case 5:  return {Real(5.33),  Real(7.20e-6)}; // Silt
        case 6:  return {Real(5.25),  Real(3.38e-6)}; // Loam
        case 7:  return {Real(6.77),  Real(4.45e-6)}; // Sandy clay loam
        case 8:  return {Real(8.72),  Real(2.04e-6)}; // Silty clay loam
        case 9:  return {Real(8.17),  Real(2.45e-6)}; // Clay loam
        case 10: return {Real(10.73), Real(7.22e-6)}; // Sandy clay
        case 11: return {Real(10.39), Real(1.34e-6)}; // Silty clay
        case 12: return {Real(11.55), Real(9.74e-7)}; // Clay
        default: return {Real(5.33),  Real(7.20e-6)};
    }
}

// v5.4.4 P1-SKIN: C^1 smoothstep moisture gate on Se_fc = (q - theta_wilt) / (theta_fc - theta_wilt)
// over [0.15, 0.50]: identically 0.0 on arid desert soils (Se_fc <= 0.15) and 1.0 on moist soils
// (Se_fc >= 0.50), preserving 0-ULP desert parity while reducing moist daytime skin heat capacity.
ECHO_INLINE SolverReal soil_moist_skin_gate(SolverReal q_moist, const UsdaSoilProps& sp) {
    const SolverReal s_fc = (q_moist - static_cast<SolverReal>(sp.theta_wilt)) /
                            Kokkos::max(SolverReal(0.05), static_cast<SolverReal>(sp.theta_fc - sp.theta_wilt));
    const SolverReal u = Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                     (s_fc - SolverReal(0.15)) / SolverReal(0.35)));
    return u * u * (SolverReal(3.0) - SolverReal(2.0) * u);
}

struct SoilHydFlux {
    SolverReal runoff_mm;  // Surface saturation-excess + exfiltration runoff [mm]
    SolverReal drain_mm;   // Bottom-layer gravitational drainage [mm]
    SolverReal evap_mm;    // Actual soil evaporation + transpiration extracted [mm]
};

// v5.4.4 P0: 4-layer Clapp-Hornberger gravitational soil drainage + smooth saturation-excess runoff
// above retention threshold q_ret = 0.82 * theta_fc (exact 0-ULP below q_ret; handles both 2-layer
// and 4-layer active soil moisture states with machine-exact water-mass conservation, 0 B extra VRAM).
template <typename SurfaceColumnAccessor>
ECHO_INLINE SoilHydFlux update_soil_moisture_hydrology(SurfaceColumnAccessor& col,
                                                       const UsdaSoilProps& sp,
                                                       int soil_cls,
                                                       Real gvf_val,
                                                       Real dt_r,
                                                       Real infil_raw_mm,
                                                       Real evap_soil_mm) {
    const UsdaHydProps hp = usda_hyd_props(soil_cls);
    const SolverReal dz_h[4] = {SolverReal(100.0), SolverReal(300.0), SolverReal(600.0), SolverReal(1000.0)};
    const Real q2_raw = col.q_soil(2);
    const Real q3_raw = col.q_soil(3);
    const bool has_deep = Kokkos::isfinite(q2_raw) && q2_raw > Real(0.0) &&
                          Kokkos::isfinite(q3_raw) && q3_raw > Real(0.0);
    const int n_hl = has_deep ? 4 : 2;
    SolverReal qh[4] = {
        static_cast<SolverReal>(col.q_soil(0)),
        static_cast<SolverReal>(col.q_soil(1)),
        has_deep ? static_cast<SolverReal>(q2_raw) : SolverReal(0.0),
        has_deep ? static_cast<SolverReal>(q3_raw) : SolverReal(0.0)
    };
    const SolverReal q_wilt = static_cast<SolverReal>(sp.theta_wilt);
    const SolverReal q_fc   = static_cast<SolverReal>(sp.theta_fc);
    const SolverReal q_sat  = static_cast<SolverReal>(sp.theta_sat);
    const SolverReal q_ret  = SolverReal(0.82) * q_fc;
    SolverReal qlo[4] = {SolverReal(0.0), SolverReal(0.0), SolverReal(0.0), SolverReal(0.0)};
    for (int l = 0; l < n_hl; ++l) qlo[l] = Kokkos::min(qh[l], q_wilt);

    const SolverReal dt_s = static_cast<SolverReal>(dt_r);
    const SolverReal g_et = (gvf_val >= Real(0.0))
                                ? static_cast<SolverReal>(Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val)))
                                : SolverReal(0.5);

    const SolverReal inf_in = Kokkos::max(SolverReal(0.0), static_cast<SolverReal>(infil_raw_mm));
    SolverReal inf_eff = inf_in;
    SolverReal runoff_mm = SolverReal(0.0);
    if (inf_eff > SolverReal(0.0)) {
        if (qh[0] > q_ret) {
            const SolverReal s_ex = Kokkos::max(
                SolverReal(0.0),
                Kokkos::min(SolverReal(1.0), (qh[0] - q_ret) / Kokkos::max(SolverReal(0.04), q_fc - q_ret)));
            const SolverReal f_run = Kokkos::min(
                SolverReal(0.85),
                SolverReal(0.65) * s_ex +
                    SolverReal(0.20) * Kokkos::max(SolverReal(0.0), (qh[0] - q_fc) / Kokkos::max(SolverReal(0.04), q_sat - q_fc)));
            inf_eff *= (SolverReal(1.0) - f_run);
        }
        const SolverReal cap0 = Kokkos::max(SolverReal(0.0), (q_sat - qh[0]) * dz_h[0]);
        inf_eff = Kokkos::min(inf_eff, cap0);
        runoff_mm = inf_in - inf_eff;
        qh[0] += inf_eff / dz_h[0];
    }

    const SolverReal ev_tot = Kokkos::max(SolverReal(0.0), static_cast<SolverReal>(evap_soil_mm));
    const SolverReal ev0 = Kokkos::min((SolverReal(1.0) - g_et) * ev_tot,
                                       Kokkos::max(SolverReal(0.0), (qh[0] - qlo[0]) * dz_h[0]));
    const SolverReal ev1 = Kokkos::min(g_et * ev_tot,
                                       Kokkos::max(SolverReal(0.0), (qh[1] - qlo[1]) * dz_h[1]));
    qh[0] -= ev0 / dz_h[0];
    qh[1] -= ev1 / dz_h[1];

    SolverReal drain_mm = SolverReal(0.0);
    if (dt_s > SolverReal(0.0)) {
        const SolverReal exp_k = SolverReal(2.0) * static_cast<SolverReal>(hp.b_ch) + SolverReal(3.0);
        SolverReal fdn[4] = {SolverReal(0.0), SolverReal(0.0), SolverReal(0.0), SolverReal(0.0)};
        for (int l = 0; l < n_hl; ++l) {
            if (qh[l] > q_ret) {
                const SolverReal sr = Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0), qh[l] / q_sat));
                const SolverReal f_gate = Kokkos::min(SolverReal(1.0),
                                                      (qh[l] - q_ret) / Kokkos::max(SolverReal(0.02), q_fc - q_ret));
                const SolverReal ku = static_cast<SolverReal>(hp.k_sat) * Kokkos::pow(sr, exp_k) * Kokkos::sqrt(f_gate);
                const SolverReal q_over_fc = Kokkos::max(SolverReal(0.0), qh[l] - q_fc);
                const SolverReal tau_fc = SolverReal(4.0) * SolverReal(3600.0) * (SolverReal(1.0) + SolverReal(l));
                const SolverReal f_grav_min = q_over_fc * dz_h[l] * Kokkos::min(SolverReal(0.5), dt_s / tau_fc);
                const SolverReal max_av = Kokkos::max(SolverReal(0.0), (qh[l] - q_ret) * dz_h[l]) * SolverReal(0.5);
                fdn[l] = Kokkos::min(max_av, Kokkos::max(ku * SolverReal(1000.0) * dt_s, f_grav_min));
            }
        }
        const SolverReal dq_d = Kokkos::min(SolverReal(0.25), dt_s / SolverReal(86400.0)) * (qh[0] - qh[1]);
        fdn[0] += dq_d * dz_h[0];
        drain_mm = fdn[n_hl - 1];
        for (int l = 0; l < n_hl; ++l) {
            const SolverReal f_in = (l == 0) ? SolverReal(0.0) : fdn[l - 1];
            qh[l] += (f_in - fdn[l]) / dz_h[l];
        }
        for (int l = n_hl - 1; l >= 0; --l) {
            if (qh[l] > q_sat) {
                const SolverReal ex = (qh[l] - q_sat) * dz_h[l];
                qh[l] = q_sat;
                if (l > 0) {
                    qh[l - 1] += ex / dz_h[l - 1];
                } else {
                    runoff_mm += ex;
                }
            }
        }
    }

    for (int l = 0; l < n_hl; ++l) {
        col.q_soil(l) = static_cast<Real>(Kokkos::max(qlo[l], Kokkos::min(q_sat, qh[l])));
    }
    return SoilHydFlux{runoff_mm, drain_mm, ev0 + ev1};
}

// External bare-soil frozen-topsoil liquid moisture gate in [0.35, 1.0] over [271.15, 273.65] K.
ECHO_INLINE Real bare_soil_liquid_frac(Real t_soil0_k) {
    const Real u_liq = Kokkos::max(
        Real(0.0), Kokkos::min(Real(1.0), (t_soil0_k - Real(271.15)) / Real(2.5)));
    return Real(0.35) + Real(0.65) * u_liq * u_liq * (Real(3.0) - Real(2.0) * u_liq);
}

// Sakaguchi & Zeng (2009, JGR 114, D01107) / Noah-MP OPT_RSF=1 topsoil vapor-diffusion
// resistance [s m^-1] with forest-litter shading d_eff = 0.10 * (1 - forest_val).
ECHO_INLINE Real bare_soil_vapor_resistance(Real qs0, const UsdaSoilProps& sp,
                                            const UsdaHydProps& hp, Real forest_val) {
    if (!Kokkos::isfinite(qs0) || qs0 <= Real(0.0) || sp.theta_sat <= Real(0.0)) {
        return Real(0.0);
    }
    const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), forest_val));
    const Real sr    = Kokkos::max(Real(0.01), Kokkos::min(Real(1.0), qs0 / sp.theta_sat));
    const Real dry   = Real(1.0) - sr;
    const Real dry2  = dry * dry;
    const Real dry5  = dry2 * dry2 * dry;
    constexpr Real inv_em1 = Real(1.0 / 1.71828182845904523536);
    const Real l_d   = Real(0.10) * (Real(1.0) - f_for) * (Kokkos::exp(dry5) - Real(1.0)) * inv_em1;
    const Real tr    = Real(0.5) * sp.theta_wilt;
    const Real pore  = Kokkos::max(Real(0.05), Real(1.0) - tr / sp.theta_sat);
    const Real dv    = Real(2.2e-5) * sp.theta_sat * sp.theta_sat *
                       Kokkos::pow(pore, Real(2.0) + Real(3.0) / Kokkos::max(Real(1.0), hp.b_ch));
    return Kokkos::max(Real(0.0), l_d / Kokkos::max(Real(1.0e-9), dv));
}

// Shared land evapotranspiration beta (used identically by step_surface_column & refresh_u10m_v10m_column).
// gvf_val < 0 (sentinel) reproduces legacy bit-identical Jarvis SW-gated beta; gvf_val in [0, 1]
// partitions bare-soil direct evaporation (1 - g) vs. SW-gated canopy transpiration (g).
ECHO_INLINE Real compute_land_beta_evap(Real soil_avail, Real qs0, bool has_qs0,
                                        Real sw_dn_stom, bool apply_sw_gate, Real f_snow,
                                        Real gvf_val, Real theta_wilt, Real theta_fc,
                                        Real t_gnd_k = Real(288.0),
                                        Real theta_sat = Real(0.0),
                                        Real t_soil0_k = Real(288.0)) {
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
        // Effective field capacity lifts coarse sands (st=1..3) where theta_fc/theta_sat is low,
        // curbing arid bare-soil over-evaporation while leaving medium/fine soils intact.
        const Real fc_eff = (theta_sat > Real(0.0))
                                ? Kokkos::max(theta_fc, Real(0.72) * theta_sat)
                                : theta_fc;
        const Real bare_wet = (has_qs0 && qs0 > Real(0.0))
                                  ? Kokkos::max(Real(0.0),
                                                Kokkos::min(Real(1.0),
                                                            (qs0 - theta_wilt) / Kokkos::max(Real(0.05), fc_eff - theta_wilt)))
                                  : Real(0.5);
        // Lee-Pielke (1992) bare-soil moisture curve f_lp = (0.5*(1 - cos(pi*bw)))^2 with
        // aridity-gated hydraulic floor (f_sa in [0,1] over soil_avail in [0.16, 0.24]) and
        // external bare-only frozen-topsoil liquid gate f_liq(t_soil0) over [271.15, 273.65] K.
        const Real s2_lp = Real(0.5) * (Real(1.0) - Kokkos::cos(static_cast<Real>(phys::pi_num) * bare_wet));
        const Real f_lp  = (has_qs0 && qs0 > Real(0.0))
                               ? Kokkos::max(Real(0.02), s2_lp * s2_lp)
                               : Real(0.5);
        const Real beta_ctrl = Kokkos::min(beta_day, f_lp);
        const Real f_warm_bare = Kokkos::max(
            Real(0.0), Kokkos::min(Real(1.0), (t_gnd_k - static_cast<Real>(phys::T0)) / Real(2.0)));
        const Real f_sa_bare = Kokkos::max(
            Real(0.0), Kokkos::min(Real(1.0), (soil_avail - Real(0.16)) / Real(0.08)));
        const Real beta_hyd = (has_qs0 && qs0 > Real(0.0))
                                  ? (f_warm_bare * f_sa_bare * Real(0.53) * f_lp)
                                  : Real(0.0);
        const Real f_liq = bare_soil_liquid_frac(t_soil0_k);
        Real beta_bare = Kokkos::max(Real(0.02), f_liq * Kokkos::max(beta_ctrl, beta_hyd));
        if (apply_sw_gate && sw_dn_stom < Real(25.0)) {
            // Smooth nocturnal soil-crust damping of bare-soil evaporation (dew qv1 > qs_s stays
            // at 100% potential since compute_most_tile uses min(qv1, qs_s) = qs_s).
            const Real f_day_b = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), sw_dn_stom / Real(25.0)));
            const Real b_n     = Kokkos::min(beta_bare, Real(0.06));
            beta_bare = b_n + f_day_b * (beta_bare - b_n);
        }
        beta_land = (Real(1.0) - g) * beta_bare + g * beta_veg;
    }
    // v5.3.8 SEB-1a: Partial-snow sub-tile vapor consistency: melting 0 C snow patches
    // (0 < f_snow <= 0.5, t_gnd > 273.15 K) evaporate at esat_ice(273.15), never warm bare-soil esat_liquid(t_gnd).
    Real beta_sn = Real(1.0);
    if (f_snow > Real(0.0) && f_snow <= Real(0.5) && t_gnd_k > static_cast<Real>(phys::T0)) {
        const Real es_i0 = microphysics::esat_ice(static_cast<Real>(phys::T0));
        const Real es_lg = Kokkos::max(es_i0, microphysics::esat_liquid(t_gnd_k));
        beta_sn = es_i0 / es_lg;
    }
    return (Real(1.0) - f_snow) * beta_land + f_snow * beta_sn;
}

// Soil-moisture stomatal conductance factor in [0.05, 1.0] for 2-source canopy transpiration:
// curbs spurious evaporative cooling in arid/sub-wilting soils (q_soil < theta_wilt) while
// preserving full midday transpiration over moist/mid vegetated soils.
ECHO_INLINE Real canopy_stomatal_moisture_factor(Real qs0, bool has_qs0,
                                                 Real theta_wilt, Real theta_fc) {
    if (!has_qs0 || qs0 <= Real(0.0)) return Real(1.0);
    const Real q_span  = Kokkos::max(Real(0.05), theta_fc - theta_wilt);
    const Real q_lo    = Real(0.80) * theta_wilt;
    const Real q_hi    = theta_wilt + Real(0.40) * q_span;
    const Real sm_norm = (qs0 - q_lo) / Kokkos::max(Real(0.05), q_hi - q_lo);
    return Kokkos::max(Real(0.05), Kokkos::min(Real(1.0), sm_norm));
}

// USDA soil thermal conductivity [W m^-1 K^-1]: decouples moist frozen-soil ice conductivity
// boost from dry cold bare soil (f_wet = 0 when q_moist <= theta_wilt) while flooring residual
// grain-contact saturation so k_soil never collapses over winter or dry land.
ECHO_INLINE SolverReal usda_soil_thermal_k(SolverReal q_moist, Real t_soil0_k,
                                           const UsdaSoilProps& sp) {
    const SolverReal se = Kokkos::max(
        SolverReal(0.0),
        Kokkos::min(SolverReal(1.0),
                    (q_moist - static_cast<SolverReal>(sp.theta_wilt)) /
                        Kokkos::max(SolverReal(0.05), static_cast<SolverReal>(sp.theta_sat - sp.theta_wilt))));
    const SolverReal f_wet = Kokkos::max(
        SolverReal(0.0),
        Kokkos::min(SolverReal(1.0),
                    (q_moist - static_cast<SolverReal>(sp.theta_wilt)) /
                        Kokkos::max(SolverReal(0.05), static_cast<SolverReal>(sp.theta_fc - sp.theta_wilt))));
    const SolverReal f_cold = f_wet * Kokkos::max(
        SolverReal(0.0),
        Kokkos::min(SolverReal(1.0), (SolverReal(275.0) - static_cast<SolverReal>(t_soil0_k)) / SolverReal(4.0)));
    const SolverReal se_floor = SolverReal(0.18) + f_cold * (SolverReal(0.45) - SolverReal(0.18));
    const SolverReal se_eff   = Kokkos::max(se, se_floor);
    return static_cast<SolverReal>(sp.k_dry) +
           static_cast<SolverReal>(sp.k_sat - sp.k_dry) * Kokkos::sqrt(se_eff);
}

// v5.4.3 F3: Full-cover SWE threshold [mm] and synced minimum SWE [mm] to activate the 2-layer
// prognostic snowpack (established snowpack, f_snow >= 0.48 -> 0.48 * 40.0 = 19.2 mm) so thin
// partial snow cover (< 19.2 mm) never collapses ground heat capacity or clamps bare soil.
ECHO_INLINE constexpr Real snow_full_cover_swe() { return Real(40.0); }
ECHO_INLINE constexpr Real snow_2layer_min_swe() { return Real(19.2); }

// ============================================================================
// W3.1 / W3.4 Physical Helpers (Snowpack, 2-Source Canopy, Urban, FLake-lite)
// ============================================================================

// Prognostic snow broadband albedo decaying from 0.82 (fresh) -> 0.55 (aged) with tau = 4 days (IFS/CLASS).
ECHO_INLINE Real snow_albedo_from_age(Real age_days) {
    const Real a = Kokkos::max(Real(0.0), age_days);
    return Real(0.55) + Real(0.27) * Kokkos::exp(-a / Real(4.0));
}

// Snow effective thermal conductivity [W m^-1 K^-1] (Jordan 1991 / Sturm 1997 / ISBA-ES)
// spanning 0.046 W/m/K (fresh 100 kg/m^3) -> 0.527 W/m/K (aged 450 kg/m^3).
ECHO_INLINE SolverReal snow_thermal_conductivity(SolverReal rho_snow) {
    const SolverReal r = Kokkos::max(SolverReal(80.0), Kokkos::min(SolverReal(450.0), rho_snow)) * SolverReal(1.0e-3);
    return SolverReal(0.021) + SolverReal(2.5) * r * r;
}

// Fresh snowfall density [kg m^-3] in [80, 120] as a function of air temperature (Hedstrom & Pomeroy 1998).
ECHO_INLINE Real fresh_snow_density(Real t_air_k) {
    const Real dt_c = Kokkos::max(Real(-30.0), Kokkos::min(Real(2.0), t_air_k - static_cast<Real>(phys::T0)));
    const Real rho_f = Real(67.9) + Real(51.3) * Kokkos::exp(dt_c / Real(2.6));
    return Kokkos::max(Real(80.0), Kokkos::min(Real(120.0), rho_f));
}

// Canonical 2-layer snowpack top-crust mass [mm = kg m^-2]: physical diurnal crust (<= 14 mm SWE,
// ~5.8 cm @ 240 kg/m^3 -> ~29.4 kJ/m^2/K, curbing nocturnal radiative runaway while conserving exact enthalpy).
ECHO_INLINE SolverReal snow_layer0_mass(SolverReal swe) {
    return Kokkos::min(SolverReal(0.40) * swe, SolverReal(14.0));
}

// Active 2-source canopy cover fraction in [0, 0.95] with boreal forest snow-masking and
// winter deciduous leaf-off decoupling:
// - Sentinel gvf < 0 AND forest_frac <= 0 returns exact 0.0 (preserving legacy single-source bit-identity).
// - When seasonal gvf >= 0 is low over deciduous forest (gvf < forest_frac), bare winter trunks/branches
//   intercept ~35% of the leaf-on crown (gvf + 0.35*(f_for - gvf)) while aerodynamic z0_veg keeps full forest_frac.
// - Herbaceous gvf is exponentially buried by snow depth (scale 0.12 m), while tall forest protrudes above snow.
ECHO_INLINE Real compute_canopy_cover(Real gvf_val, Real forest_frac_val, Real d_snow_m) {
    const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(0.95), forest_frac_val));
    if (gvf_val < Real(0.0) && f_for <= Real(1.0e-4)) return Real(0.0);
    const Real g_pos = (gvf_val > Real(0.0)) ? Kokkos::min(Real(0.95), gvf_val) : Real(0.0);
    const Real f_for_rad = (gvf_val >= Real(0.0) && g_pos < f_for)
                               ? (g_pos + Real(0.35) * (f_for - g_pos))
                               : f_for;
    const Real f_unburied = (d_snow_m > Real(0.0)) ? Kokkos::exp(-d_snow_m / Real(0.12)) : Real(1.0);
    return Kokkos::max(f_for_rad, g_pos * f_unburied);
}

// Cool-season stomatal temperature factor in [0, 1]: suppresses frozen foliage (< -4 C) cleanly
// while keeping cool above-freezing vegetation (0..+4 C) active (>= 0.45) for morning ET.
ECHO_INLINE Real canopy_stomatal_temp_factor(Real t_veg_k) {
    if (t_veg_k <= Real(273.15)) {
        return Real(0.45) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (t_veg_k - Real(269.15)) / Real(4.0)));
    }
    return Real(0.45) + Real(0.55) * Kokkos::min(Real(1.0), (t_veg_k - Real(273.15)) / Real(4.0));
}

// Shared 2-source canopy evapotranspiration beta (synced 1:1 between step_surface_column and
// refresh_u10m_v10m_column) with realistic Jarvis PAR opening and seasonal green-crown fraction.
ECHO_INLINE Real compute_canopy_beta_evap(Real soil_avail, Real qs0, bool has_qs0,
                                          Real sw_dn_stom, bool apply_sw_gate,
                                          Real t_veg_k, Real theta_wilt, Real theta_fc,
                                          Real f_snow = Real(0.0),
                                          Real gvf_val = Real(-1.0),
                                          Real forest_val = Real(0.0)) {
    (void)f_snow;
    const Real f_sm_stom = canopy_stomatal_moisture_factor(qs0, has_qs0, theta_wilt, theta_fc);
    const Real sw_can = (gvf_val < Real(0.0) && forest_val <= Real(1.0e-4))
                            ? (sw_dn_stom * Real(1.35))
                            : sw_dn_stom;
    const Real beta_sw = compute_land_beta_evap(
        soil_avail, qs0, has_qs0, sw_can, apply_sw_gate, Real(0.0),
        Real(-1.0), theta_wilt, theta_fc);
    const Real f_t_stom = canopy_stomatal_temp_factor(t_veg_k);
    // Seasonal green-crown fraction f_green (1.0 on crops/grasses & summer/evergreen forests;
    // reduces bare winter deciduous branch transpiration while preserving wet-bark & snow sublimation).
    Real f_green = Real(1.0);
    if (gvf_val >= Real(0.0) && forest_val > Real(1.0e-4)) {
        const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(0.95), forest_val));
        const Real g_pos = (gvf_val > Real(0.0)) ? Kokkos::min(Real(0.95), gvf_val) : Real(0.0);
        if (g_pos < f_for) {
            const Real f_for_rad = g_pos + Real(0.35) * (f_for - g_pos);
            f_green = Kokkos::max(Real(0.18), g_pos / Kokkos::max(Real(1.0e-4), f_for_rad));
        }
    }
    const Real beta_stom_raw = Real(0.02) + f_t_stom * f_sm_stom * Kokkos::max(Real(0.0), beta_sw - Real(0.02));
    const Real beta_stom     = (beta_stom_raw > Real(0.04))
                                   ? ((beta_stom_raw - Real(0.04)) * f_green + Real(0.04))
                                   : beta_stom_raw;
    return beta_stom;
}

// Frozen root-zone hydraulic shutdown factor in [0, 1] for warm sunlit canopy over snowpack
// (f_snow >= 0.5 && t_veg > T0): identically 0.0 when both topsoil (0-10 cm) and root-zone
// (10-40 cm) soil are frozen (<= T0 = 273.15 K), smoothly ramping to 1.0 over [273.15, 274.65] K
// so canopy transpiration over snow only draws from unfrozen root-zone water.
ECHO_INLINE Real canopy_snow_root_factor(Real t_soil0_k, Real t_soil1_k) {
    const Real t_root = Kokkos::max(t_soil0_k, t_soil1_k);
    const Real u = Kokkos::max(
        Real(0.0), Kokkos::min(Real(1.0), (t_root - static_cast<Real>(phys::T0)) / Real(1.5)));
    return u * u * (Real(3.0) - Real(2.0) * u);
}

// Physical Jarvis-Stewart / Monteith bulk canopy stomatal resistance r_c [s m^-1],
// applied in series with aerodynamic resistance r_a = 1 / (C_h * U) inside compute_most_tile:
//   beta_PM = r_a / (r_a + r_c) = 1 / (1 + C_h * U * r_c)
// on the dry canopy fraction (1 - beta_dew), leaving dew condensation (qv1 >= qs_sfc) and
// wet canopy (beta_dew) untouched. Combines a physical non-zero baseline minimum stomatal
// resistance (conifers vs herbaceous) modulated by Jarvis temperature and PAR factors with
// dry-air VPD closure below RH_open = 0.58. Returns 0.0 for legacy sentinel gvf_val < 0.
ECHO_INLINE Real canopy_stomatal_resistance(Real t_veg_k, Real t_air_k, Real qv1, Real p1,
                                            Real gvf_val, Real forest_val, Real f_can,
                                            bool is_ice_or_snow,
                                            Real sw_dn = Real(-1.0)) {
    if (gvf_val < Real(0.0) || f_can <= Real(1.0e-4)) return Real(0.0);
    const bool eff_ice = is_ice_or_snow && (t_air_k <= static_cast<Real>(phys::T0));
    const Real es_air  = eff_ice ? microphysics::esat_ice(t_air_k) : microphysics::esat_liquid(t_air_k);
    const Real eps_v   = static_cast<Real>(phys::eps_v);
    const Real e_air   = (qv1 > Real(0.0))
                             ? (p1 * qv1 / Kokkos::max(Real(1.0e-6), eps_v + (Real(1.0) - eps_v) * qv1))
                             : Real(0.0);
    const Real rh_air  = Kokkos::max(Real(0.05), Kokkos::min(Real(1.0), e_air / Kokkos::max(Real(1.0), es_air)));
    const Real d_rh    = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(0.58) - rh_air) / Real(0.35)));
    const Real s_dry   = d_rh * d_rh * (Real(3.0) - Real(2.0) * d_rh);

    const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(0.95), forest_val));
    const Real g_pos = Kokkos::max(Real(0.0), Kokkos::min(Real(0.95), gvf_val));
    const Real w_for = Kokkos::min(Real(1.0), f_for / Kokkos::max(Real(1.0e-4), f_can));
    const Real g_eff   = Kokkos::max(g_pos, f_for);
    const Real lai_eff = Kokkos::max(Real(0.45), Kokkos::min(Real(3.85), Real(0.45) + Real(3.4) * g_eff));
    const Real u_shrub = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(0.50) - g_pos) / Real(0.25)));
    const Real f_shrub = u_shrub * u_shrub * (Real(3.0) - Real(2.0) * u_shrub);
    const Real dt_opt  = Real(298.0) - t_veg_k;
    const Real f_t     = Kokkos::max(Real(0.35), Real(1.0) - Real(0.0012) * dt_opt * dt_opt);

    // Physical minimum stomatal resistance (lush crop/grass 25 s/m, sparse shrub 120 s/m,
    // forest 82 s/m) modulated by Jarvis PAR opening (R_gl = 80 W/m^2 herbaceous, 205 W/m^2
    // forest) so overcast winter conifers close stomata while bright clear-sky vegetation
    // remains responsive.
    const Real rs_herb_min = Real(25.0) + f_shrub * (Real(120.0) - Real(25.0));
    const Real rs_base     = rs_herb_min * (Real(1.0) - w_for) + Real(82.0) * w_for;
    Real f_par = Real(1.0);
    if (sw_dn >= Real(0.0)) {
        const Real r_gl = Real(80.0) * (Real(1.0) - w_for) + Real(205.0) * w_for;
        const Real sw_r = Kokkos::max(Real(0.0), sw_dn) / r_gl;
        const Real sw_p = sw_r * sw_r;
        f_par = (Real(0.05) + sw_p) / (Real(1.0) + sw_p);
    }
    const Real r_c_base = (rs_base / lai_eff) / (f_t * f_par);

    if (d_rh <= Real(0.0)) return r_c_base;

    const Real rs_herb = Real(50.0) + f_shrub * (Real(320.0) - Real(50.0));
    const Real rs_dry  = rs_herb * (Real(1.0) - w_for) + Real(750.0) * w_for;
    const Real vpd_kpa = Kokkos::max(Real(0.0), es_air - e_air) * Real(1.0e-3);
    const Real inv_fvpd = Real(1.0) + Real(0.80) * vpd_kpa;
    const Real r_c_dry = (rs_dry / lai_eff) * s_dry * inv_fvpd / f_t;
    return Kokkos::max(r_c_base, r_c_dry);
}

// v5.3.8 P3-SFC1: Phase-safe saturation vapor pressure enforcing liquid phase for T > T0 = 273.15 K
// (eliminates warm canopy-over-snow / partial-snow phantom frost and Jacobian mismatch).
ECHO_INLINE Real esat_phase(Real t_k, bool is_ice_or_snow) {
    const bool eff_ice = is_ice_or_snow && (t_k <= static_cast<Real>(phys::T0));
    return eff_ice ? microphysics::esat_ice(t_k) : microphysics::esat_liquid(t_k);
}

// v5.4.1: Aerodynamic snow roughness raised to 0.015 m (stopping +0.38..+0.69 m/s snow wind
// overshoot) while compute_land_z0h preserves v5.4.0's 0.005 m open-snow thermal z0h win.
ECHO_INLINE Real compute_z0_snow(Real z0_land_eff, Real forest_val, bool use_v5_z0sn) {
    const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), forest_val));
    return use_v5_z0sn
               ? Kokkos::max(Real(0.015), f_for * Real(0.70) * z0_land_eff)
               : Kokkos::max(Real(0.015), f_for * Real(0.55) * z0_land_eff);
}

// v5.4.1: Nocturnal-only valley sheltering factor on 10 m wind diagnostic u10_fac:
// strictly 1.0 in daytime CBL (hfx >= 0, preserving afternoon mountain wind win), smoothly
// ramping to 1 / sqrt(ctopo) in stable nocturnal boundary layers (hfx <= -8 W/m^2).
ECHO_INLINE Real nocturnal_ctopo_u10_shelter(Real ctopo, Real hfx) {
    if (ctopo <= Real(1.0001) || hfx >= Real(0.0)) return Real(1.0);
    const Real t_sbl = Kokkos::min(Real(1.0), (-hfx) / Real(8.0));
    const Real f_sbl = t_sbl * t_sbl * (Real(3.0) - Real(2.0) * t_sbl);
    const Real inv_sqrt_c = Real(1.0) / Kokkos::sqrt(ctopo);
    return Real(1.0) + f_sbl * (inv_sqrt_c - Real(1.0));
}

// v5.4.3 F4a: SBL-only ctopo surface-stress inflation factor:
// strictly 1.0 in daytime CBL (hfx >= 0, eliminating double-counted daytime mountain drag with
// TOFD/OGWD), smoothly ramping via C^1 Hermite to full ctopo in stable nocturnal SBL (hfx <= -8 W/m^2).
ECHO_INLINE Real nocturnal_ctopo_stress_factor(Real ctopo, Real hfx) {
    if (ctopo <= Real(1.0001) || hfx >= Real(0.0)) return Real(1.0);
    const Real t_sbl = Kokkos::min(Real(1.0), (-hfx) / Real(8.0));
    const Real f_sbl = t_sbl * t_sbl * (Real(3.0) - Real(2.0) * t_sbl);
    return Real(1.0) + f_sbl * (ctopo - Real(1.0));
}

// Briegleb et al. (1986) Fresnel direct-beam ocean surface albedo as a function of cos(SZA).
ECHO_INLINE Real ocean_albedo_direct(Real mu0) {
    const Real mc = Kokkos::max(Real(0.08), Kokkos::min(Real(1.0), mu0));
    const Real alb = Real(0.026) / (Kokkos::pow(mc, Real(1.7)) + Real(0.065)) +
                     Real(0.15) * (mc - Real(0.10)) * (mc - Real(0.50)) * (mc - Real(1.00));
    return Kokkos::max(Real(0.02), Kokkos::min(Real(0.45), alb));
}

// v5.3.8 NCH-R4: Unified broadband surface albedo & emissivity shared identically across
// radiation (CGridRadColumn, Ffsl3DRadColumnDev, rad_qdeim_project) and surface_column.hpp.
ECHO_INLINE Real compute_surface_albedo(Real f_land, Real f_ice, Real f_wat,
                                        Real alb_land_base, Real swe,
                                        Real snow_age_days = Real(-1.0),
                                        Real forest_frac = Real(0.0),
                                        Real urban_frac = Real(0.0),
                                        Real gvf_val = Real(-1.0),
                                        Real rho_snow = Real(240.0),
                                        Real mu0 = Real(-1.0)) {
    const Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_land));
    const Real fi = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_ice));
    const Real fw = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_wat));
    const Real alb_base = Kokkos::isfinite(alb_land_base)
                              ? Kokkos::max(Real(0.05), Kokkos::min(Real(0.90), alb_land_base))
                              : Real(0.18);
    const Real f_urb = Kokkos::isfinite(urban_frac)
                           ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_frac))
                           : Real(0.0);
    const bool use_urban = (f_urb > Real(1.0e-4));
    const Real swe_pos = Kokkos::max(Real(0.0), swe);
    const Real f_snow_raw = Kokkos::min(Real(1.0), swe_pos / snow_full_cover_swe());
    const Real f_snow = use_urban ? (f_snow_raw * (Real(1.0) - Real(0.5) * f_urb)) : f_snow_raw;

    const bool has_age = Kokkos::isfinite(snow_age_days) && (snow_age_days >= Real(0.0));
    const Real alb_sn_target = has_age ? snow_albedo_from_age(snow_age_days) : Real(0.55);

    const Real f_for = Kokkos::isfinite(forest_frac)
                           ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), forest_frac))
                           : Real(0.0);
    const Real rho_s = (Kokkos::isfinite(rho_snow) && rho_snow >= Real(50.0))
                           ? Kokkos::max(Real(80.0), Kokkos::min(Real(450.0), rho_snow))
                           : Real(240.0);
    const Real d_snow_m = (swe_pos > Real(0.0)) ? (swe_pos / rho_s) : Real(0.0);
    const Real f_can_raw = compute_canopy_cover(gvf_val, f_for, d_snow_m);
    const Real f_can = use_urban ? (f_can_raw * (Real(1.0) - f_urb)) : f_can_raw;

    Real alb_l = alb_base;
    if (f_can > Real(0.01) || use_urban || has_age) {
        const Real alb_gnd = use_urban
                                 ? ((Real(1.0) - f_urb) * ((Real(1.0) - f_snow) * alb_base + f_snow * alb_sn_target) +
                                    f_urb * Real(0.14))
                                 : ((Real(1.0) - f_snow) * alb_base + f_snow * alb_sn_target);
        if (f_can > Real(0.01)) {
            const Real w_for = Kokkos::min(Real(1.0), f_for / Kokkos::max(Real(1.0e-4), f_can));
            const Real alb_veg = (Real(0.14) + Real(0.04) * f_snow) * w_for + Real(0.20) * (Real(1.0) - w_for);
            alb_l = f_can * alb_veg + (Real(1.0) - f_can) * alb_gnd;
        } else {
            alb_l = alb_gnd;
        }
    } else {
        const Real w_bare   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(0.34) - alb_base) / Real(0.12)));
        const Real alb_snow = (Real(1.0) - f_snow) * alb_base + f_snow * Kokkos::max(alb_base, alb_sn_target);
        alb_l = alb_base + w_bare * (alb_snow - alb_base);
    }
    const Real alb_wat = (mu0 > Real(0.01))
                             ? (Real(0.78) * ocean_albedo_direct(mu0) + Real(0.22) * Real(0.06))
                             : Real(0.07);
    return fl * alb_l + fi * Real(0.65) + fw * alb_wat;
}

ECHO_INLINE Real compute_surface_emissivity(Real f_land, Real f_ice, Real f_wat,
                                            Real em_land_base, Real swe,
                                            Real urban_frac = Real(0.0)) {
    const Real fl = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_land));
    const Real fi = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_ice));
    const Real fw = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_wat));
    const Real f_urb = Kokkos::isfinite(urban_frac)
                           ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_frac))
                           : Real(0.0);
    const bool use_urban = (f_urb > Real(1.0e-4));
    const Real f_snow_raw = Kokkos::min(Real(1.0), Kokkos::max(Real(0.0), swe) / snow_full_cover_swe());
    const Real f_snow = use_urban ? (f_snow_raw * (Real(1.0) - Real(0.5) * f_urb)) : f_snow_raw;
    const Real f_snow_em = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
    const Real em_land_eff = em_land_base + f_snow_em * Kokkos::max(Real(0.0), Real(0.985) - em_land_base);
    return fl * em_land_eff + fi * Real(0.97) + fw * Real(0.985);
}

// Layer-1 0-ms compile-time C++20 seam contracts for production surface driver accessors
template <typename T>
concept ProductionSurfaceColumnAccessor = requires(T& c, const T& cc) {
    { cc.dz0() } -> std::convertible_to<Real>;
    { cc.albedo_land() } -> std::convertible_to<Real>;
    { cc.emiss_land() } -> std::convertible_to<Real>;
    { cc.sw_down() } -> std::convertible_to<Real>;
    { cc.lw_down() } -> std::convertible_to<Real>;
    { cc.ctopo_drag(Real(1.0), Real(1.0)) } -> std::convertible_to<Real>;
    c.t_snow0() = Real(0.0);
    c.t_veg() = Real(0.0);
    c.lake_h_ice() = Real(0.0);
};

template <typename T>
concept ProductionSurfaceRefreshAccessor = requires(T& c, const T& cc) {
    { cc.dz0() } -> std::convertible_to<Real>;
    { cc.sw_down() } -> std::convertible_to<Real>;
    { cc.ctopo_drag(Real(1.0), Real(1.0)) } -> std::convertible_to<Real>;
    { cc.lake_h_ice() } -> std::convertible_to<Real>;
    c.u10m() = Real(0.0);
    c.v10m() = Real(0.0);
    c.t2m() = Real(0.0);
    c.q2m() = Real(0.0);
};

// Decoupled land/snow thermal roughness input z0h_in (synced 1:1 between step_surface_column
// and refresh_u10m_v10m_column): curbs inflated mountain z0h over snowpack while leaving
// momentum z0_gnd 100% 0-ULP untouched and snow-free z0h_in 0-ULP identical.
ECHO_INLINE Real land_thermal_z0_in(Real z0_m, Real f_snow) {
    if (f_snow <= Real(0.0)) return Kokkos::min(Real(0.35), z0_m);
    return (Real(1.0) - f_snow) * Kokkos::min(Real(0.35), z0_m) + f_snow * Kokkos::min(Real(0.03), z0_m);
}

// Roughness-dependent thermal roughness z0h (Chen & Zhang 2009) with decoupled open-snow
// thermal cap (0.005 m) and urban bluff-body scaling (c_zil_urb = 0.13, z0h/z0m ~ 1e-3..1e-2).
ECHO_INLINE Real compute_land_z0h(Real z0_m, Real f_snow, Real ustar_aero,
                                  bool use_chen_zhang = true, Real forest_val = Real(0.0),
                                  Real urban_frac = Real(0.0)) {
    constexpr Real nu_air = Real(1.5e-5);
    const Real f_for = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), forest_val));
    Real z0_h_in = land_thermal_z0_in(z0_m, f_snow);
    if (f_snow > Real(0.0)) {
        const Real z0_sn_th_cap = Real(0.005) + f_for * (Real(0.03) - Real(0.005));
        z0_h_in = (Real(1.0) - f_snow) * Kokkos::min(Real(0.35), z0_m) +
                  f_snow * Kokkos::min(z0_sn_th_cap, z0_m);
    }
    const Real re_star = Kokkos::max(Real(0.0), ustar_aero * z0_h_in / nu_air);
    if (!use_chen_zhang) {
        const Real z0h_zil = z0_h_in * Kokkos::exp(-Real(0.4) * Real(0.1) * Kokkos::sqrt(re_star));
        return Kokkos::max(Real(1.0e-5), z0h_zil);
    }
    const Real h_can = z0_m / Real(0.07);
    const Real c_zil_nat = Kokkos::max(Real(0.05), Kokkos::min(Real(0.10), Kokkos::pow(Real(10.0), Real(-0.4) * h_can)));
    const Real f_sn_c    = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_snow));
    const Real fu_eff    = (Real(1.0) - f_sn_c) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_frac));
    const Real c_zil     = (Real(1.0) - fu_eff) * c_zil_nat + fu_eff * Real(0.13);
    const Real z0h_cz = z0_h_in * Kokkos::exp(-Real(0.4) * c_zil * Kokkos::sqrt(re_star));
    return Kokkos::max(Real(1.0e-5), Kokkos::min(z0_m, z0h_cz));
}

// Urban tile evaporation factor: moisture-aware infield baseline gated by impervious cover
// fraction (when urban_frac >= 0) and damped nocturnally (sw_dn < 25 W/m^2).
ECHO_INLINE Real compute_urban_beta_base(Real qs0, bool has_qs0, Real theta_wilt, Real theta_fc,
                                         Real urban_frac = Real(-1.0),
                                         Real sw_dn = Real(-1.0),
                                         bool apply_sw_gate = false) {
    Real beta_base = Real(0.06);
    if (has_qs0 && qs0 > Real(0.0)) {
        const Real bare_wet_u = Kokkos::max(
            Real(0.0),
            Kokkos::min(Real(1.0), (qs0 - theta_wilt) / Kokkos::max(Real(0.05), theta_fc - theta_wilt)));
        const Real w_moist = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (bare_wet_u - Real(0.20)) / Real(0.30)));
        beta_base = Real(0.06) + Real(0.09) * w_moist;
    }
    if (urban_frac >= Real(0.0)) {
        const Real fu    = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_frac));
        // Synced 1:1 with urban impervious runoff fraction f_imp = 0.80 * f_urb.
        const Real f_imp = Real(0.80) * fu;
        beta_base = Real(0.01) + (Real(1.0) - f_imp) * Kokkos::max(Real(0.0), beta_base - Real(0.01));
    }
    if (apply_sw_gate && sw_dn >= Real(0.0) && sw_dn < Real(25.0)) {
        const Real f_day_u = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), sw_dn / Real(25.0)));
        const Real b_night = Kokkos::min(beta_base, Real(0.01));
        beta_base = b_night + f_day_u * (beta_base - b_night);
    }
    return beta_base;
}

// v5.4.0: Prognostic dew/canopy wetness reservoir capacity [mm] (0.5 mm natural land, 0.2 mm urban).
ECHO_INLINE Real dew_reservoir_max_mm(Real f_urb) {
    const Real fu = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f_urb));
    return (Real(1.0) - fu) * Real(0.50) + fu * Real(0.20);
}

// v5.4.0: Beljaars (1995, QJRMS 121, 255-270) free-convection gustiness velocity 1.2 * w_*.
ECHO_INLINE Real beljaars_w_gust(Real thv1_s, Real dthv) {
    if (dthv >= Real(0.0)) return Real(0.0);
    constexpr Real g_r = static_cast<Real>(phys::g);
    return Real(1.2) * Kokkos::cbrt(Kokkos::max(Real(0.0), -g_r / thv1_s * dthv * Real(1000.0) * Real(0.002)));
}

// Single-layer urban canopy anthropogenic heat flux Q_f [W m^-2] (Sailor & Lu 2004 / WRF SLUCM):
// 6 W/m^2 warm city-scale baseline + winter space-heating boost below 285 K (capped 25 W/m^2), scaled by urban_frac.
// v5.4.3 F1b: Non-core suburban/airport tiles (fu <= 0.45) apply 0.6x Q_f scaling to prevent nocturnal
// Ts > T_dew dew suppression, smoothly ramping to 1.0x in dense downtown cores (fu >= 0.75).
ECHO_INLINE SolverReal compute_urban_qf(Real urban_frac, Real t_air_k) {
    const Real fu = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), urban_frac));
    if (fu <= Real(1.0e-4)) return SolverReal(0.0);
    const SolverReal heat_boost = SolverReal(0.4) * Kokkos::max(SolverReal(0.0), SolverReal(285.0) - static_cast<SolverReal>(t_air_k));
    const SolverReal qf_dense   = Kokkos::min(SolverReal(25.0), SolverReal(6.0) + heat_boost);
    const SolverReal t_core = Kokkos::max(
        SolverReal(0.0),
        Kokkos::min(SolverReal(1.0), (static_cast<SolverReal>(fu) - SolverReal(0.45)) / SolverReal(0.30)));
    const SolverReal s_core   = t_core * t_core * (SolverReal(3.0) - SolverReal(2.0) * t_core);
    const SolverReal qf_scale = SolverReal(0.60) + SolverReal(0.40) * s_core;
    return static_cast<SolverReal>(fu) * qf_dense * qf_scale;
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
    Real cd_wspd;  // Momentum exchange velocity Cd * wspd [m s^-1]
    Real beta_eff; // Effective moisture availability after topsoil vapor-diffusion resistance
};

// Solve MOST surface exchange for a single homogeneous surface tile (water, ice, or land).
// When dt_over_dz > 0, applies exact Backward-Euler implicit-exchange relaxation
// 1 / (1 + dt * C_h * U / dz0) so strong mountain/hurricane winds on thin k=0 cells
// can never trigger explicit 2*dt thermal oscillations or drive T_1 <= 0!
// Optional Sakaguchi-Zeng topsoil vapor-diffusion resistance (r_soil_bare > 0) caps only
// bare-soil evaporation (qv1 < qs_sfc; dew untouched) on fraction f_bare_res.
ECHO_INLINE TileFlux compute_most_tile(Real z1, Real u1_spd, Real th1, Real thv1, Real qv1,
                                       Real rho1, Real p1, Real pi1,
                                       Real t_sfc, Real z0m, Real z0h,
                                       Real beta_evap, bool is_ice_or_snow,
                                       Real dt_over_dz = Real(0.0),
                                       Real r_soil_bare = Real(0.0),
                                       Real f_bare_res = Real(0.0),
                                       Real f_liq_bare = Real(1.0),
                                       Real beta_bare_ref = Real(-1.0)) {
    constexpr Real kappa = Real(0.4);
    constexpr Real cp_r  = static_cast<Real>(phys::cp);
    constexpr Real g_r   = static_cast<Real>(phys::g);

    Real th1_s   = Kokkos::max(Real(140.0), th1);
    Real thv1_s  = Kokkos::max(Real(140.0), thv1);
    Real z1_safe = Kokkos::max(Real(5.0), z1);
    const bool eff_ice = is_ice_or_snow && (t_sfc <= static_cast<Real>(phys::T0));
    Real es_sfc  = esat_phase(t_sfc, is_ice_or_snow);
    Real qs_sfc  = microphysics::qsat_from_es(es_sfc, p1);
    Real q_sfc   = beta_evap * qs_sfc + (Real(1.0) - beta_evap) * Kokkos::min(qv1, qs_sfc);
    // Hydrostatic Exner pressure at the surface (z = 0) from level 1 (z = z1_safe)
    Real pi_sfc  = pi1 + (g_r / (cp_r * Kokkos::max(Real(150.0), thv1_s))) * z1_safe;
    Real th_sfc  = t_sfc / pi_sfc;
    Real thv_sfc = th_sfc * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * q_sfc);

    // Beljaars (1995) free-convection gustiness velocity 1.2 * w_* prevents zero-flux collapse in light winds
    Real dthv = thv1_s - thv_sfc;
    Real w_gust = beljaars_w_gust(thv1_s, dthv);
    Real wspd = Kokkos::sqrt(u1_spd * u1_spd + w_gust * w_gust + min_wspd_sq());

    Real z0m_c = Kokkos::max(Real(1.0e-4), Kokkos::min(Real(0.25) * z1_safe, z0m));
    Real z0h_c = Kokkos::max(Real(1.0e-6), Kokkos::min(z0m_c, z0h));

    // Bulk Richardson number Rib
    Real rib = (g_r * z1_safe / thv1_s) * dthv / (wspd * wspd);
    rib = Kokkos::max(Real(-10.0), Kokkos::min(Real(1.2), rib));

    Real ln_zm = Kokkos::log(z1_safe / z0m_c);
    Real ln_zh = Kokkos::log(z1_safe / z0h_c);

    // Damped fixed-point iterations for stability parameter zeta = z1 / L
    // Momentum uses restored cap (<= 2.8) while heat/moisture retains short-tail cap (<= 1.3).
    constexpr Real zeta_m_cap = stable_zeta_m_cap();
    constexpr Real zeta_h_cap = stable_zeta_h_cap();
    Real zeta = (rib < Real(0.0))
                    ? Kokkos::max(Real(-5.0), rib * ln_zm)
                    : Kokkos::min(zeta_m_cap, rib * ln_zm / Kokkos::max(Real(0.1), Real(1.0) - Real(4.5) * Kokkos::min(Real(0.20), rib)));

    Real fm = ln_zm;
    Real fh = ln_zh;
    for (int it = 0; it < 6; ++it) {
        Real zeta_h = Kokkos::min(zeta_h_cap, zeta);
        Real psim1 = psi_m(zeta);
        Real psih1 = psi_h(zeta_h);
        Real psim0 = psi_m(zeta * (z0m_c / z1_safe));
        Real psih0 = psi_h(zeta_h * (z0h_c / z1_safe));
        fm = Kokkos::max(Real(1.5), ln_zm - psim1 + psim0);
        fh = Kokkos::max(Real(1.5), ln_zh - psih1 + psih0);
        Real zeta_new = Kokkos::max(Real(-10.0), Kokkos::min(zeta_m_cap, rib * (fm * fm) / fh));
        zeta = (rib > Real(0.0)) ? (Real(0.35) * zeta + Real(0.65) * zeta_new) : zeta_new;
    }
    Real zeta_h = Kokkos::min(zeta_h_cap, zeta);
    fm = Kokkos::max(Real(1.5), ln_zm - psi_m(zeta) + psi_m(zeta * (z0m_c / z1_safe)));
    fh = Kokkos::max(Real(1.5), ln_zh - psi_h(zeta_h) + psi_h(zeta_h * (z0h_c / z1_safe)));

    Real cd = (kappa * kappa) / (fm * fm);
    Real ch = (kappa * kappa) / (fm * fh);
    Real cd_wspd = cd * wspd;
    Real ustar = Kokkos::max(Real(0.02), Kokkos::sqrt(cd) * wspd);

    // Second-order C^inf high-CFL stability limiter: preserves physical MOST fluxes at normal
    // operational CFL (alpha <= 0.25 -> <7% vs 20% first-order damping over rough/forested land)
    // while strictly guaranteeing alpha * inv_imp = alpha*(alpha+0.5)/(alpha^2+alpha+0.5) < 1
    // for arbitrary hurricane winds on thin k=0 cells!
    const Real alpha_sfc = Kokkos::max(Real(0.0), ch * wspd * dt_over_dz);
    const Real inv_imp   = Real(1.0) / (Real(1.0) + (alpha_sfc * alpha_sfc) / (alpha_sfc + Real(0.5)));
    Real ch_eff  = ch * inv_imp;
    Real beta_eff_out = beta_evap;
    if (r_soil_bare > Real(0.0) && f_bare_res > Real(0.0) && qv1 < qs_sfc) {
        // Series aerodynamic + topsoil vapor-diffusion cap on bare-soil evaporation only (dew untouched)
        const Real b_diff = Kokkos::max(Real(0.02),
                                        f_liq_bare / (Real(1.0) + (ch * wspd) * r_soil_bare));
        const Real b_bare = (beta_bare_ref >= Real(0.0)) ? beta_bare_ref : beta_evap;
        const Real d_beta = f_bare_res * Kokkos::max(Real(0.0), b_bare - b_diff);
        if (d_beta > Real(0.0)) {
            beta_eff_out = Kokkos::max(Real(0.0), beta_evap - d_beta);
            q_sfc        = beta_eff_out * qs_sfc + (Real(1.0) - beta_eff_out) * qv1;
        }
    }
    Real latent  = eff_ice ? static_cast<Real>(phys::Ls) : static_cast<Real>(phys::Lv);
    Real hfx     = rho1 * cp_r * pi1 * ch_eff * wspd * (th_sfc - th1_s);
    Real lhfx    = rho1 * latent * ch_eff * wspd * (q_sfc - qv1);

    // Diagnose 2m T/q and 10m wind factor via MOST log-stability profile
    Real z2_eff = Kokkos::max(z0h_c * Real(2.0), Real(2.0));
    Real f2 = Kokkos::max(Real(0.5), Kokkos::log(z2_eff / z0h_c) - psi_h(zeta_h * (z2_eff / z1_safe)) + psi_h(zeta_h * (z0h_c / z1_safe)));
    Real frac_2m = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), f2 / fh));
    Real th2 = th_sfc + frac_2m * (th1_s - th_sfc);
    Real q2  = q_sfc + frac_2m * (qv1 - q_sfc);
    // Hydrostatic Exner adjustment from z1 (~30 m AGL) down to 2 m AGL (~+0.27 K adiabatic warming)
    Real pi_2m = pi1 + (g_r / (cp_r * Kokkos::max(Real(150.0), thv1_s))) * Kokkos::max(Real(0.0), z1_safe - Real(2.0));
    Real t2  = th2 * pi_2m;

    Real z10_eff = Kokkos::max(z0m_c * Real(2.0), Real(10.0));
    Real f10 = Kokkos::max(Real(0.5), Kokkos::log(z10_eff / z0m_c) - psi_m(zeta * (z10_eff / z1_safe)) + psi_m(zeta * (z0m_c / z1_safe)));
    Real u10_fac = Kokkos::max(Real(0.2), Kokkos::min(Real(1.2), f10 / fm));

    return TileFlux{hfx, lhfx, ustar, cd, ch_eff, t2, Kokkos::max(Real(0.0), q2), u10_fac, cd_wspd, beta_eff_out};
}

// Linearized turbulent (H + LE) surface feedback derivative [W m^-2 K^-1] (nvcc-clean helper).
ECHO_INLINE SolverReal compute_turb_feedback_deriv(
    SolverReal t_s, Real t_r, Real ch_v, Real beta_v, bool is_ice_s,
    Real z1, Real u1_spd, Real thv1, Real qv1, Real rho1, Real p1, Real pi1_v) {
    constexpr Real g_r = static_cast<Real>(phys::g);
    const SolverReal pi_sfc_l = static_cast<SolverReal>(pi1_v) +
                                (static_cast<SolverReal>(g_r) /
                                 (static_cast<SolverReal>(phys::cp) * Kokkos::max(SolverReal(150.0), static_cast<SolverReal>(thv1)))) *
                                static_cast<SolverReal>(Kokkos::max(Real(5.0), z1));
    const bool eff_ice_fb = is_ice_s && (t_r <= static_cast<Real>(phys::T0));
    const Real es_s = esat_phase(t_r, is_ice_s);
    const Real qs_s = microphysics::qsat_from_es(es_s, p1);
    const Real q_sfc_l = beta_v * qs_s + (Real(1.0) - beta_v) * Kokkos::min(qv1, qs_s);
    const SolverReal thv1_fb = Kokkos::max(SolverReal(140.0), static_cast<SolverReal>(thv1));
    const SolverReal thv_sfc_fb = (t_s / pi_sfc_l) *
                                  (SolverReal(1.0) + static_cast<SolverReal>(phys::rv_rd_m1) * static_cast<SolverReal>(q_sfc_l));
    const SolverReal dthv_fb = thv1_fb - thv_sfc_fb;
    const SolverReal w_gust_fb =
        (dthv_fb < SolverReal(0.0))
            ? (SolverReal(1.2) * Kokkos::cbrt(Kokkos::max(SolverReal(0.0),
                                       -static_cast<SolverReal>(g_r) / thv1_fb * dthv_fb * SolverReal(1000.0) * SolverReal(0.002))))
            : SolverReal(0.0);
    const SolverReal wspd_fb = Kokkos::sqrt(static_cast<SolverReal>(u1_spd * u1_spd) +
                                            w_gust_fb * w_gust_fb + static_cast<SolverReal>(min_wspd_sq()));
    const SolverReal g_exch = static_cast<SolverReal>(rho1 * ch_v) * wspd_fb;
    const SolverReal d_h = g_exch * static_cast<SolverReal>(phys::cp);
    const SolverReal lat_s = static_cast<SolverReal>(eff_ice_fb ? phys::Ls : phys::Lv);
    const SolverReal dqs_dt = static_cast<SolverReal>(qs_s) * lat_s /
                              (static_cast<SolverReal>(phys::Rv) * t_s * t_s);
    const SolverReal beta_le_fb = (qv1 > qs_s) ? SolverReal(1.0) : static_cast<SolverReal>(beta_v);
    return Kokkos::max(SolverReal(0.0), d_h + g_exch * beta_le_fb * lat_s * dqs_dt);
}

// ============================================================================
// FLake-lite 1D Lake Thermal Profile & Ice Column (Mironov 2008 / IFS / GEM)
// Active ONLY when lake_depth > 0.1 m; ocean tiles (lake_depth == 0) untouched.
// ============================================================================
struct LakeStepResult {
    TileFlux tf;
    Real ts_eff;
    Real em_eff;
};

ECHO_INLINE LakeStepResult flake_step_column(
    Real lake_depth_raw, Real sst_init, Real ice_frac_init,
    Real& lake_t_ml, Real& lake_h_ml, Real& lake_t_bot, Real& lake_h_ice, Real& t_ice_skin,
    Real z1, Real u1_spd, Real th1, Real thv1, Real qv1, Real rho1, Real p1, Real pi1_v,
    Real us_prev, Real sw_net_v, Real sw_down_v, bool has_sw_down,
    Real lw_dn_v, bool use_live_lw, Real r_net_cached,
    Real dt_r, Real dt_over_dz) {
    constexpr Real g_r        = static_cast<Real>(phys::g);
    constexpr Real t0_r       = static_cast<Real>(phys::T0);
    constexpr Real sigma_sb   = Real(5.670374419e-8);
    constexpr Real nu_air     = Real(1.5e-5);
    constexpr Real em_wat_v   = Real(0.985);
    constexpr Real em_ice_v   = Real(0.97);
    constexpr SolverReal t0_s = static_cast<SolverReal>(phys::T0);
    constexpr SolverReal t_md = SolverReal(277.13);  // Freshwater max-density temperature (3.98 C)
    constexpr SolverReal rho_w = SolverReal(1000.0);
    constexpr SolverReal c_w   = SolverReal(4184.0);
    constexpr SolverReal rho_cw = rho_w * c_w;
    constexpr SolverReal rho_ice_lf = SolverReal(917.0) * static_cast<SolverReal>(phys::Lf);

    const SolverReal D = Kokkos::max(SolverReal(0.5), Kokkos::min(SolverReal(400.0), static_cast<SolverReal>(lake_depth_raw)));
    const SolverReal h_min = Kokkos::min(D, SolverReal(4.0));
    const SolverReal h_ice_max = Kokkos::min(SolverReal(2.5), SolverReal(0.5) * D);

    // Lazy initialization per prognostic field when carrying sentinel values (< 200 K / <= 0).
    // Checking lake_h_ml & lake_t_bot independently ensures W5.3 GLSEA t_lake_ml stamping still
    // initializes physical mixed-layer depth (~12 m) and 4 C hypolimnion (never clamping to 4 m / 0 C!).
    const bool t_ml_uninit = (!Kokkos::isfinite(lake_t_ml) || lake_t_ml < Real(200.0));
    const bool lake_cold_start = t_ml_uninit || (!Kokkos::isfinite(lake_h_ml) || lake_h_ml <= Real(0.0));
    if (t_ml_uninit) {
        const Real t_init = Kokkos::isfinite(sst_init)
                                ? Kokkos::max(t0_r, Kokkos::min(Real(315.0), sst_init))
                                : t0_r;
        lake_t_ml = t_init;
    }
    const Real t_ml_ref = Kokkos::max(t0_r, Kokkos::min(Real(315.0), lake_t_ml));
    if (!Kokkos::isfinite(lake_h_ml) || lake_h_ml <= Real(0.0)) {
        lake_h_ml = static_cast<Real>(Kokkos::min(D, Kokkos::max(h_min, Kokkos::min(SolverReal(12.0), SolverReal(0.35) * D))));
    }
    if (!Kokkos::isfinite(lake_t_bot) || lake_t_bot < Real(200.0)) {
        const SolverReal t_s = static_cast<SolverReal>(t_ml_ref);
        const SolverReal dz_b = Kokkos::max(SolverReal(0.0), D - static_cast<SolverReal>(lake_h_ml));
        if (t_s > t_md) {
            lake_t_bot = static_cast<Real>(Kokkos::max(t_md, t_s - Kokkos::min(SolverReal(10.0), SolverReal(0.15) * dz_b)));
        } else {
            lake_t_bot = static_cast<Real>(Kokkos::min(t_md, t_s + Kokkos::min(SolverReal(3.0), SolverReal(0.05) * dz_b)));
        }
    }
    // v5.3.8 P7-SFC1: Preserve frozen lake ice thickness from ice_frac even when t_lake_ml was pre-stamped >= 273.15 K
    // with h_ice == 0.0 on cold start (lake_h_ml uninitialized), without re-freezing melted lakes during a forecast.
    if (!Kokkos::isfinite(lake_h_ice) || lake_h_ice < Real(0.0)) {
        lake_h_ice = (ice_frac_init > Real(0.02)) ? (Real(0.10) * Kokkos::min(Real(1.0), ice_frac_init)) : Real(0.0);
    } else if (lake_cold_start && lake_h_ice == Real(0.0) && ice_frac_init > Real(0.05)) {
        lake_h_ice = Real(0.10) * Kokkos::min(Real(1.0), ice_frac_init);
    }

    SolverReal t_ml  = Kokkos::max(t0_s, Kokkos::min(SolverReal(315.0), static_cast<SolverReal>(lake_t_ml)));
    SolverReal t_bot = Kokkos::max(t0_s, Kokkos::min(SolverReal(315.0), static_cast<SolverReal>(lake_t_bot)));
    SolverReal h_ml  = Kokkos::max(h_min, Kokkos::min(D, static_cast<SolverReal>(lake_h_ml)));
    SolverReal h_ice = Kokkos::isfinite(lake_h_ice)
                           ? Kokkos::max(SolverReal(0.0), Kokkos::min(h_ice_max, static_cast<SolverReal>(lake_h_ice)))
                           : SolverReal(0.0);

    const Real f_ice_l = static_cast<Real>(Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0), h_ice / SolverReal(0.10))));
    const Real f_wat_l = Real(1.0) - f_ice_l;

    // 1. Open-lake water sub-tile MOST exchange
    TileFlux tf_w{Real(0.0), Real(0.0), Real(0.05), Real(0.0), Real(0.0), static_cast<Real>(t_ml), qv1, Real(1.0), Real(0.0), Real(1.0)};
    SolverReal q_sfc_w = SolverReal(0.0);
    SolverReal g_fb_w  = SolverReal(0.0);
    if (f_wat_l > Real(1.0e-4)) {
        const Real z0_w = Kokkos::min(Real(2.85e-3),
                                      Kokkos::max(Real(1.5e-4),
                                                  Real(0.11) * nu_air / us_prev + Real(0.018) * us_prev * us_prev / g_r));
        const Real rr_w = Kokkos::max(Real(1.0e-3), z0_w * us_prev / nu_air);
        const Real z0h_w = Kokkos::max(Real(1.0e-6),
                                       Kokkos::min(Real(1.1e-4), Real(5.5e-5) * Kokkos::pow(rr_w, Real(-0.6))));
        const Real ts_w = static_cast<Real>(t_ml);
        tf_w = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                 ts_w, z0_w, z0h_w, Real(1.0), false, dt_over_dz);
        const Real sw_w = (has_sw_down && sw_down_v > Real(1.0)) ? (Real(0.93) * sw_down_v) : sw_net_v;
        SolverReal r_net_w = static_cast<SolverReal>(r_net_cached);
        if (use_live_lw) {
            const SolverReal t2 = t_ml * t_ml;
            r_net_w = static_cast<SolverReal>(sw_w) +
                      static_cast<SolverReal>(em_wat_v) * (static_cast<SolverReal>(lw_dn_v) - static_cast<SolverReal>(sigma_sb) * t2 * t2);
            g_fb_w += SolverReal(4.0) * static_cast<SolverReal>(em_wat_v) * static_cast<SolverReal>(sigma_sb) * t_ml * t_ml * t_ml;
        }
        q_sfc_w = r_net_w - static_cast<SolverReal>(tf_w.hfx) - static_cast<SolverReal>(tf_w.lhfx);
        const SolverReal wspd_w = Kokkos::sqrt(static_cast<SolverReal>(u1_spd * u1_spd) + static_cast<SolverReal>(min_wspd_sq()));
        const SolverReal g_ex_w = static_cast<SolverReal>(rho1 * tf_w.ch) * wspd_w;
        const Real qs_w = microphysics::qsat_from_es(microphysics::esat_liquid(ts_w), p1);
        const SolverReal lv_s = static_cast<SolverReal>(phys::Lv);
        g_fb_w += g_ex_w * (static_cast<SolverReal>(phys::cp) +
                            lv_s * static_cast<SolverReal>(qs_w) * lv_s / (static_cast<SolverReal>(phys::Rv) * t_ml * t_ml));
    }

    // 2. Lake-ice sub-tile MOST exchange
    Real ts_i = (Kokkos::isfinite(t_ice_skin) && t_ice_skin > Real(200.0) && t_ice_skin <= t0_r)
                    ? t_ice_skin
                    : Kokkos::min(t0_r, Kokkos::max(Real(210.0), th1 * pi1_v));
    Real ts_i_new = ts_i;
    TileFlux tf_i{Real(0.0), Real(0.0), Real(0.05), Real(0.0), Real(0.0), ts_i, qv1, Real(1.0), Real(0.0), Real(1.0)};
    SolverReal q_w_ice = SolverReal(0.0);
    SolverReal h_ice_next = h_ice;
    if (f_ice_l > Real(1.0e-4)) {
        tf_i = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                 ts_i, Real(0.003), Real(0.001), Real(1.0), true, dt_over_dz);
        if (dt_r > Real(0.0)) {
            const SolverReal dt_s = static_cast<SolverReal>(dt_r);
            const SolverReal tsi_s = static_cast<SolverReal>(ts_i);
            const Real sw_i = (has_sw_down && sw_down_v > Real(1.0)) ? (Real(0.35) * sw_down_v) : sw_net_v;
            SolverReal r_net_i = static_cast<SolverReal>(r_net_cached);
            SolverReal g_fb_i  = SolverReal(0.0);
            if (use_live_lw) {
                const SolverReal ti2 = tsi_s * tsi_s;
                r_net_i = static_cast<SolverReal>(sw_i) +
                          static_cast<SolverReal>(em_ice_v) * (static_cast<SolverReal>(lw_dn_v) - static_cast<SolverReal>(sigma_sb) * ti2 * ti2);
                g_fb_i += SolverReal(4.0) * static_cast<SolverReal>(em_ice_v) * static_cast<SolverReal>(sigma_sb) * tsi_s * tsi_s * tsi_s;
            }
            const SolverReal wspd_i = Kokkos::sqrt(static_cast<SolverReal>(u1_spd * u1_spd) + static_cast<SolverReal>(min_wspd_sq()));
            const SolverReal g_ex_i = static_cast<SolverReal>(rho1 * tf_i.ch) * wspd_i;
            const Real qs_i = microphysics::qsat_from_es(microphysics::esat_ice(ts_i), p1);
            const SolverReal ls_s = static_cast<SolverReal>(phys::Ls);
            g_fb_i += g_ex_i * (static_cast<SolverReal>(phys::cp) +
                                ls_s * static_cast<SolverReal>(qs_i) * ls_s / (static_cast<SolverReal>(phys::Rv) * tsi_s * tsi_s));

            // Implicit Backward-Euler lake ice skin solve with Stefan conductance k_ice / h_ice
            const SolverReal g_cond_i = SolverReal(2.2) / Kokkos::max(SolverReal(0.05), h_ice);
            const SolverReal c_ice_sk = SolverReal(1.0e5);
            const SolverReal rhs_i = tsi_s + dt_s * (r_net_i - static_cast<SolverReal>(tf_i.hfx) -
                                                     static_cast<SolverReal>(tf_i.lhfx) + g_fb_i * tsi_s +
                                                     g_cond_i * t0_s) / c_ice_sk;
            SolverReal tsi_cand = rhs_i / (SolverReal(1.0) + dt_s * (g_fb_i + g_cond_i) / c_ice_sk);
            SolverReal dh_melt_top = SolverReal(0.0);
            if (tsi_cand > t0_s) {
                dh_melt_top = static_cast<SolverReal>(f_ice_l) * c_ice_sk * (tsi_cand - t0_s) / rho_ice_lf;
                tsi_cand = t0_s;
            }
            tsi_cand = Kokkos::max(SolverReal(200.0), Kokkos::min(t0_s, tsi_cand));
            ts_i_new = static_cast<Real>(tsi_cand);

            // Stefan basal ice growth / melt
            const SolverReal q_cond_up = g_cond_i * (t0_s - tsi_cand);
            q_w_ice = SolverReal(15.0) * Kokkos::max(SolverReal(0.0), t_ml - t0_s);
            const SolverReal dh_basal = static_cast<SolverReal>(f_ice_l) * dt_s * (q_cond_up - q_w_ice) / rho_ice_lf;
            h_ice_next = h_ice + dh_basal - dh_melt_top;
        }
    }

    // 3. Prognostic mixed-layer depth h_ml, mixed-layer temp T_ml, bottom temp T_bot, and ice onset
    if (dt_r > Real(0.0)) {
        const SolverReal dt_s = static_cast<SolverReal>(dt_r);
        const SolverReal q_net_ml = static_cast<SolverReal>(f_wat_l) * q_sfc_w -
                                    static_cast<SolverReal>(f_ice_l) * q_w_ice;
        const SolverReal alpha_t = SolverReal(1.6509e-5) * (t_ml - t_md);
        const SolverReal b_s = (static_cast<SolverReal>(phys::g) * alpha_t / rho_cw) * q_net_ml;
        const SolverReal ustar_a = static_cast<SolverReal>(f_wat_l * tf_w.ustar + Real(0.1) * f_ice_l * tf_i.ustar);
        const SolverReal ustar_w = Kokkos::max(SolverReal(1.0e-4),
                                               Kokkos::sqrt(static_cast<SolverReal>(rho1) / rho_w) * ustar_a);

        // Conservative 2-layer thermocline depth evolution (exact heat content H = h_ml*T_ml + (D-h_ml)*T_bot!):
        // - Shoaling (b_s > 0 and h_eq < h_old): relaxes toward Monin-Obukhov/Ekman h_eq, detraining T_ml into hypolimnion.
        // - Deepening (convection or wind mixing): strictly buoyancy-limited Kitaigorodskii/Mironov entrainment rate.
        if (D > h_min + SolverReal(0.05) && f_wat_l > Real(0.1)) {
            const SolverReal h_old = h_ml;
            SolverReal h_new = h_old;
            const SolverReal inv_heq = (SolverReal(1.0e-4) / (SolverReal(0.5) * ustar_w)) +
                                       (SolverReal(0.4) * Kokkos::max(SolverReal(0.0), b_s) /
                                        Kokkos::max(SolverReal(1.0e-12), SolverReal(1.5) * ustar_w * ustar_w * ustar_w));
            const SolverReal h_eq = Kokkos::max(h_min, Kokkos::min(D, SolverReal(1.0) / Kokkos::max(SolverReal(1.0e-6), inv_heq)));
            if (b_s > SolverReal(0.0) && h_eq < h_old) {
                const SolverReal tau_h = Kokkos::max(SolverReal(3600.0), h_old / ustar_w);
                h_new = Kokkos::max(h_min, h_old - (dt_s / tau_h) * (h_old - h_eq));
                const SolverReal dh = h_old - h_new;
                if (dh > SolverReal(0.0)) {
                    t_bot = ((D - h_old) * t_bot + dh * t_ml) / Kokkos::max(SolverReal(1.0e-6), D - h_new);
                }
            } else if (b_s < SolverReal(0.0) || h_eq > h_old) {
                const SolverReal wstar_w = (b_s < SolverReal(0.0))
                                               ? Kokkos::cbrt(Kokkos::max(SolverReal(0.0), -b_s * h_old))
                                               : SolverReal(0.0);
                const SolverReal db = Kokkos::max(SolverReal(1.0e-4),
                                                  static_cast<SolverReal>(phys::g) * Kokkos::abs(alpha_t * (t_ml - t_bot)));
                const SolverReal dh_dt = Kokkos::min(SolverReal(0.003),
                                                     SolverReal(0.2) * (ustar_w * ustar_w * ustar_w + wstar_w * wstar_w * wstar_w) /
                                                         (h_old * db));
                const SolverReal h_cap = (b_s < SolverReal(0.0)) ? D : h_eq;
                h_new = Kokkos::min(h_cap, h_old + dt_s * dh_dt);
                const SolverReal dh = h_new - h_old;
                if (dh > SolverReal(0.0)) {
                    t_ml = (h_old * t_ml + dh * t_bot) / h_new;
                    if (h_new >= D - SolverReal(1.0e-3)) {
                        h_new = D;
                        t_bot = t_ml;
                    }
                }
            }
            h_ml = h_new;
        }

        // Exact 2x2 implicit conservative (T_ml, T_bot) heat-budget solve in delta form
        // (eliminates FP32 rounding drift under cuda-lean ECHO_USE_FP64_SOLVER=OFF!)
        const SolverReal c_ml  = rho_cw * h_ml;
        const SolverReal c_bot = rho_cw * Kokkos::max(SolverReal(0.5), D - h_ml);
        const SolverReal g_th  = (D > h_ml + SolverReal(0.05))
                                     ? (rho_cw * SolverReal(2.5e-5) / Kokkos::max(SolverReal(0.5), SolverReal(0.5) * D))
                                     : SolverReal(0.0);
        const SolverReal g_fb_eff = static_cast<SolverReal>(f_wat_l) * g_fb_w;
        const SolverReal b0 = SolverReal(1.0) + dt_s * (g_th + g_fb_eff) / c_ml;
        const SolverReal c0 = -dt_s * g_th / c_ml;
        const SolverReal a1 = -dt_s * g_th / c_bot;
        const SolverReal b1 = SolverReal(1.0) + dt_s * g_th / c_bot;
        const SolverReal r0 = dt_s * (q_net_ml + g_th * (t_bot - t_ml)) / c_ml;
        const SolverReal r1 = dt_s * (g_th * (t_ml - t_bot)) / c_bot;
        const SolverReal det = b0 * b1 - a1 * c0;
        SolverReal t_ml_new  = t_ml  + (b1 * r0 - c0 * r1) / det;
        SolverReal t_bot_new = t_bot + (b0 * r1 - a1 * r0) / det;
        if (D <= h_ml + SolverReal(0.05)) t_bot_new = t_ml_new;

        // Ice onset when mixed layer cools below freezing point T0 = 273.15 K
        if (t_ml_new < t0_s) {
            const SolverReal e_freeze = c_ml * (t0_s - t_ml_new);
            h_ice_next += e_freeze / rho_ice_lf;
            t_ml_new = t0_s;
        }
        // Complete ice melt returns excess energy to mixed layer
        if (h_ice_next < SolverReal(0.0)) {
            const SolverReal e_excess = (-h_ice_next) * rho_ice_lf;
            t_ml_new += e_excess / c_ml;
            h_ice_next = SolverReal(0.0);
        }

        h_ice = Kokkos::max(SolverReal(0.0), Kokkos::min(h_ice_max, h_ice_next));
        t_ml  = Kokkos::max(t0_s, Kokkos::min(SolverReal(315.0), t_ml_new));
        t_bot = Kokkos::max(t0_s, Kokkos::min(SolverReal(315.0), t_bot_new));
        if (h_ice > SolverReal(1.0e-4) && f_ice_l <= Real(1.0e-4)) {
            ts_i_new = t0_r;  // Clean initial ice skin temperature on ice onset
        }
    }

    lake_t_ml  = static_cast<Real>(t_ml);
    lake_h_ml  = static_cast<Real>(h_ml);
    lake_t_bot = static_cast<Real>(t_bot);
    lake_h_ice = static_cast<Real>(h_ice);
    t_ice_skin = ts_i_new;

    TileFlux tf_out;
    tf_out.hfx     = f_wat_l * tf_w.hfx     + f_ice_l * tf_i.hfx;
    tf_out.lhfx    = f_wat_l * tf_w.lhfx    + f_ice_l * tf_i.lhfx;
    tf_out.ustar   = f_wat_l * tf_w.ustar   + f_ice_l * tf_i.ustar;
    tf_out.cd      = f_wat_l * tf_w.cd      + f_ice_l * tf_i.cd;
    tf_out.ch      = f_wat_l * tf_w.ch      + f_ice_l * tf_i.ch;
    tf_out.t2      = f_wat_l * tf_w.t2      + f_ice_l * tf_i.t2;
    tf_out.q2      = f_wat_l * tf_w.q2      + f_ice_l * tf_i.q2;
    tf_out.u10_fac  = f_wat_l * tf_w.u10_fac  + f_ice_l * tf_i.u10_fac;
    tf_out.cd_wspd  = f_wat_l * tf_w.cd_wspd  + f_ice_l * tf_i.cd_wspd;
    tf_out.beta_eff = f_wat_l * tf_w.beta_eff + f_ice_l * tf_i.beta_eff;
    const Real ts_eff = f_wat_l * lake_t_ml + f_ice_l * ts_i_new;
    const Real em_eff = f_wat_l * em_wat_v  + f_ice_l * em_ice_v;
    return LakeStepResult{tf_out, ts_eff, em_eff};
}

// Shared column-local MOST + fractional Water/Ice/Lake/Land tiling + 4-layer implicit soil
// + 2-layer prognostic snowpack + 2-source vegetation canopy + FLake-lite 1D lake + urban canopy kernel.
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required SurfaceColumnAccessor methods:
//   Real dz0() const;  Real u1() const;  Real v1() const;
//   Real pi1() const;  Real rho1() const; Real th1() const; Real qv1() const;
//   Real land_mask() const; Real z0_land() const; Real soil_avail() const;
//   Real sst() const; Real ice_frac() const;
//   Real sw_net() const; Real lw_net() const (or Real& lw_net());
//   Optional: lw_down, sw_down, emiss_land, albedo_land, q_soil0, q_soil(l), gvf, soil_type,
//             forest_frac, urban_frac, lake_depth, t_snow0, t_snow1, rho_snow, snow_liq,
//             snow_age_days, t_veg, lake_t_ml, lake_h_ml, lake_t_bot, lake_h_ice,
//             and optional budget hooks: add_snow_runoff, add_snow_subl, add_urban_runoff, set_sfc_flux_imp.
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
    constexpr bool has_albedo    = requires(const SurfaceColumnAccessor& c) { c.albedo_land(); };
    constexpr bool has_lw_ref    = requires(SurfaceColumnAccessor& c) { c.lw_net() = Real(0.0); };
    constexpr bool has_qsoil0    = requires(const SurfaceColumnAccessor& c) { c.q_soil0(); };
    constexpr bool has_qsoil_mut = requires(SurfaceColumnAccessor& c) { c.q_soil(0) = Real(0.0); };
    constexpr bool has_gvf       = requires(const SurfaceColumnAccessor& c) { c.gvf(); };
    constexpr bool has_soil_type = requires(const SurfaceColumnAccessor& c) { c.soil_type(); };

    // W3.1 / W3.4 optional capabilities (zero impact when absent or at sentinel/default values!)
    constexpr bool has_snow_2layer = requires(SurfaceColumnAccessor& c) {
        c.t_snow0() = Real(0.0);
        c.t_snow1() = Real(0.0);
        c.rho_snow() = Real(0.0);
        c.snow_liq() = Real(0.0);
        c.snow_age_days() = Real(0.0);
    };
    constexpr bool has_canopy = requires(SurfaceColumnAccessor& c) {
        c.t_veg() = Real(0.0);
    };
    constexpr bool has_forest = requires(const SurfaceColumnAccessor& c) { c.forest_frac(); };
    constexpr bool has_urban  = requires(const SurfaceColumnAccessor& c) { c.urban_frac(); };
    constexpr bool has_lake   = requires(SurfaceColumnAccessor& c) {
        c.lake_depth();
        c.lake_t_ml()  = Real(0.0);
        c.lake_h_ml()  = Real(0.0);
        c.lake_t_bot() = Real(0.0);
        c.lake_h_ice() = Real(0.0);
    };
    constexpr bool has_snow_runoff_cb  = requires(SurfaceColumnAccessor& c) { c.add_snow_runoff(Real(0.0)); };
    constexpr bool has_snow_subl_cb    = requires(SurfaceColumnAccessor& c) { c.add_snow_subl(Real(0.0)); };
    constexpr bool has_urban_runoff_cb = requires(SurfaceColumnAccessor& c) { c.add_urban_runoff(Real(0.0)); };
    constexpr bool has_flux_imp_cb     = requires(SurfaceColumnAccessor& c) { c.set_sfc_flux_imp(SolverReal(0.0)); };
    constexpr bool has_spp_r_skin      = requires(const SurfaceColumnAccessor& c) { c.spp_r_skin(); };
    constexpr bool has_spp_z0          = requires(const SurfaceColumnAccessor& c) { c.spp_z0(); };
    constexpr bool has_ctopo_drag      = requires(const SurfaceColumnAccessor& c) { c.ctopo_drag(Real(1.0), Real(1.0)); };
    constexpr bool has_w_dew           = requires(SurfaceColumnAccessor& c) { c.w_dew() = Real(0.0); };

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
    Real f_nonland = Kokkos::max(Real(0.0), Real(1.0) - f_land);
    Real lake_d_val = Real(0.0);
    if constexpr (has_lake) {
        const Real raw_ld = col.lake_depth();
        if (Kokkos::isfinite(raw_ld) && raw_ld > Real(0.0)) lake_d_val = raw_ld;
    }
    const bool use_lake = has_lake && (lake_d_val > Real(0.1)) && (f_nonland > Real(1.0e-4));

    Real f_ice = use_lake ? Real(0.0) : (f_nonland * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac())));
    Real f_wat = use_lake ? Real(0.0) : Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);

    Real em_land_v = Real(0.96);
    if constexpr (has_emiss) em_land_v = col.emiss_land();
    Real em_land_out = em_land_v;
    Real svf_land_out = Real(1.0);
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
    Real tot_cd_wspd = Real(0.0);
    Real tot_ustar = Real(0.0);
    Real tot_t2 = Real(0.0);
    Real tot_q2 = Real(0.0);
    Real tot_u10f = Real(0.0);
    Real tot_tskin = Real(0.0);
    Real em_nonland_acc = Real(0.0);
    Real ts_nonland_acc = Real(0.0);

    Real raw_swn = col.sw_net();
    Real raw_lwn = col.lw_net();
    Real sw_net_v = Kokkos::isfinite(raw_swn) ? raw_swn : Real(0.0);
    Real r_net_cached = sw_net_v + (Kokkos::isfinite(raw_lwn) ? raw_lwn : Real(0.0));
    Real sw_down_v = Real(0.0);
    if constexpr (has_sw_down) {
        const Real raw_swd = col.sw_down();
        if (Kokkos::isfinite(raw_swd)) sw_down_v = Kokkos::max(Real(0.0), raw_swd);
    }

    // 1. FLake-lite 1D Lake Column (inland/Great Lakes water tiles with lake_depth > 0.1 m)
    if constexpr (has_lake) {
        if (use_lake) {
            const Real us_prev = Kokkos::max(Real(0.05), col.ustar());
            const LakeStepResult lres = flake_step_column(
                lake_d_val, col.sst(), col.ice_frac(),
                col.lake_t_ml(), col.lake_h_ml(), col.lake_t_bot(), col.lake_h_ice(), col.t_ice(),
                z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                us_prev, sw_net_v, sw_down_v, has_sw_down,
                lw_dn_v, use_live_lw, r_net_cached, dt_r, dt_over_dz);
            tot_hfx        += f_nonland * lres.tf.hfx;
            tot_lhfx       += f_nonland * lres.tf.lhfx;
            tot_cd_wspd    += f_nonland * lres.tf.cd_wspd;
            tot_ustar      += f_nonland * lres.tf.ustar;
            tot_t2         += f_nonland * lres.tf.t2;
            tot_q2         += f_nonland * lres.tf.q2;
            tot_u10f       += f_nonland * lres.tf.u10_fac;
            tot_tskin      += f_nonland * lres.ts_eff;
            em_nonland_acc += f_nonland * lres.em_eff;
            ts_nonland_acc += f_nonland * lres.ts_eff;
        }
    }

    // 1b. Open Water Tile (Ocean / fixed-SST tiles where lake_depth == 0: SST strictly untouched!)
    if (!use_lake && f_wat > Real(1.0e-4)) {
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
        TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                        ts_w, z0_w, z0h_w, Real(1.0), false, dt_over_dz);
        tot_hfx        += f_wat * tf.hfx;
        tot_lhfx       += f_wat * tf.lhfx;
        tot_cd_wspd    += f_wat * tf.cd_wspd;
        tot_ustar      += f_wat * tf.ustar;
        tot_t2         += f_wat * tf.t2;
        tot_q2         += f_wat * tf.q2;
        tot_u10f       += f_wat * tf.u10_fac;
        tot_tskin      += f_wat * ts_w;
        em_nonland_acc += f_wat * em_wat_v;
        ts_nonland_acc += f_wat * ts_w;
    }

    // 2. Sea / Prescribed-Fraction Ice Tile (when not handled by FLake-lite)
    // v5.3.8 P3-SFC2: Use ice-specific SW absorption (1 - 0.65)*sw_down and seawater freezing T_freeze_sw = 271.35 K.
    if (!use_lake && f_ice > Real(1.0e-4)) {
        constexpr Real t_frz_sw = Real(271.35);
        Real raw_ti = col.t_ice();
        Real ts_i = Kokkos::isfinite(raw_ti) ? Kokkos::max(Real(200.0), Kokkos::min(t_frz_sw, raw_ti)) : t_frz_sw;
        TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                        ts_i, Real(0.003), Real(0.001), Real(1.0), true, dt_over_dz);
        const Real sw_net_ice = (has_sw_down && sw_down_v > Real(1.0)) ? (Real(0.35) * sw_down_v) : sw_net_v;
        Real r_net_ice = sw_net_ice + (r_net_cached - sw_net_v);
        if (use_live_lw) {
            Real ti2 = ts_i * ts_i;
            // Kirchhoff's Law: absorbed LW = em * lw_dn, emitted = em * sigma * T^4 (reflects (1-em)*lw_dn)
            r_net_ice = sw_net_ice + em_ice_v * (lw_dn_v - sigma_sb * ti2 * ti2);
        }
        Real c_ice = Real(2.0e5);
        // 1.5 m snow-covered Arctic/Hudson Bay winter sea-ice conductance (~1.5 W m^-2 K^-1, IFS / Noah)
        Real g_cond = Real(1.5) * (t_frz_sw - ts_i);
        Real ts_i_new = ts_i + dt_r * (r_net_ice - tf.hfx - tf.lhfx + g_cond) / c_ice;
        ts_i_new = Kokkos::max(Real(210.0), Kokkos::min(t_frz_sw, ts_i_new));
        col.t_ice() = ts_i_new;

        tot_hfx        += f_ice * tf.hfx;
        tot_lhfx       += f_ice * tf.lhfx;
        tot_cd_wspd    += f_ice * tf.cd_wspd;
        tot_ustar      += f_ice * tf.ustar;
        tot_t2         += f_ice * tf.t2;
        tot_q2         += f_ice * tf.q2;
        tot_u10f       += f_ice * tf.u10_fac;
        tot_tskin      += f_ice * ts_i_new;
        em_nonland_acc += f_ice * em_ice_v;
        ts_nonland_acc += f_ice * ts_i;
    }

    // 3. Land Tile (5..7-layer fully-implicit [T_veg?, T_skin/T_snow0, T_snow1?, 4-layer soil] + Urban Canopy)
    if (f_land > Real(1.0e-4)) {
        const Real t_air_safe = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th1 * pi1_v));
        const Real swe_before = Kokkos::max(Real(0.0), col.snow_swe());
        Real swe = swe_before;
        if (d_precip_ice_mm > Real(0.0)) {
            swe += d_precip_ice_mm;
            col.snow_swe() = swe;
        }

        // Urban canopy fraction (0 default -> exact 0-ULP bypass)
        Real f_urb = Real(0.0);
        if constexpr (has_urban) {
            const Real raw_u = col.urban_frac();
            if (Kokkos::isfinite(raw_u)) f_urb = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw_u));
        }
        const bool use_urban = (f_urb > Real(1.0e-4));

        // Snow cover fraction (urban impervious areas experience partial snow clearing)
        const Real f_snow_raw = Kokkos::min(Real(1.0), swe / snow_full_cover_swe());
        const Real f_snow = use_urban ? (f_snow_raw * (Real(1.0) - Real(0.5) * f_urb)) : f_snow_raw;
        // Established winter snowpack (> 5 mm SWE) acts as a near-blackbody IR emitter (~0.985)
        Real f_snow_em = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
        Real em_land_eff = em_land_v + f_snow_em * Kokkos::max(Real(0.0), Real(0.985) - em_land_v);
        em_land_out = em_land_eff;

        // Recover land skin temperature cleanly on pure-land and mixed coastal cells
        Real ts_cur = col.t_skin();
        const Real t_soil0_raw = col.t_soil(0);
        const Real t_soil0_safe =
            (Kokkos::isfinite(t_soil0_raw) && t_soil0_raw > Real(150.0) && t_soil0_raw < Real(360.0))
                ? t_soil0_raw
                : t_air_safe;
        Real ts_l = t_soil0_safe;
        if (f_land > Real(0.01) && Kokkos::isfinite(ts_cur)) {
            Real ts_l_rec = (f_land > Real(0.99))
                                ? ts_cur
                                : ((ts_cur - ts_nonland_acc) / f_land);
            if (f_land <= Real(0.99)) {
                const Real ts_lo = Kokkos::min(t_soil0_safe, t_air_safe) - Real(15.0);
                const Real ts_hi = Kokkos::max(t_soil0_safe, t_air_safe) + Real(20.0);
                ts_l_rec = Kokkos::max(ts_lo, Kokkos::min(ts_hi, ts_l_rec));
            }
            if (ts_l_rec > Real(180.0) && ts_l_rec < Real(350.0)) ts_l = ts_l_rec;
        }
        ts_l = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), ts_l));

        // Determine W3.1 2-layer snowpack and 2-source vegetation canopy activation.
        // Gate plowed urban tiles on effective f_snow >= 0.48 so cleared airports do not jump
        // prematurely into the 2-layer snowpack solver.
        const bool use_snow_2layer = has_snow_2layer && (swe >= snow_2layer_min_swe()) &&
                                     (!use_urban || f_snow >= Real(0.48));
        Real rho_sn_val = Real(200.0);
        Real sn_age_cur = Real(3.5);
        if constexpr (has_snow_2layer) {
            const Real raw_s0_chk = col.t_snow0();
            const Real raw_s1_chk = col.t_snow1();
            const bool cold_start_preexisting_snow =
                (swe_before > Real(1.0e-4)) &&
                (!Kokkos::isfinite(raw_s0_chk) || raw_s0_chk <= Real(100.0) ||
                 !Kokkos::isfinite(raw_s1_chk) || raw_s1_chk <= Real(100.0));
            if (cold_start_preexisting_snow) {
                // Lazy-initialize pre-existing cold-start snowpack as aged winter snowpack
                // (rho=240 kg/m^3 -> k_sn~0.165 W/m/K, age=3.5 d -> alb~0.66) rather than fresh powder.
                rho_sn_val = Real(240.0);
                sn_age_cur = Real(3.5);
                col.rho_snow() = rho_sn_val;
                col.snow_age_days() = sn_age_cur;
            } else {
                const Real raw_rho = col.rho_snow();
                rho_sn_val = (Kokkos::isfinite(raw_rho) && raw_rho >= Real(50.0))
                                 ? Kokkos::max(Real(80.0), Kokkos::min(Real(450.0), raw_rho))
                                 : Real(240.0);
                const Real raw_age = col.snow_age_days();
                sn_age_cur = (Kokkos::isfinite(raw_age) && raw_age >= Real(0.0)) ? raw_age : Real(3.5);
            }
            if (d_precip_ice_mm > Real(0.0)) {
                const Real rho_f = fresh_snow_density(t_air_safe);
                if (swe_before <= Real(1.0e-4)) {
                    rho_sn_val = rho_f;
                    sn_age_cur = Real(0.0);
                    col.snow_age_days() = Real(0.0);
                    col.snow_liq() = Real(0.0);
                } else {
                    const Real d_old = swe_before / rho_sn_val;
                    const Real d_new = d_precip_ice_mm / rho_f;
                    rho_sn_val = Kokkos::max(Real(80.0), Kokkos::min(Real(450.0), swe / Kokkos::max(Real(1.0e-6), d_old + d_new)));
                    sn_age_cur = sn_age_cur * Kokkos::exp(-d_precip_ice_mm / Real(5.0));
                    col.snow_age_days() = sn_age_cur;
                }
                col.rho_snow() = rho_sn_val;
            }
        }
        const Real d_snow_m = (swe > Real(0.0)) ? (swe / rho_sn_val) : Real(0.0);

        Real qs0_val = Real(0.0);
        if constexpr (has_qsoil0) qs0_val = col.q_soil0();
        Real gvf_val = Real(-1.0);
        if constexpr (has_gvf) gvf_val = col.gvf();
        Real forest_val = Real(0.0);
        if constexpr (has_forest) {
            const Real raw_f = col.forest_frac();
            if (Kokkos::isfinite(raw_f)) forest_val = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw_f));
        }
        int soil_cls = 0;
        if constexpr (has_soil_type) soil_cls = col.soil_type();
        const bool use_usda = (soil_cls >= 1 && soil_cls <= 12);
        const UsdaSoilProps sp = usda_soil_props(soil_cls);

        const Real f_can_raw = has_canopy ? compute_canopy_cover(gvf_val, forest_val, d_snow_m) : Real(0.0);
        const Real f_can = use_urban ? (f_can_raw * (Real(1.0) - f_urb)) : f_can_raw;
        const bool use_canopy = has_canopy && (f_can > Real(0.01));
        Real ctopo = Real(1.0);
        if constexpr (has_ctopo_drag) {
            ctopo = col.ctopo_drag(f_land, u1_spd);
        }

        const Real w_dew_max = dew_reservoir_max_mm(f_urb);
        Real w_dew_cur = Real(0.0);
        if constexpr (has_w_dew) {
            const Real raw_wd = col.w_dew();
            if (Kokkos::isfinite(raw_wd) && raw_wd > Real(0.0)) {
                w_dew_cur = Kokkos::min(w_dew_max, raw_wd);
            }
        }
        const Real beta_dew = (w_dew_cur > Real(0.0) && f_snow < Real(0.5))
                                  ? Kokkos::min(Real(1.0), w_dew_cur / Kokkos::max(Real(0.05), w_dew_max))
                                  : Real(0.0);

        // --------------------------------------------------------------------
        // Fast-path: Legacy exact 5x5 path (0-ULP bit-identical for sentinel gvf<0, soil_type=0,
        // non-urban, non-2-layer-snow, non-canopy columns!)
        // --------------------------------------------------------------------
        if (!use_snow_2layer && !use_canopy && !use_urban) {
            const bool clamp_snow_fast = has_snow_2layer ? (f_snow >= Real(0.999)) : (f_snow > Real(0.50));
            if (clamp_snow_fast && ts_l > t0_r) {
                ts_l = t0_r;
            }
            Real z0_land_eff = col.z0_land();
            if constexpr (has_spp_z0) {
                const Real m_z0 = col.spp_z0();
                if (m_z0 != Real(1.0)) z0_land_eff = Kokkos::max(Real(1.0e-4), z0_land_eff * m_z0);
            }
            const bool use_cz_fast = (gvf_val >= Real(0.0) || use_usda);
            Real z0_snow = compute_z0_snow(z0_land_eff, forest_val, use_cz_fast);
            Real z0_eff = (Real(1.0) - f_snow) * z0_land_eff + f_snow * z0_snow;
            Real us_prev = Kokkos::max(Real(0.05), col.ustar());
            Real z0h_eff = compute_land_z0h(z0_eff, f_snow, us_prev, use_cz_fast, forest_val);

            Real sw_dn_stom = Kokkos::max(Real(0.0), sw_net_v * Real(1.25));
            if constexpr (has_sw_down) {
                Real raw_swd = col.sw_down();
                if (Kokkos::isfinite(raw_swd)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swd);
            }
            Real beta_eff = compute_land_beta_evap(
                col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true, f_snow,
                gvf_val, sp.theta_wilt, sp.theta_fc, ts_l, sp.theta_sat, t_soil0_safe);
            if (beta_dew > Real(0.0)) {
                beta_eff = beta_dew + (Real(1.0) - beta_dew) * beta_eff;
            }
            const bool apply_rsoil_fast =
                has_qsoil0 && (qs0_val > Real(0.0)) && (gvf_val >= Real(0.0)) && (f_snow < Real(0.999));
            const Real g_fast_res = apply_rsoil_fast
                                        ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val))
                                        : Real(1.0);
            const Real f_bare_fast = apply_rsoil_fast
                                         ? ((Real(1.0) - beta_dew) * (Real(1.0) - f_snow) * (Real(1.0) - g_fast_res))
                                         : Real(0.0);
            const Real r_soil_fast =
                (apply_rsoil_fast && f_bare_fast > Real(0.0))
                    ? bare_soil_vapor_resistance(qs0_val, sp, usda_hyd_props(soil_cls), forest_val)
                    : Real(0.0);
            const Real f_liq_fast = (r_soil_fast > Real(0.0)) ? bare_soil_liquid_frac(t_soil0_safe) : Real(1.0);
            const Real beta_bare_fast =
                (r_soil_fast > Real(0.0))
                    ? compute_land_beta_evap(col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true,
                                             Real(0.0), Real(0.0), sp.theta_wilt, sp.theta_fc, ts_l,
                                             sp.theta_sat, t_soil0_safe)
                    : Real(-1.0);

            TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                            ts_l, z0_eff, z0h_eff, beta_eff, f_snow > Real(0.5), dt_over_dz,
                                            r_soil_fast, f_bare_fast, f_liq_fast, beta_bare_fast);

            Real r_net_land = r_net_cached;
            if (use_live_lw) {
                Real tl2 = ts_l * ts_l;
                r_net_land = sw_net_v + em_land_eff * (lw_dn_v - sigma_sb * tl2 * tl2);
            }

            const SolverReal dz_soil[4] = {0.10, 0.30, 0.60, 1.00};
            SolverReal q_moist = SolverReal(0.28);
            if constexpr (has_qsoil0) {
                const Real qs0 = col.q_soil0();
                if (qs0 > Real(0.0)) {
                    q_moist = Kokkos::max(SolverReal(0.05), Kokkos::min(SolverReal(0.45), static_cast<SolverReal>(qs0)));
                }
            }
            const SolverReal q_norm = (q_moist - SolverReal(0.05)) / SolverReal(0.40);
            const SolverReal k_soil_leg = SolverReal(1.30) + SolverReal(0.75) * q_norm;
            const SolverReal c_vol_leg  = SolverReal(2.20e6) + SolverReal(0.65e6) * q_norm;
            SolverReal k_lay[4];
            SolverReal c_lay[4];
            Real t_soil_safe_arr[4];
            for (int l = 0; l < 4; ++l) {
                const Real t_soil_l = col.t_soil(l);
                t_soil_safe_arr[l] = (Kokkos::isfinite(t_soil_l) && t_soil_l > Real(150.0) && t_soil_l < Real(360.0))
                                         ? t_soil_l
                                         : ts_l;
                SolverReal q_l = q_moist;
                if constexpr (has_qsoil_mut) {
                    const Real ql_raw = col.q_soil(l);
                    if (Kokkos::isfinite(ql_raw) && ql_raw > Real(0.0)) {
                        q_l = Kokkos::max(SolverReal(0.05), Kokkos::min(SolverReal(0.45), static_cast<SolverReal>(ql_raw)));
                    }
                }
                if (use_usda) {
                    k_lay[l] = usda_soil_thermal_k(q_l, t_soil_safe_arr[l], sp);
                    const SolverReal u_ft = Kokkos::max(
                        SolverReal(0.0),
                        Kokkos::min(SolverReal(1.0), (static_cast<SolverReal>(t_soil_safe_arr[l]) - SolverReal(271.15)) / SolverReal(2.0)));
                    const SolverReal f_liq_ft = u_ft * u_ft * (SolverReal(3.0) - SolverReal(2.0) * u_ft);
                    const SolverReal df_dT_ft = SolverReal(3.0) * u_ft * (SolverReal(1.0) - u_ft);
                    c_lay[l] = static_cast<SolverReal>(sp.c_dry) +
                               (SolverReal(4.184e6) * f_liq_ft + SolverReal(1.93e6) * (SolverReal(1.0) - f_liq_ft)) * q_l +
                               SolverReal(1000.0) * static_cast<SolverReal>(phys::Lf) * q_l * df_dT_ft;
                } else {
                    k_lay[l] = k_soil_leg;
                    c_lay[l] = c_vol_leg;
                }
            }
            const SolverReal dt_s = static_cast<SolverReal>(dt);
            const SolverReal ts0  = static_cast<SolverReal>(ts_l);
            const SolverReal fs_s = static_cast<SolverReal>(f_snow);

            const SolverReal c_snow_eff = Kokkos::min(SolverReal(6.5e4),
                                                      SolverReal(4.5e4) + SolverReal(250.0) * static_cast<SolverReal>(swe));
            const SolverReal g_clamped  = (gvf_val >= Real(0.0))
                                              ? static_cast<SolverReal>(Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val)))
                                              : SolverReal(-1.0);
            // Downward daytime surface-crust thermal resistance & moisture-gated daytime skin capacitor
            // when USDA soil / explicit GVF is active: activates immediately when net radiation turns
            // positive or ts0 > t_soil0, staying strictly 0.0 at night & on arid desert soils (Se_fc <= 0.15).
            const SolverReal s_rn_day = (r_net_land > Real(0.0))
                                            ? Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                                          static_cast<SolverReal>(r_net_land) / SolverReal(45.0)))
                                            : SolverReal(0.0);
            const SolverReal s_day = (g_clamped >= SolverReal(0.0) || use_usda)
                                         ? Kokkos::max(
                                               s_rn_day,
                                               Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                                           (ts0 - static_cast<SolverReal>(t_soil0_safe)) / SolverReal(2.5))))
                                         : SolverReal(0.0);
            const SolverReal f_skin_day = soil_moist_skin_gate(q_moist, sp) * s_day;
            const SolverReal c_bare_0   = SolverReal(4.8e4) - f_skin_day * (SolverReal(4.8e4) - SolverReal(1.8e4));
            const SolverReal c_bare_eff = (g_clamped >= SolverReal(0.0))
                                              ? (c_bare_0 + SolverReal(2.5e4) * g_clamped)
                                              : SolverReal(1.10e5);
            const SolverReal c_skin  = (SolverReal(1.0) - fs_s) * c_bare_eff + fs_s * c_snow_eff;
            const SolverReal d_snow  = has_snow_2layer
                                           ? static_cast<SolverReal>(d_snow_m)
                                           : (static_cast<SolverReal>(swe) / SolverReal(200.0));
            const SolverReal r_soil0 = SolverReal(0.5) * dz_soil[0] / k_lay[0];
            const SolverReal pi_sfc_l = static_cast<SolverReal>(pi1_v) +
                                        (static_cast<SolverReal>(g_r) /
                                         (static_cast<SolverReal>(phys::cp) * Kokkos::max(SolverReal(150.0), static_cast<SolverReal>(thv1)))) *
                                        static_cast<SolverReal>(Kokkos::max(Real(5.0), z1));
            const SolverReal dth_sk = static_cast<SolverReal>(th1) - ts0 / pi_sfc_l;
            const SolverReal s_stab = Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                      (dth_sk + SolverReal(0.5)) / SolverReal(2.0)));
            const SolverReal g_veg_day = (g_clamped >= SolverReal(0.0)) ? g_clamped : SolverReal(0.0);
            const SolverReal r_skin_day = (SolverReal(1.0) - fs_s) * s_day *
                                          (SolverReal(0.026) + SolverReal(0.016) * g_veg_day);
            const SolverReal r_skin_ngt = (g_clamped >= SolverReal(0.0) || use_usda)
                                              ? ((SolverReal(1.0) - fs_s) * (SolverReal(1.0) - s_day) *
                                                 s_stab * SolverReal(0.040))
                                              : SolverReal(0.0);
            SolverReal r_skin_bare =
                (g_clamped >= SolverReal(0.0))
                    ? ((SolverReal(1.0) - fs_s) * ((SolverReal(0.002) + SolverReal(0.003) * g_clamped) +
                                                   (SolverReal(0.003) + SolverReal(0.005) * g_clamped) * s_stab) +
                       r_skin_day + r_skin_ngt)
                    : ((SolverReal(1.0) - fs_s) * (SolverReal(0.003) + SolverReal(0.005) * s_stab) +
                       r_skin_day + r_skin_ngt);
            if constexpr (has_spp_r_skin) {
                const Real m_rs = col.spp_r_skin();
                if (m_rs != Real(1.0)) r_skin_bare *= static_cast<SolverReal>(m_rs);
            }
            const SolverReal k_sn_fast = has_snow_2layer
                                             ? snow_thermal_conductivity(static_cast<SolverReal>(rho_sn_val))
                                             : SolverReal(0.30);
            const SolverReal r_sn_cap  = has_snow_2layer ? SolverReal(0.045) : SolverReal(0.035);
            const SolverReal r_snow    = Kokkos::min(SolverReal(0.5) * d_snow, r_sn_cap) / k_sn_fast;
            const SolverReal g_skin  = (has_snow_2layer && swe > Real(0.0))
                                           ? ((SolverReal(1.0) - fs_s) / (r_soil0 + r_skin_bare) +
                                              fs_s / (r_soil0 + r_snow))
                                           : (SolverReal(1.0) / (r_soil0 + r_skin_bare + r_snow));

            const SolverReal d_lw = use_live_lw
                                        ? (SolverReal(4.0) * static_cast<SolverReal>(em_land_eff) *
                                           static_cast<SolverReal>(sigma_sb) * ts0 * ts0 * ts0)
                                        : SolverReal(0.0);
            const bool eff_ice_fast = (f_snow > Real(0.5)) && (ts_l <= t0_r);
            const Real beta_fb = tf.beta_eff;
            const Real es_s    = esat_phase(ts_l, f_snow > Real(0.5));
            const Real qs_s    = microphysics::qsat_from_es(es_s, p1);
            const Real q_sfc_l = beta_fb * qs_s + (Real(1.0) - beta_fb) * Kokkos::min(qv1, qs_s);
            const SolverReal thv1_fb = Kokkos::max(SolverReal(140.0), static_cast<SolverReal>(thv1));
            const SolverReal thv_sfc_fb = (ts0 / pi_sfc_l) *
                                          (SolverReal(1.0) + static_cast<SolverReal>(phys::rv_rd_m1) * static_cast<SolverReal>(q_sfc_l));
            const SolverReal dthv_fb = thv1_fb - thv_sfc_fb;
            const SolverReal w_gust_fb =
                (dthv_fb < SolverReal(0.0))
                    ? (SolverReal(1.2) * Kokkos::cbrt(Kokkos::max(SolverReal(0.0),
                                               -static_cast<SolverReal>(g_r) / thv1_fb * dthv_fb * SolverReal(1000.0) * SolverReal(0.002))))
                    : SolverReal(0.0);
            const SolverReal wspd_fb = Kokkos::sqrt(static_cast<SolverReal>(u1_spd * u1_spd) +
                                                    w_gust_fb * w_gust_fb + static_cast<SolverReal>(min_wspd_sq()));
            const SolverReal g_exch  = static_cast<SolverReal>(rho1 * tf.ch) * wspd_fb;
            const SolverReal d_h     = g_exch * static_cast<SolverReal>(phys::cp);
            const SolverReal lat_s = static_cast<SolverReal>(eff_ice_fast ? phys::Ls : phys::Lv);
            const SolverReal dqs_dt = static_cast<SolverReal>(qs_s) * lat_s /
                                      (static_cast<SolverReal>(phys::Rv) * ts0 * ts0);
            const SolverReal beta_le_fb = (qv1 > qs_s) ? SolverReal(1.0) : static_cast<SolverReal>(beta_fb);
            const SolverReal d_le = g_exch * beta_le_fb * lat_s * dqs_dt;
            const SolverReal g_fb = Kokkos::max(SolverReal(0.0), d_lw + d_h + d_le);

            SolverReal a[5] = {0, 0, 0, 0, 0};
            SolverReal b[5] = {0, 0, 0, 0, 0};
            SolverReal c[5] = {0, 0, 0, 0, 0};
            SolverReal d[5] = {0, 0, 0, 0, 0};

            a[0] = SolverReal(0.0);
            c[0] = -dt_s * g_skin / c_skin;
            b[0] = SolverReal(1.0) + dt_s * (g_skin + g_fb) / c_skin;
            d[0] = ts0 + dt_s * (static_cast<SolverReal>(r_net_land - tf.hfx - tf.lhfx) + g_fb * ts0) / c_skin;

            for (int l = 0; l < 4; ++l) {
                const int m = l + 1;
                const SolverReal cap  = c_lay[l] * dz_soil[l];
                const SolverReal g_up = (l == 0) ? g_skin : (SolverReal(2.0) / (dz_soil[l - 1] / k_lay[l - 1] + dz_soil[l] / k_lay[l]));
                const SolverReal g_dn = (l < 3)  ? (SolverReal(2.0) / (dz_soil[l] / k_lay[l] + dz_soil[l + 1] / k_lay[l + 1])) : SolverReal(0.0);
                a[m] = -dt_s * g_up / cap;
                c[m] = -dt_s * g_dn / cap;
                b[m] = SolverReal(1.0) + dt_s * (g_up + g_dn) / cap;
                d[m] = static_cast<SolverReal>(t_soil_safe_arr[l]);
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
                const SolverReal t0_1l = static_cast<SolverReal>(t0_r);
                const SolverReal lf_1l = static_cast<SolverReal>(phys::Lf);
                const bool partial_1l = has_snow_2layer && (fs_s < SolverReal(0.999));
                if (partial_1l) {
                    const SolverReal t_melt_ref = Kokkos::max(t0_1l, ts0);
                    const SolverReal dt_warm    = Kokkos::max(SolverReal(0.0), t_new[0] - t_melt_ref);
                    const SolverReal dt_above0  = t_new[0] - t0_1l;
                    const SolverReal f_melt_a   = Kokkos::min(SolverReal(1.0), Kokkos::sqrt(Kokkos::max(SolverReal(0.0), fs_s)));
                    const SolverReal g_patch    = Kokkos::min(SolverReal(35.0), g_fb + g_skin);
                    const SolverReal alb_sn_1l  = static_cast<SolverReal>(snow_albedo_from_age(sn_age_cur));
                    const SolverReal q_sw_patch = fs_s * (SolverReal(1.0) - alb_sn_1l) * static_cast<SolverReal>(sw_dn_stom);
                    const SolverReal excess_e   = Kokkos::min(
                        c_skin * dt_above0,
                        fs_s * c_skin * dt_warm + dt_s * (f_melt_a * g_patch * dt_above0 + q_sw_patch));
                    if (excess_e > SolverReal(0.0)) {
                        const SolverReal dm = Kokkos::min(static_cast<SolverReal>(swe), excess_e / lf_1l);
                        swe = Kokkos::max(Real(0.0), static_cast<Real>(static_cast<SolverReal>(swe) - dm));
                        t_new[0] -= (dm * lf_1l) / c_skin;
                        col.snow_swe() = swe;
                    }
                } else {
                    const SolverReal excess_e = (t_new[0] - t0_1l) * c_skin;
                    const SolverReal melt_mm  = excess_e / lf_1l;
                    if (melt_mm >= static_cast<SolverReal>(swe)) {
                        const SolverReal swe_prev = static_cast<SolverReal>(swe);
                        swe = Real(0.0);
                        t_new[0] = t0_1l + (excess_e - swe_prev * lf_1l) / c_skin;
                    } else {
                        swe -= static_cast<Real>(melt_mm);
                        t_new[0] = t0_1l;
                    }
                    col.snow_swe() = swe;
                }
            }

            const Real ts_l_new = static_cast<Real>(Kokkos::max(SolverReal(200.0), Kokkos::min(SolverReal(340.0), t_new[0])));
            for (int l = 0; l < 4; ++l) {
                col.t_soil(l) = static_cast<Real>(Kokkos::max(SolverReal(200.0), Kokkos::min(SolverReal(340.0), t_new[l + 1])));
            }
            if constexpr (has_snow_2layer) {
                if (swe <= Real(1.0e-6)) {
                    col.t_snow0() = Real(-1.0);
                    col.t_snow1() = Real(-1.0);
                    col.snow_liq() = Real(0.0);
                    col.snow_age_days() = Real(0.0);
                    col.rho_snow() = Real(100.0);
                } else {
                    const Real t_sn_sync = Kokkos::min(t0_r, ts_l_new);
                    col.t_snow0() = t_sn_sync;
                    col.t_snow1() = t_sn_sync;
                }
            }
            if constexpr (has_canopy) {
                col.t_veg() = ts_l_new;
            }

            Real evap_soil_fast_mm = Kokkos::max(Real(0.0), tf.lhfx) * dt_r / static_cast<Real>(phys::Lv);
            Real dew_drain_fast_mm = Real(0.0);
            if constexpr (has_w_dew) {
                if (dt_r > Real(0.0) && f_snow < Real(0.5)) {
                    if (tf.lhfx < Real(0.0)) {
                        const Real dew_add_mm = (-tf.lhfx) * dt_r / static_cast<Real>(phys::Lv);
                        const Real w_sum = w_dew_cur + dew_add_mm;
                        const Real w_new = Kokkos::min(w_dew_max, w_sum);
                        dew_drain_fast_mm = Kokkos::max(Real(0.0), w_sum - w_new);
                        col.w_dew() = w_new;
                    } else if (w_dew_cur > Real(0.0)) {
                        const Real evap_dew_mm = Kokkos::min(w_dew_cur, evap_soil_fast_mm);
                        col.w_dew() = Kokkos::max(Real(0.0), w_dew_cur - evap_dew_mm);
                        evap_soil_fast_mm = Kokkos::max(Real(0.0), evap_soil_fast_mm - evap_dew_mm);
                    }
                }
            }

            if constexpr (has_qsoil_mut) {
                if ((dt_r > Real(0.0) || d_precip_rain_mm > Real(0.0) || dew_drain_fast_mm > Real(0.0)) &&
                    f_snow < Real(0.5) && ts_l_new > t0_r && col.t_soil(0) > t0_r &&
                    col.q_soil(0) > Real(0.0) && col.q_soil(1) > Real(0.0)) {
                    const Real rain_mm = Kokkos::max(Real(0.0), d_precip_rain_mm) + dew_drain_fast_mm;
                    update_soil_moisture_hydrology(col, sp, soil_cls, gvf_val, dt_r, rain_mm, evap_soil_fast_mm);
                }
            }

            // v5.4.3 F4a: SBL-only ctopo stress inflation (1.0 in daytime CBL hfx >= 0, full ctopo
            // in nocturnal SBL hfx <= -8 W/m^2) paired with nocturnal-only u10 valley sheltering.
            const Real ctopo_tau  = nocturnal_ctopo_stress_factor(ctopo, tf.hfx);
            const Real ctopo_sqrt = (ctopo_tau > Real(1.0001)) ? Kokkos::sqrt(ctopo_tau) : Real(1.0);
            tot_hfx     += f_land * tf.hfx;
            tot_lhfx    += f_land * tf.lhfx;
            tot_cd_wspd += f_land * (tf.cd_wspd * ctopo_tau);
            tot_ustar   += f_land * (tf.ustar * ctopo_sqrt);
            tot_t2    += f_land * tf.t2;
            tot_q2    += f_land * tf.q2;
            tot_u10f  += f_land * tf.u10_fac * nocturnal_ctopo_u10_shelter(ctopo, tf.hfx);
            tot_tskin += f_land * ts_l_new;
        } else {
            // ----------------------------------------------------------------
            // W3.1 + W3.4 Unified Fully-Implicit Surface Solver (N = 5, 6, or 7):
            //   [T_veg?, T_gnd / T_snow0, T_snow1?, T_soil(0..3)]
            // Unconditionally stable M-matrix at any dt; exact energy & mass conservation!
            // ----------------------------------------------------------------
            constexpr SolverReal t0_s    = static_cast<SolverReal>(phys::T0);
            constexpr SolverReal c_ice_s = SolverReal(2100.0);
            constexpr SolverReal em_veg  = SolverReal(0.97);

            const SolverReal dt_s = static_cast<SolverReal>(dt);
            const SolverReal svf_urb = use_urban ? (SolverReal(1.0) - SolverReal(0.10) * static_cast<SolverReal>(f_urb)) : SolverReal(1.0);
            svf_land_out = static_cast<Real>(svf_urb);

            // Lazy-init & conservative snowfall repartition for 2-layer snowpack
            SolverReal t_sn0_cur = static_cast<SolverReal>(Kokkos::min(t0_r, ts_l));
            SolverReal t_sn1_cur = static_cast<SolverReal>(Kokkos::min(t0_r, Real(0.5) * (Kokkos::min(t0_r, ts_l) + Kokkos::min(t0_r, t_soil0_safe))));
            SolverReal m_sn0 = SolverReal(0.0);
            SolverReal m_sn1 = SolverReal(0.0);
            SolverReal sn_liq = SolverReal(0.0);
            Real sn_age = Real(0.0);
            if constexpr (has_snow_2layer) {
                if (use_snow_2layer) {
                    const Real raw_s0 = col.t_snow0();
                    const Real raw_s1 = col.t_snow1();
                    const bool snow_uninit = (!Kokkos::isfinite(raw_s0) || raw_s0 < Real(150.0) ||
                                              !Kokkos::isfinite(raw_s1) || raw_s1 < Real(150.0));
                    if (!snow_uninit) {
                        t_sn0_cur = Kokkos::max(SolverReal(180.0), Kokkos::min(t0_s, static_cast<SolverReal>(raw_s0)));
                        t_sn1_cur = Kokkos::max(SolverReal(180.0), Kokkos::min(t0_s, static_cast<SolverReal>(raw_s1)));
                        if (d_precip_ice_mm > Real(0.0) && swe_before >= snow_2layer_min_swe()) {
                            const SolverReal m0_old = snow_layer0_mass(static_cast<SolverReal>(swe_before));
                            const SolverReal m1_old = static_cast<SolverReal>(swe_before) - m0_old;
                            const SolverReal d_ice_s = static_cast<SolverReal>(d_precip_ice_mm);
                            const SolverReal t_pr = Kokkos::min(t0_s, static_cast<SolverReal>(t_air_safe));
                            const SolverReal m0_tmp = m0_old + d_ice_s;
                            t_sn0_cur = (m0_old * t_sn0_cur + d_ice_s * t_pr) / m0_tmp;
                            const SolverReal m0_new = snow_layer0_mass(static_cast<SolverReal>(swe));
                            const SolverReal m1_new = static_cast<SolverReal>(swe) - m0_new;
                            const SolverReal dm_dn  = Kokkos::max(SolverReal(0.0), m0_tmp - m0_new);
                            t_sn1_cur = (m1_old * t_sn1_cur + dm_dn * t_sn0_cur) / Kokkos::max(SolverReal(1.0e-6), m1_new);
                        }
                    }
                    m_sn0 = snow_layer0_mass(static_cast<SolverReal>(swe));
                    m_sn1 = static_cast<SolverReal>(swe) - m_sn0;
                    const Real raw_liq = col.snow_liq();
                    sn_liq = (Kokkos::isfinite(raw_liq) && raw_liq > Real(0.0)) ? static_cast<SolverReal>(raw_liq) : SolverReal(0.0);
                    if (d_precip_rain_mm > Real(0.0)) {
                        sn_liq += static_cast<SolverReal>(d_precip_rain_mm);
                    }
                    sn_age = sn_age_cur;
                }
            }

            // Canopy initial temperature (lazy init from t_skin with zero discontinuity)
            SolverReal t_veg_cur = static_cast<SolverReal>(ts_l);
            bool veg_valid = false;
            if constexpr (has_canopy) {
                if (use_canopy) {
                    const Real raw_tv = col.t_veg();
                    if (Kokkos::isfinite(raw_tv) && raw_tv > Real(150.0) && raw_tv < Real(360.0)) {
                        t_veg_cur = static_cast<SolverReal>(raw_tv);
                        veg_valid = true;
                    }
                }
            }
            const Real t_veg_r = static_cast<Real>(t_veg_cur);

            // Ground node initial temperature:
            // - For full deep 2-layer snowpack (f_snow >= 0.999): stored directly in t_snow0 (0-ULP).
            // - For snow-free, partial-snow, and plowed-airport tiles (f_snow < 0.999): recover from
            //   unclamped t_skin (inverting exact T_skin^4 radiative blend when 2-source canopy is active)
            //   so bare/plowed ground can warm above 273.15 K with exact step/refresh parity.
            const bool full_snow_2l = use_snow_2layer && (f_snow >= Real(0.999));
            const SolverReal svf_for_c = SolverReal(1.0) - SolverReal(0.22) * static_cast<SolverReal>(forest_val);
            SolverReal t_gnd_cur = full_snow_2l ? t_sn0_cur : static_cast<SolverReal>(ts_l);
            if (!full_snow_2l && use_canopy && veg_valid) {
                const SolverReal fc_inv   = static_cast<SolverReal>(f_can);
                const SolverReal em_g_inv = static_cast<SolverReal>(em_land_eff);
                const SolverReal f_sky_i  = SolverReal(1.0) - fc_inv * em_veg;
                const SolverReal w_v_i    = fc_inv * em_veg * svf_for_c;
                const SolverReal w_g_i    = f_sky_i * em_g_inv * svf_urb;
                const SolverReal em_tot_i = w_v_i + w_g_i;
                const SolverReal ts_s     = static_cast<SolverReal>(ts_l);
                const SolverReal ts4      = ts_s * ts_s * ts_s * ts_s;
                const SolverReal tv4      = t_veg_cur * t_veg_cur * t_veg_cur * t_veg_cur;
                const SolverReal tg4      = (em_tot_i * ts4 - w_v_i * tv4) / Kokkos::max(SolverReal(0.05), w_g_i);
                if (tg4 > SolverReal(1.0e8)) {
                    t_gnd_cur = Kokkos::max(SolverReal(180.0),
                                            Kokkos::min(SolverReal(350.0), Kokkos::sqrt(Kokkos::sqrt(tg4))));
                }
            }
            if (f_snow >= Real(0.999) && t_gnd_cur > t0_s) t_gnd_cur = t0_s;
            const Real t_gnd_r = static_cast<Real>(t_gnd_cur);

            // Effective snow-age & canopy albedo for SW absorption
            Real alb_base = Real(0.18);
            if constexpr (has_albedo) {
                const Real raw_alb = col.albedo_land();
                if (Kokkos::isfinite(raw_alb)) alb_base = Kokkos::max(Real(0.05), Kokkos::min(Real(0.90), raw_alb));
            }
            const Real alb_sn_age = has_snow_2layer
                                        ? snow_albedo_from_age(use_snow_2layer ? sn_age : sn_age_cur)
                                        : Real(0.65);
            const Real alb_gnd_eff = use_urban
                                         ? ((Real(1.0) - f_urb) * ((Real(1.0) - f_snow) * alb_base + f_snow * alb_sn_age) + f_urb * Real(0.14))
                                         : ((Real(1.0) - f_snow) * alb_base + f_snow * alb_sn_age);
            const Real sw_dn_stom = (has_sw_down && sw_down_v > Real(0.0)) ? sw_down_v : Kokkos::max(Real(0.0), sw_net_v * Real(1.25));

            // Roughness & MOST exchange for ground (and urban) + canopy
            const Real us_prev = Kokkos::max(Real(0.05), col.ustar());
            Real z0_land_eff = col.z0_land();
            if constexpr (has_spp_z0) {
                const Real m_z0 = col.spp_z0();
                if (m_z0 != Real(1.0)) z0_land_eff = Kokkos::max(Real(1.0e-4), z0_land_eff * m_z0);
            }
            const Real z0_snow = compute_z0_snow(z0_land_eff, forest_val, true);
            Real z0_gnd = (Real(1.0) - f_snow) * z0_land_eff + f_snow * z0_snow;
            if (use_urban) {
                z0_gnd = Kokkos::max(z0_gnd, (Real(1.0) - f_urb) * z0_gnd + f_urb * Real(0.40));
            }
            const Real z0h_gnd = compute_land_z0h(z0_gnd, f_snow, us_prev, true, Real(0.0), use_urban ? f_urb : Real(0.0));

            const Real beta_gnd_nat = compute_land_beta_evap(
                col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true, f_snow,
                use_canopy ? Real(0.0) : gvf_val, sp.theta_wilt, sp.theta_fc, t_gnd_r,
                sp.theta_sat, t_soil0_safe);
            Real beta_gnd = beta_gnd_nat;
            if (use_urban) {
                const Real beta_urb_b = compute_urban_beta_base(
                    qs0_val, has_qsoil0, sp.theta_wilt, sp.theta_fc, f_urb, sw_dn_stom, true);
                beta_gnd = (Real(1.0) - f_urb) * beta_gnd + f_urb * beta_urb_b;
            }
            if (beta_dew > Real(0.0)) {
                beta_gnd = beta_dew + (Real(1.0) - beta_dew) * beta_gnd;
            }
            const bool apply_rsoil_gnd =
                has_qsoil0 && (qs0_val > Real(0.0)) && (gvf_val >= Real(0.0)) && (f_snow < Real(0.999));
            const Real g_gnd_res = use_canopy
                                       ? Real(0.0)
                                       : (apply_rsoil_gnd
                                              ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val))
                                              : Real(1.0));
            const Real f_bare_gnd = apply_rsoil_gnd
                                        ? ((Real(1.0) - beta_dew) * (Real(1.0) - f_urb) *
                                           (Real(1.0) - f_snow) * (Real(1.0) - g_gnd_res))
                                        : Real(0.0);
            const Real r_soil_gnd =
                (apply_rsoil_gnd && f_bare_gnd > Real(0.0))
                    ? bare_soil_vapor_resistance(qs0_val, sp, usda_hyd_props(soil_cls), forest_val)
                    : Real(0.0);
            const Real f_liq_gnd = (r_soil_gnd > Real(0.0)) ? bare_soil_liquid_frac(t_soil0_safe) : Real(1.0);
            const Real beta_bare_gnd =
                (r_soil_gnd > Real(0.0))
                    ? ((use_canopy && f_snow <= Real(0.0))
                           ? beta_gnd_nat
                           : compute_land_beta_evap(col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true,
                                                    Real(0.0), Real(0.0), sp.theta_wilt, sp.theta_fc, t_gnd_r,
                                                    sp.theta_sat, t_soil0_safe))
                    : Real(-1.0);
            const bool gnd_is_snow = (f_snow >= Real(0.5));
            const TileFlux tf_gnd = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                                      t_gnd_r, z0_gnd, z0h_gnd, beta_gnd, gnd_is_snow, dt_over_dz,
                                                      r_soil_gnd, f_bare_gnd, f_liq_gnd, beta_bare_gnd);

            TileFlux tf_veg = tf_gnd;
            Real beta_veg_can = Real(0.04);
            Real z1_veg = z1;
            const Real t_soil1_raw  = col.t_soil(1);
            const Real t_soil1_safe =
                (Kokkos::isfinite(t_soil1_raw) && t_soil1_raw > Real(150.0) && t_soil1_raw < Real(360.0))
                    ? t_soil1_raw
                    : t_soil0_safe;
            if (use_canopy) {
                // Tall forest canopy uses full z1 (exact pi_2m parity) with Chen-Zhang bluff-body z0h.
                // Smoothly taper the 0.05 m canopy roughness floor to 0 as forest_val -> 0 so
                // non-forest herbaceous/grassland tiles honor their true z0_land (0-ULP for forest_val >= 0.2).
                z1_veg = z1;
                Real z0_veg = Kokkos::max(
                    col.z0_land(),
                    Real(0.05) * Kokkos::min(Real(1.0), forest_val * Real(5.0)) + Real(0.85) * forest_val);
                if constexpr (has_spp_z0) {
                    const Real m_z0 = col.spp_z0();
                    if (m_z0 != Real(1.0)) z0_veg = Kokkos::max(Real(1.0e-4), z0_veg * m_z0);
                }
                const Real z0h_veg = compute_land_z0h(z0_veg, Real(0.0), us_prev, true, forest_val);
                // Dry canopy stomatal beta + frozen-root shutdown over snowpack (synced 1:1 with refresh_u10m_v10m_column)
                Real beta_veg_dry = compute_canopy_beta_evap(
                    col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, true,
                    t_veg_r, sp.theta_wilt, sp.theta_fc, f_snow, gvf_val, forest_val);
                Real f_liq_veg = Real(1.0);
                if (gnd_is_snow && t_veg_r > t0_r) {
                    f_liq_veg = canopy_snow_root_factor(t_soil0_safe, t_soil1_safe);
                    if constexpr (has_qsoil_mut) {
                        const bool has_w1 = (t_soil1_safe > t0_r) && (col.q_soil(1) > sp.theta_wilt);
                        const bool has_w0 = (t_soil0_safe > t0_r) && (col.q_soil(0) > sp.theta_wilt);
                        if (!has_w1 && !has_w0) f_liq_veg = Real(0.0);
                    } else if (has_qsoil0 && qs0_val <= sp.theta_wilt) {
                        f_liq_veg = Real(0.0);
                    }
                    beta_veg_dry *= f_liq_veg;
                }
                beta_veg_can = (beta_dew > Real(0.0))
                                   ? (beta_dew + (Real(1.0) - beta_dew) * beta_veg_dry)
                                   : beta_veg_dry;
                const Real f_dry_veg = Real(1.0) - beta_dew;
                const Real r_c_veg = (f_dry_veg > Real(0.0) && beta_veg_dry > Real(0.0))
                                         ? canopy_stomatal_resistance(t_veg_r, t_air_safe, qv1, p1, gvf_val, forest_val, f_can, gnd_is_snow, sw_dn_stom)
                                         : Real(0.0);
                tf_veg = compute_most_tile(z1_veg, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                           t_veg_r, z0_veg, z0h_veg, beta_veg_can, gnd_is_snow, dt_over_dz,
                                           r_c_veg, f_dry_veg, f_liq_veg, beta_veg_dry);
                // Cap warm sunlit snow-forest transpiration by available unfrozen root-zone water
                // so energy and water budgets stay closed to machine precision.
                if constexpr (has_qsoil_mut) {
                    if (gnd_is_snow && t_veg_r > t0_r && tf_veg.lhfx > Real(0.0) && dt_r > Real(0.0)) {
                        SolverReal avail_mm = SolverReal(0.0);
                        if (t_soil1_safe > t0_r && col.q_soil(1) > sp.theta_wilt) {
                            avail_mm += (static_cast<SolverReal>(col.q_soil(1)) - static_cast<SolverReal>(sp.theta_wilt)) * SolverReal(300.0);
                        }
                        if (t_soil0_safe > t0_r && col.q_soil(0) > sp.theta_wilt) {
                            avail_mm += (static_cast<SolverReal>(col.q_soil(0)) - static_cast<SolverReal>(sp.theta_wilt)) * SolverReal(100.0);
                        }
                        const SolverReal req_mm = static_cast<SolverReal>(f_can * tf_veg.lhfx * dt_r) / static_cast<SolverReal>(phys::Lv);
                        if (req_mm > avail_mm && req_mm > SolverReal(0.0)) {
                            const Real scale = static_cast<Real>(Kokkos::max(SolverReal(0.0), avail_mm / req_mm));
                            tf_veg.lhfx     *= scale;
                            tf_veg.beta_eff *= scale;
                        }
                    }
                }
            }

            // Shortwave partitioning between canopy and ground
            SolverReal sw_net_veg = SolverReal(0.0);
            SolverReal sw_net_gnd = static_cast<SolverReal>(sw_net_v);
            if (has_sw_down && sw_down_v > Real(1.0)) {
                if (use_canopy) {
                    const Real w_for = Kokkos::min(Real(1.0), forest_val / Kokkos::max(Real(1.0e-4), f_can));
                    const Real alb_veg = (Real(0.14) + Real(0.04) * f_snow) * w_for + Real(0.20) * (Real(1.0) - w_for);
                    sw_net_veg = static_cast<SolverReal>(f_can * (Real(1.0) - alb_veg) * sw_down_v);
                    sw_net_gnd = static_cast<SolverReal>((Real(1.0) - f_can) * (Real(1.0) - alb_gnd_eff) * sw_down_v);
                } else {
                    sw_net_gnd = static_cast<SolverReal>((Real(1.0) - alb_gnd_eff) * sw_down_v);
                }
            } else if (use_canopy) {
                sw_net_veg = static_cast<SolverReal>(f_can) * static_cast<SolverReal>(sw_net_v);
                sw_net_gnd = static_cast<SolverReal>(Real(1.0) - f_can) * static_cast<SolverReal>(sw_net_v);
            }

            // Longwave partitioning & canopy-ground symmetric radiative + turbulent coupling
            const SolverReal em_g = static_cast<SolverReal>(em_land_eff);
            const SolverReal fc_s = use_canopy ? static_cast<SolverReal>(f_can) : SolverReal(0.0);
            const SolverReal f_sky_gnd = SolverReal(1.0) - fc_s * em_veg;
            const SolverReal tg2 = t_gnd_cur * t_gnd_cur;
            const SolverReal tv2 = t_veg_cur * t_veg_cur;
            SolverReal lw_net_veg = SolverReal(0.0);
            SolverReal lw_net_gnd = static_cast<SolverReal>(r_net_cached) - static_cast<SolverReal>(sw_net_v);
            SolverReal d_lw_veg = SolverReal(0.0);
            SolverReal d_lw_gnd = SolverReal(0.0);
            SolverReal g_vg = SolverReal(0.0);
            SolverReal q_vg_cur = SolverReal(0.0);  // Net flux from canopy -> ground [W m^-2]
            if (use_live_lw) {
                const SolverReal lwd_s = static_cast<SolverReal>(lw_dn_v);
                const SolverReal sig_s = static_cast<SolverReal>(sigma_sb);
                if (use_canopy) {
                    // 3D boreal conifer canopy self-trapping (mutual crown/branch LW interception, Bonan 2019 / SVS)
                    const SolverReal svf_for = SolverReal(1.0) - SolverReal(0.22) * static_cast<SolverReal>(forest_val);
                    const SolverReal q_lw_vg = fc_s * em_veg * em_g * sig_s * (tv2 * tv2 - tg2 * tg2);
                    const SolverReal t_mid = SolverReal(0.5) * (t_veg_cur + t_gnd_cur);
                    const SolverReal g_lw_vg = SolverReal(4.0) * fc_s * em_veg * em_g * sig_s * t_mid * t_mid * t_mid;
                    lw_net_veg = fc_s * em_veg * svf_for * (lwd_s - sig_s * tv2 * tv2);
                    lw_net_gnd = f_sky_gnd * em_g * svf_urb * (lwd_s - sig_s * tg2 * tg2);
                    d_lw_veg   = SolverReal(4.0) * fc_s * em_veg * svf_for * sig_s * t_veg_cur * t_veg_cur * t_veg_cur;
                    d_lw_gnd   = SolverReal(4.0) * f_sky_gnd * em_g * svf_urb * sig_s * t_gnd_cur * t_gnd_cur * t_gnd_cur;
                    // Within-canopy turbulent coupling (tall forest elevated vs short herbaceous canopy tight to ground)
                    const SolverReal u_can  = Kokkos::max(SolverReal(0.30), SolverReal(0.35) * static_cast<SolverReal>(tf_veg.ustar));
                    const SolverReal ch_ac  = SolverReal(0.004) * static_cast<SolverReal>(forest_val) +
                                              SolverReal(0.045) * (SolverReal(1.0) - static_cast<SolverReal>(forest_val));
                    const SolverReal g_h_vg = fc_s * static_cast<SolverReal>(rho1) * static_cast<SolverReal>(phys::cp) *
                                              ch_ac * u_can;
                    g_vg = g_lw_vg + g_h_vg;
                    q_vg_cur = q_lw_vg + g_h_vg * (t_veg_cur - t_gnd_cur);
                } else {
                    lw_net_gnd = em_g * svf_urb * (lwd_s - sig_s * tg2 * tg2);
                    d_lw_gnd   = SolverReal(4.0) * em_g * svf_urb * sig_s * t_gnd_cur * t_gnd_cur * t_gnd_cur;
                }
            } else if (use_canopy) {
                const SolverReal lwn_tot = static_cast<SolverReal>(r_net_cached) - static_cast<SolverReal>(sw_net_v);
                lw_net_veg = fc_s * lwn_tot;
                lw_net_gnd = (SolverReal(1.0) - fc_s) * lwn_tot;
                const SolverReal u_can  = Kokkos::max(SolverReal(0.30), SolverReal(0.35) * static_cast<SolverReal>(tf_veg.ustar));
                const SolverReal ch_ac  = SolverReal(0.004) * static_cast<SolverReal>(forest_val) +
                                          SolverReal(0.045) * (SolverReal(1.0) - static_cast<SolverReal>(forest_val));
                const SolverReal g_h_vg = fc_s * static_cast<SolverReal>(rho1) * static_cast<SolverReal>(phys::cp) *
                                          ch_ac * u_can;
                g_vg = g_h_vg;
                q_vg_cur = g_h_vg * (t_veg_cur - t_gnd_cur);
            }

            // Linearized turbulent feedback derivatives on canopy and ground diagonals (nvcc-clean)
            const SolverReal w_gnd_atm = SolverReal(1.0) - fc_s;
            const SolverReal g_fb_gnd = Kokkos::max(
                SolverReal(0.0),
                d_lw_gnd + w_gnd_atm * compute_turb_feedback_deriv(
                               t_gnd_cur, t_gnd_r, tf_gnd.ch, tf_gnd.beta_eff, gnd_is_snow,
                               z1, u1_spd, thv1, qv1, rho1, p1, pi1_v));
            const SolverReal g_fb_veg =
                use_canopy
                    ? Kokkos::max(
                          SolverReal(0.0),
                          d_lw_veg + fc_s * compute_turb_feedback_deriv(
                                         t_veg_cur, t_veg_r, tf_veg.ch, tf_veg.beta_eff, gnd_is_snow,
                                         z1_veg, u1_spd, thv1, qv1, rho1, p1, pi1_v))
                    : SolverReal(0.0);

            // Soil thermal properties (per-layer k_lay/c_lay + C^1-smooth USDA freeze-thaw + urban inertia)
            const SolverReal dz_soil[4] = {0.10, 0.30, 0.60, 1.00};
            SolverReal q_moist = SolverReal(0.28);
            if constexpr (has_qsoil0) {
                const Real qs0 = col.q_soil0();
                if (qs0 > Real(0.0)) {
                    q_moist = Kokkos::max(SolverReal(0.05), Kokkos::min(SolverReal(0.45), static_cast<SolverReal>(qs0)));
                }
            }
            const SolverReal q_norm = (q_moist - SolverReal(0.05)) / SolverReal(0.40);
            const SolverReal k_soil_leg = SolverReal(1.30) + SolverReal(0.75) * q_norm;
            const SolverReal c_vol_leg  = SolverReal(2.20e6) + SolverReal(0.65e6) * q_norm;
            SolverReal k_lay[4];
            SolverReal c_lay[4];
            Real t_soil_safe_arr[4];
            for (int l = 0; l < 4; ++l) {
                const Real t_soil_l = col.t_soil(l);
                t_soil_safe_arr[l] = (Kokkos::isfinite(t_soil_l) && t_soil_l > Real(150.0) && t_soil_l < Real(360.0))
                                         ? t_soil_l
                                         : t_gnd_r;
                SolverReal q_l = q_moist;
                if constexpr (has_qsoil_mut) {
                    const Real ql_raw = col.q_soil(l);
                    if (Kokkos::isfinite(ql_raw) && ql_raw > Real(0.0)) {
                        q_l = Kokkos::max(SolverReal(0.05), Kokkos::min(SolverReal(0.45), static_cast<SolverReal>(ql_raw)));
                    }
                }
                if (use_usda) {
                    k_lay[l] = usda_soil_thermal_k(q_l, t_soil_safe_arr[l], sp);
                    const SolverReal u_ft = Kokkos::max(
                        SolverReal(0.0),
                        Kokkos::min(SolverReal(1.0), (static_cast<SolverReal>(t_soil_safe_arr[l]) - SolverReal(271.15)) / SolverReal(2.0)));
                    const SolverReal f_liq_ft = u_ft * u_ft * (SolverReal(3.0) - SolverReal(2.0) * u_ft);
                    const SolverReal df_dT_ft = SolverReal(3.0) * u_ft * (SolverReal(1.0) - u_ft);
                    c_lay[l] = static_cast<SolverReal>(sp.c_dry) +
                               (SolverReal(4.184e6) * f_liq_ft + SolverReal(1.93e6) * (SolverReal(1.0) - f_liq_ft)) * q_l +
                               SolverReal(1000.0) * static_cast<SolverReal>(phys::Lf) * q_l * df_dT_ft;
                } else {
                    k_lay[l] = k_soil_leg;
                    c_lay[l] = c_vol_leg;
                }
                if (use_urban) {
                    const SolverReal fu_s = static_cast<SolverReal>(f_urb);
                    k_lay[l] = (SolverReal(1.0) - fu_s) * k_lay[l] + fu_s * SolverReal(1.85);
                    c_lay[l] = (SolverReal(1.0) - fu_s) * c_lay[l] + fu_s * SolverReal(2.40e6);
                }
            }

            // Build unified tridiagonal system of size N in {5, 6, 7}
            const int idx_veg   = 0;
            const int idx_gnd   = use_canopy ? 1 : 0;
            const int idx_sn1   = idx_gnd + 1;
            const int idx_soil0 = use_snow_2layer ? (idx_gnd + 2) : (idx_gnd + 1);
            const int n_sys     = idx_soil0 + 4;

            SolverReal a[7] = {0, 0, 0, 0, 0, 0, 0};
            SolverReal b[7] = {0, 0, 0, 0, 0, 0, 0};
            SolverReal c[7] = {0, 0, 0, 0, 0, 0, 0};
            SolverReal d[7] = {0, 0, 0, 0, 0, 0, 0};

            // Downward daytime surface-crust / understory-litter thermal resistance & moisture-gated
            // daytime skin heat-capacity gate: activates once total net radiation turns positive after
            // sunrise OR when t_gnd > t_soil0, staying identically 0.0 at night (R_net <= 0 && t_gnd <= t_soil0)
            // and identically 0.0 on arid desert soils (Se_fc <= 0.15).
            const SolverReal rn_sfc_cur = (sw_net_veg + lw_net_veg) + (sw_net_gnd + lw_net_gnd);
            const SolverReal s_rn_day = (rn_sfc_cur > SolverReal(0.0))
                                            ? Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                                          rn_sfc_cur / SolverReal(45.0)))
                                            : SolverReal(0.0);
            const SolverReal s_day = Kokkos::max(
                s_rn_day,
                Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                            (t_gnd_cur - static_cast<SolverReal>(t_soil0_safe)) / SolverReal(2.5))));
            const SolverReal f_skin_day = soil_moist_skin_gate(q_moist, sp) * s_day;

            // Row for canopy T_veg (if active)
            SolverReal c_veg = SolverReal(0.0);
            SolverReal f_veg_atm0 = SolverReal(0.0);
            if (use_canopy) {
                // Physical canopy thermal heat capacity distinguishing herbaceous foliage (30 -> 18 kJ/m^2/K
                // under moist daytime warming), leaf-off winter deciduous trunks (scaled by radiative f_for_rad),
                // and evergreen boreal conifer woody+needle biomass (+7.5e4 * f_for_rad untouched).
                const Real g_pos_c = (gvf_val > Real(0.0)) ? Kokkos::min(Real(0.95), gvf_val) : Real(0.0);
                const Real f_for_rad_c = (gvf_val >= Real(0.0) && g_pos_c < forest_val)
                                             ? (g_pos_c + Real(0.35) * (forest_val - g_pos_c))
                                             : forest_val;
                const SolverReal c_veg_herb = SolverReal(3.0e4) - f_skin_day * (SolverReal(3.0e4) - SolverReal(1.8e4));
                c_veg = Kokkos::max(SolverReal(3.0e3) * fc_s,
                                    fc_s * (c_veg_herb + SolverReal(7.5e4) * static_cast<SolverReal>(f_for_rad_c)));
                f_veg_atm0 = sw_net_veg + lw_net_veg -
                             fc_s * (static_cast<SolverReal>(tf_veg.hfx) + static_cast<SolverReal>(tf_veg.lhfx));
                // Residual nonlinear LW offset (q_vg_cur - g_vg*(T_veg - T_gnd)) is symmetric between veg & gnd!
                const SolverReal q_vg_res = q_vg_cur - g_vg * (t_veg_cur - t_gnd_cur);
                a[idx_veg] = SolverReal(0.0);
                c[idx_veg] = -dt_s * g_vg / c_veg;
                b[idx_veg] = SolverReal(1.0) + dt_s * (g_vg + g_fb_veg) / c_veg;
                d[idx_veg] = t_veg_cur + dt_s * (f_veg_atm0 - q_vg_res + g_fb_veg * t_veg_cur) / c_veg;
            }

            // Ground / top-snow-crust row (idx_gnd) and optional bulk-snow row (idx_sn1)
            const SolverReal qf_urb = use_urban ? compute_urban_qf(f_urb, t_air_safe) : SolverReal(0.0);
            const SolverReal f_gnd_atm0 = sw_net_gnd + lw_net_gnd + qf_urb -
                                          w_gnd_atm * (static_cast<SolverReal>(tf_gnd.hfx) + static_cast<SolverReal>(tf_gnd.lhfx));
            const SolverReal q_vg_res = use_canopy ? (q_vg_cur - g_vg * (t_veg_cur - t_gnd_cur)) : SolverReal(0.0);

            SolverReal c_gnd = SolverReal(1.10e5);
            SolverReal g_gnd_dn = SolverReal(0.0);
            SolverReal g_sn1_soil = SolverReal(0.0);
            const SolverReal fs_s = static_cast<SolverReal>(f_snow);
            const SolverReal w_gnd_can = use_canopy ? Kokkos::max(SolverReal(0.15), SolverReal(1.0) - fc_s) : SolverReal(1.0);
            const SolverReal g_clamped = (gvf_val >= Real(0.0))
                                             ? static_cast<SolverReal>(Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val)))
                                             : SolverReal(-1.0);
            // Bare-soil skin thermal inertia (4.8e4 -> 1.8e4 J/m^2/K under moist daytime warming),
            // scaled consistently with open ground fraction (1 - f_can)
            const SolverReal c_bare_0   = SolverReal(4.8e4) - f_skin_day * (SolverReal(4.8e4) - SolverReal(1.8e4));
            const SolverReal c_bare_nat = use_canopy
                                              ? c_bare_0
                                              : ((g_clamped >= SolverReal(0.0))
                                                     ? (c_bare_0 + SolverReal(2.5e4) * g_clamped)
                                                     : SolverReal(1.10e5));
            const SolverReal c_bare_eff = use_urban
                                              ? ((SolverReal(1.0) - static_cast<SolverReal>(f_urb)) * c_bare_nat +
                                                 static_cast<SolverReal>(f_urb) * SolverReal(8.8e4))
                                              : c_bare_nat;
            const SolverReal r_soil0 = SolverReal(0.5) * dz_soil[0] / k_lay[0];
            const SolverReal pi_sfc_l = static_cast<SolverReal>(pi1_v) +
                                        (static_cast<SolverReal>(g_r) /
                                         (static_cast<SolverReal>(phys::cp) * Kokkos::max(SolverReal(150.0), static_cast<SolverReal>(thv1)))) *
                                        static_cast<SolverReal>(Kokkos::max(Real(5.0), z1));
            const SolverReal dth_sk = static_cast<SolverReal>(th1) - t_gnd_cur / pi_sfc_l;
            const SolverReal s_stab = Kokkos::max(SolverReal(0.0), Kokkos::min(SolverReal(1.0),
                                      (dth_sk + SolverReal(0.5)) / SolverReal(2.0)));
            const SolverReal r_skin_day =
                use_canopy
                    ? ((SolverReal(1.0) - fs_s) * s_day * (SolverReal(0.030) + SolverReal(0.028) * fc_s))
                    : ((SolverReal(1.0) - fs_s) * s_day *
                       (SolverReal(0.026) + SolverReal(0.016) * Kokkos::max(SolverReal(0.0), g_clamped)));
            const SolverReal r_skin_ngt = (g_clamped >= SolverReal(0.0) || use_usda)
                                              ? ((SolverReal(1.0) - fs_s) * (SolverReal(1.0) - s_day) *
                                                 s_stab * SolverReal(0.040))
                                              : SolverReal(0.0);
            // When 2-source canopy is active, canopy insulation is already resolved by T_veg;
            // avoid double-counting vegetation resistance in bare-ground r_skin_nat.
            const SolverReal r_skin_nat =
                use_canopy
                    ? ((SolverReal(1.0) - fs_s) * (SolverReal(0.002) + SolverReal(0.003) * s_stab) +
                       r_skin_day + r_skin_ngt)
                    : ((g_clamped >= SolverReal(0.0))
                           ? ((SolverReal(1.0) - fs_s) * ((SolverReal(0.002) + SolverReal(0.003) * g_clamped) +
                                                          (SolverReal(0.003) + SolverReal(0.005) * g_clamped) * s_stab) +
                              r_skin_day + r_skin_ngt)
                           : ((SolverReal(1.0) - fs_s) * (SolverReal(0.003) + SolverReal(0.005) * s_stab) +
                              r_skin_day + r_skin_ngt));
            SolverReal r_skin_bare = use_urban
                                               ? ((SolverReal(1.0) - static_cast<SolverReal>(f_urb)) * r_skin_nat +
                                                  static_cast<SolverReal>(f_urb) *
                                                      (SolverReal(0.036) + SolverReal(0.030) * s_day))
                                               : r_skin_nat;
            if constexpr (has_spp_r_skin) {
                const Real m_rs = col.spp_r_skin();
                if (m_rs != Real(1.0)) r_skin_bare *= static_cast<SolverReal>(m_rs);
            }
            const SolverReal g_bare_dn = SolverReal(1.0) / (r_soil0 + r_skin_bare);

            if (use_snow_2layer) {
                const SolverReal k_sn = snow_thermal_conductivity(static_cast<SolverReal>(rho_sn_val));
                const SolverReal dz_sn0 = Kokkos::max(SolverReal(0.005), m_sn0 / static_cast<SolverReal>(rho_sn_val));
                const SolverReal dz_sn1 = Kokkos::max(SolverReal(0.010), m_sn1 / static_cast<SolverReal>(rho_sn_val));
                const SolverReal c_sn0 = c_ice_s * m_sn0;
                const SolverReal c_sn1 = c_ice_s * m_sn1;
                // Cap effective diurnal skin-to-bulk conduction distance at 0.10 m and apply symmetric
                // M-matrix conductance floors (g_sn01 >= 2.2, g_sn1_s >= 1.4 W/m^2/K) to prevent
                // low-density early-winter snowpack over-insulation while conserving exact 2-layer enthalpy.
                const SolverReal dz_eff_01 = Kokkos::min(SolverReal(0.5) * (dz_sn0 + dz_sn1), SolverReal(0.10));
                const SolverReal g_sn01 = Kokkos::max(SolverReal(2.2), k_sn / dz_eff_01);
                const SolverReal r_sn1_half = Kokkos::min(SolverReal(0.5) * dz_sn1, SolverReal(0.15)) / k_sn;
                const SolverReal g_sn1_s = Kokkos::max(SolverReal(1.4), SolverReal(1.0) / (r_sn1_half + r_soil0));
                // Strict C^0 blend across partial snow cover (f_snow in [0.48, 1.0], equivalent to
                // 12..25 mm SWE on non-urban land) between exact series-equivalent 1-layer
                // (c_1l, 2*g_1l, 2*g_1l) at f_snow = 0.48 and pure 2-layer (c_sn0, g_sn01, g_sn1_s) at f_snow = 1.0.
                const SolverReal w_2l = Kokkos::max(
                    SolverReal(0.0),
                    Kokkos::min(SolverReal(1.0),
                                (fs_s - SolverReal(0.48)) / SolverReal(0.52)));
                if (w_2l >= SolverReal(0.999999)) {
                    c_gnd      = c_sn0;
                    g_gnd_dn   = g_sn01;
                    g_sn1_soil = g_sn1_s;
                } else {
                    const SolverReal c_snow_eff = Kokkos::min(SolverReal(6.5e4),
                                                              SolverReal(4.5e4) + SolverReal(250.0) * static_cast<SolverReal>(swe));
                    const SolverReal c_1l = w_gnd_can * ((SolverReal(1.0) - fs_s) * c_bare_eff + fs_s * c_snow_eff);
                    const SolverReal r_snow_1l = Kokkos::min(SolverReal(0.5) * static_cast<SolverReal>(d_snow_m), SolverReal(0.045)) / k_sn;
                    const SolverReal g_snow_1l = SolverReal(1.0) / (r_soil0 + r_snow_1l);
                    const SolverReal g_1l = (SolverReal(1.0) - fs_s) * g_bare_dn + fs_s * g_snow_1l;
                    c_gnd      = (SolverReal(1.0) - w_2l) * c_1l + w_2l * c_sn0;
                    g_gnd_dn   = (SolverReal(1.0) - w_2l) * (SolverReal(2.0) * g_1l) + w_2l * g_sn01;
                    g_sn1_soil = (SolverReal(1.0) - w_2l) * (SolverReal(2.0) * g_1l) + w_2l * g_sn1_s;
                }

                a[idx_gnd] = use_canopy ? (-dt_s * g_vg / c_gnd) : SolverReal(0.0);
                c[idx_gnd] = -dt_s * g_gnd_dn / c_gnd;
                b[idx_gnd] = SolverReal(1.0) + dt_s * (g_vg + g_gnd_dn + g_fb_gnd) / c_gnd;
                d[idx_gnd] = t_gnd_cur + dt_s * (f_gnd_atm0 + q_vg_res + g_fb_gnd * t_gnd_cur) / c_gnd;

                a[idx_sn1] = -dt_s * g_gnd_dn / c_sn1;
                c[idx_sn1] = -dt_s * g_sn1_soil / c_sn1;
                b[idx_sn1] = SolverReal(1.0) + dt_s * (g_gnd_dn + g_sn1_soil) / c_sn1;
                d[idx_sn1] = t_sn1_cur;
            } else {
                const SolverReal c_snow_eff = Kokkos::min(SolverReal(6.5e4),
                                                          SolverReal(4.5e4) + SolverReal(250.0) * static_cast<SolverReal>(swe));
                c_gnd = w_gnd_can * ((SolverReal(1.0) - fs_s) * c_bare_eff + fs_s * c_snow_eff);
                const SolverReal k_sn_1l = snow_thermal_conductivity(static_cast<SolverReal>(rho_sn_val));
                const SolverReal r_snow  = Kokkos::min(SolverReal(0.5) * static_cast<SolverReal>(d_snow_m), SolverReal(0.045)) / k_sn_1l;
                const SolverReal g_snow_1l = SolverReal(1.0) / (r_soil0 + r_snow);
                g_gnd_dn = (SolverReal(1.0) - fs_s) * g_bare_dn + fs_s * g_snow_1l;
                g_sn1_soil = g_gnd_dn;

                a[idx_gnd] = use_canopy ? (-dt_s * g_vg / c_gnd) : SolverReal(0.0);
                c[idx_gnd] = -dt_s * g_gnd_dn / c_gnd;
                b[idx_gnd] = SolverReal(1.0) + dt_s * (g_vg + g_gnd_dn + g_fb_gnd) / c_gnd;
                d[idx_gnd] = t_gnd_cur + dt_s * (f_gnd_atm0 + q_vg_res + g_fb_gnd * t_gnd_cur) / c_gnd;
            }

            // Rows idx_soil0..idx_soil0+3: 4-layer soil column coupled conservatively (harmonic interface k)
            for (int l = 0; l < 4; ++l) {
                const int m = idx_soil0 + l;
                const SolverReal cap  = c_lay[l] * dz_soil[l];
                const SolverReal g_up = (l == 0) ? g_sn1_soil : (SolverReal(2.0) / (dz_soil[l - 1] / k_lay[l - 1] + dz_soil[l] / k_lay[l]));
                const SolverReal g_dn = (l < 3)  ? (SolverReal(2.0) / (dz_soil[l] / k_lay[l] + dz_soil[l + 1] / k_lay[l + 1])) : SolverReal(0.0);
                a[m] = -dt_s * g_up / cap;
                c[m] = -dt_s * g_dn / cap;
                b[m] = SolverReal(1.0) + dt_s * (g_up + g_dn) / cap;
                d[m] = static_cast<SolverReal>(t_soil_safe_arr[l]);
            }

            // Thomas algorithm (strictly diagonally dominant M-matrix -> zero pivoting, L-stable)
            for (int m = 1; m < n_sys; ++m) {
                const SolverReal mult = a[m] / b[m - 1];
                b[m] -= mult * c[m - 1];
                d[m] -= mult * d[m - 1];
            }
            SolverReal t_new[7] = {0, 0, 0, 0, 0, 0, 0};
            t_new[n_sys - 1] = d[n_sys - 1] / b[n_sys - 1];
            for (int m = n_sys - 2; m >= 0; --m) {
                t_new[m] = (d[m] - c[m] * t_new[m + 1]) / b[m];
            }

            // Exact implicit top net energy flux delivered to the column [W m^-2]
            if constexpr (has_flux_imp_cb) {
                const SolverReal f_top_imp = (f_gnd_atm0 - g_fb_gnd * (t_new[idx_gnd] - t_gnd_cur)) +
                                             (use_canopy ? (f_veg_atm0 - g_fb_veg * (t_new[idx_veg] - t_veg_cur)) : SolverReal(0.0));
                col.set_sfc_flux_imp(f_top_imp);
            }

            // Exact enthalpy- & mass-conserving 2-layer snow phase change (melt + refreezing + drainage + compaction)
            Real snow_runoff_mm = Real(0.0);
            if constexpr (has_snow_2layer) {
                if (use_snow_2layer && dt_r > Real(0.0)) {
                    const bool full_snow_step = (fs_s >= SolverReal(0.999));
                    SolverReal t_gnd_post = t_new[idx_gnd];
                    SolverReal t0_sn = full_snow_step ? t_gnd_post : Kokkos::min(t0_s, t_gnd_post);
                    SolverReal t1_sn = t_new[idx_sn1];

                    // 1. Melting pass (Layer 0 top crust -> Layer 1 bulk)
                    if (full_snow_step) {
                        if (t0_sn > t0_s && m_sn0 > SolverReal(0.0)) {
                            const SolverReal e_ex = c_ice_s * m_sn0 * (t0_sn - t0_s);
                            const SolverReal dm = Kokkos::min(m_sn0, e_ex / static_cast<SolverReal>(phys::Lf));
                            m_sn0 -= dm;
                            sn_liq += dm;
                            const SolverReal e_rem = e_ex - dm * static_cast<SolverReal>(phys::Lf);
                            if (m_sn0 > SolverReal(1.0e-9)) {
                                t0_sn = t0_s + e_rem / (c_ice_s * m_sn0);
                            } else {
                                m_sn0 = SolverReal(0.0);
                                t0_sn = t0_s;
                                if (m_sn1 > SolverReal(1.0e-9)) {
                                    t1_sn += e_rem / (c_ice_s * m_sn1);
                                } else {
                                    t_new[idx_soil0] += e_rem / (c_lay[0] * dz_soil[0]);
                                }
                            }
                        }
                    } else if (t_gnd_post > t0_s && (m_sn0 + m_sn1) > SolverReal(0.0)) {
                        // Partial / plowed-airport snowpack (f_snow < 0.999): embedded 0 C snow patches
                        // absorb transient step warming plus continuous excess atmospheric+conductive flux
                        // across effective snow-blanket area sqrt(f_s) (series-equivalent g_dn_eff preserves
                        // exact C^0 continuity across the 12 mm 1-layer/2-layer gate), capped unconditionally
                        // by c_gnd*(t_gnd_post - T0) so bare/plowed ground remains >= T0 and exact enthalpy holds.
                        const SolverReal t_melt_ref = Kokkos::max(t0_s, t_gnd_cur);
                        const SolverReal dt_warm    = Kokkos::max(SolverReal(0.0), t_gnd_post - t_melt_ref);
                        const SolverReal dt_above0  = t_gnd_post - t0_s;
                        const SolverReal f_melt_a   = Kokkos::min(SolverReal(1.0), Kokkos::sqrt(Kokkos::max(SolverReal(0.0), fs_s)));
                        const SolverReal g_dn_eff   = (g_gnd_dn * g_sn1_soil) /
                                                      Kokkos::max(SolverReal(1.0e-6), g_gnd_dn + g_sn1_soil);
                        const SolverReal g_patch    = Kokkos::min(SolverReal(35.0), g_fb_gnd + g_dn_eff);
                        const SolverReal q_sw_patch = (SolverReal(1.0) - fc_s) * fs_s *
                                                      (SolverReal(1.0) - static_cast<SolverReal>(alb_sn_age)) *
                                                      static_cast<SolverReal>(sw_dn_stom);
                        const SolverReal e_melt_req = Kokkos::min(
                            c_gnd * dt_above0,
                            fs_s * c_gnd * dt_warm + dt_s * (f_melt_a * g_patch * dt_above0 + q_sw_patch));
                        if (e_melt_req > SolverReal(0.0)) {
                            const SolverReal lf_s   = static_cast<SolverReal>(phys::Lf);
                            const SolverReal dm_req = e_melt_req / lf_s;
                            const SolverReal dm0    = Kokkos::min(m_sn0, dm_req);
                            m_sn0 -= dm0;
                            const SolverReal dm1    = Kokkos::min(m_sn1, Kokkos::max(SolverReal(0.0), dm_req - dm0));
                            m_sn1 -= dm1;
                            const SolverReal dm_tot = dm0 + dm1;
                            sn_liq += dm_tot;
                            t_gnd_post -= (dm_tot * lf_s) / c_gnd;
                            if (m_sn0 <= SolverReal(1.0e-9)) m_sn0 = SolverReal(0.0);
                            if (m_sn1 <= SolverReal(1.0e-9)) m_sn1 = SolverReal(0.0);
                            t0_sn = Kokkos::min(t0_s, t_gnd_post);
                        }
                    }
                    if (t1_sn > t0_s && m_sn1 > SolverReal(0.0)) {
                        const SolverReal e_ex = c_ice_s * m_sn1 * (t1_sn - t0_s);
                        const SolverReal dm = Kokkos::min(m_sn1, e_ex / static_cast<SolverReal>(phys::Lf));
                        m_sn1 -= dm;
                        sn_liq += dm;
                        const SolverReal e_rem = e_ex - dm * static_cast<SolverReal>(phys::Lf);
                        if (m_sn1 > SolverReal(1.0e-9)) {
                            t1_sn = t0_s + e_rem / (c_ice_s * m_sn1);
                        } else {
                            m_sn1 = SolverReal(0.0);
                            t1_sn = t0_s;
                            t_new[idx_soil0] += e_rem / (c_lay[0] * dz_soil[0]);
                        }
                    }

                    // 2. Refreezing pass (exact enthalpy conservation relative to T0 = 273.15 K!)
                    if (sn_liq > SolverReal(0.0) && t0_sn < t0_s && m_sn0 > SolverReal(0.0)) {
                        const SolverReal e_cold = c_ice_s * m_sn0 * (t0_s - t0_sn);
                        const SolverReal dm_frz = Kokkos::min(sn_liq, e_cold / static_cast<SolverReal>(phys::Lf));
                        t0_sn = t0_s + (c_ice_s * m_sn0 * (t0_sn - t0_s) + static_cast<SolverReal>(phys::Lf) * dm_frz) /
                                       (c_ice_s * (m_sn0 + dm_frz));
                        m_sn0 += dm_frz;
                        sn_liq -= dm_frz;
                    }
                    if (sn_liq > SolverReal(0.0) && t1_sn < t0_s && m_sn1 > SolverReal(0.0)) {
                        const SolverReal e_cold = c_ice_s * m_sn1 * (t0_s - t1_sn);
                        const SolverReal dm_frz = Kokkos::min(sn_liq, e_cold / static_cast<SolverReal>(phys::Lf));
                        t1_sn = t0_s + (c_ice_s * m_sn1 * (t1_sn - t0_s) + static_cast<SolverReal>(phys::Lf) * dm_frz) /
                                       (c_ice_s * (m_sn1 + dm_frz));
                        m_sn1 += dm_frz;
                        sn_liq -= dm_frz;
                    }

                    // 3. Sublimation / frost mass exchange with atmosphere (closed water cycle, incl. canopy snow sublimation)
                    const Real lhfx_subl_can = (use_canopy && gnd_is_snow && t_veg_r <= t0_r) ? (f_can * tf_veg.lhfx) : Real(0.0);
                    const SolverReal subl_raw = (w_gnd_atm * static_cast<SolverReal>(tf_gnd.lhfx) +
                                                 static_cast<SolverReal>(lhfx_subl_can)) * dt_s /
                                                static_cast<SolverReal>(phys::Ls);
                    SolverReal subl_act = SolverReal(0.0);
                    if (subl_raw > SolverReal(0.0)) {
                        const SolverReal m_avail = m_sn0 + m_sn1;
                        subl_act = Kokkos::min(m_avail, subl_raw);
                        const SolverReal take0 = Kokkos::min(m_sn0, subl_act);
                        m_sn0 -= take0;
                        m_sn1 -= (subl_act - take0);
                    } else if (subl_raw < SolverReal(0.0) && (m_sn0 + m_sn1) > SolverReal(0.0)) {
                        subl_act = subl_raw;  // Frost deposition onto top snow crust at t0_sn
                        m_sn0 += (-subl_act);
                    }
                    if constexpr (has_snow_subl_cb) {
                        col.add_snow_subl(static_cast<Real>(subl_act));
                    }

                    // 4. Conservative repartition back to canonical (m0_can, m1_can) split
                    const SolverReal swe_new = Kokkos::max(SolverReal(0.0), m_sn0 + m_sn1);
                    if (swe_new >= SolverReal(2.0)) {
                        const SolverReal m0_can = snow_layer0_mass(swe_new);
                        const SolverReal m1_can = swe_new - m0_can;
                        if (m0_can > m_sn0) {
                            const SolverReal dm = m0_can - m_sn0;
                            t0_sn = (m_sn0 * t0_sn + dm * t1_sn) / m0_can;
                        } else if (m0_can < m_sn0) {
                            const SolverReal dm = m_sn0 - m0_can;
                            t1_sn = (m_sn1 * t1_sn + dm * t0_sn) / m1_can;
                        }
                        m_sn0 = m0_can;
                        m_sn1 = m1_can;
                    }

                    // 5. Liquid water holding capacity (8% of solid SWE) & drainage runoff
                    const SolverReal liq_max = SolverReal(0.08) * swe_new;
                    const SolverReal runoff_s = Kokkos::max(SolverReal(0.0), sn_liq - liq_max);
                    sn_liq -= runoff_s;
                    snow_runoff_mm = static_cast<Real>(runoff_s);
                    if constexpr (has_snow_runoff_cb) {
                        col.add_snow_runoff(snow_runoff_mm);
                    }

                    // 6. Snowpack overburden + destructive thermal metamorphism densification (80..450 kg/m^3) & aging
                    swe = static_cast<Real>(swe_new);
                    col.snow_swe() = swe;
                    if (swe_new > SolverReal(1.0e-6)) {
                        const SolverReal t_bulk = (m_sn0 * t0_sn + m_sn1 * t1_sn) / swe_new;
                        const SolverReal t_sub  = Kokkos::max(SolverReal(0.0), t0_s - t_bulk);
                        const SolverReal rho_s  = static_cast<SolverReal>(rho_sn_val);
                        const SolverReal wet_mul = (sn_liq > SolverReal(0.01)) ? SolverReal(2.0) : SolverReal(1.0);
                        const SolverReal r_meta = wet_mul * SolverReal(2.778e-6) *
                                                  Kokkos::exp(-SolverReal(0.04) * t_sub -
                                                              SolverReal(0.046) * Kokkos::max(SolverReal(0.0), rho_s - SolverReal(150.0)));
                        // v5.3.8 P8-SFC1: Exact Anderson (1976) SI snow overburden viscosity 3.53e7 Pa s (= 3.6e6 * g)
                        const SolverReal r_over = (SolverReal(0.5) * static_cast<SolverReal>(phys::g) * swe_new) /
                                                  (SolverReal(3.53e7) * Kokkos::exp(SolverReal(0.08) * t_sub + SolverReal(0.021) * rho_s));
                        const SolverReal rho_new = Kokkos::max(SolverReal(80.0),
                                                               Kokkos::min(SolverReal(450.0),
                                                                           rho_s * Kokkos::exp(dt_s * (r_meta + r_over))));
                        col.rho_snow() = static_cast<Real>(rho_new);
                        const SolverReal warm_age = SolverReal(1.0) +
                                                    SolverReal(2.0) * Kokkos::max(SolverReal(0.0), (t0_sn - SolverReal(271.15)) / SolverReal(2.0));
                        col.snow_age_days() = sn_age + static_cast<Real>(warm_age * dt_s / SolverReal(86400.0));
                        col.snow_liq() = static_cast<Real>(sn_liq);
                        col.t_snow0()  = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(t0_s, t0_sn)));
                        col.t_snow1()  = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(t0_s, t1_sn)));
                        t_new[idx_gnd] = full_snow_step
                                             ? Kokkos::max(SolverReal(180.0), Kokkos::min(t0_s, t0_sn))
                                             : Kokkos::max(SolverReal(180.0),
                                                           Kokkos::min(SolverReal(340.0),
                                                                       (t_gnd_post > t0_s) ? t_gnd_post : t0_sn));
                    } else {
                        col.t_snow0()       = Real(-1.0);
                        col.t_snow1()       = Real(-1.0);
                        col.snow_liq()      = Real(0.0);
                        col.snow_age_days() = Real(0.0);
                        col.rho_snow()      = Real(100.0);
                        t_new[idx_gnd]      = full_snow_step ? t_new[idx_soil0] : Kokkos::max(t_new[idx_soil0], t_gnd_post);
                    }
                } else if (!use_snow_2layer && swe > Real(0.01) && t_new[idx_gnd] > t0_s) {
                    const SolverReal lf_s = static_cast<SolverReal>(phys::Lf);
                    const bool partial_1l = (fs_s < SolverReal(0.999));
                    if (partial_1l) {
                        const SolverReal t_melt_ref = Kokkos::max(t0_s, t_gnd_cur);
                        const SolverReal dt_warm    = Kokkos::max(SolverReal(0.0), t_new[idx_gnd] - t_melt_ref);
                        const SolverReal dt_above0  = t_new[idx_gnd] - t0_s;
                        const SolverReal f_melt_a   = Kokkos::min(SolverReal(1.0), Kokkos::sqrt(Kokkos::max(SolverReal(0.0), fs_s)));
                        const SolverReal g_patch    = Kokkos::min(SolverReal(35.0), g_fb_gnd + g_gnd_dn);
                        const SolverReal q_sw_patch = (SolverReal(1.0) - fc_s) * fs_s *
                                                      (SolverReal(1.0) - static_cast<SolverReal>(alb_sn_age)) *
                                                      static_cast<SolverReal>(sw_dn_stom);
                        const SolverReal excess_e   = Kokkos::min(
                            c_gnd * dt_above0,
                            fs_s * c_gnd * dt_warm + dt_s * (f_melt_a * g_patch * dt_above0 + q_sw_patch));
                        if (excess_e > SolverReal(0.0)) {
                            const SolverReal dm = Kokkos::min(static_cast<SolverReal>(swe), excess_e / lf_s);
                            swe = Kokkos::max(Real(0.0), static_cast<Real>(static_cast<SolverReal>(swe) - dm));
                            t_new[idx_gnd] -= (dm * lf_s) / c_gnd;
                            col.snow_swe() = swe;
                        }
                    } else {
                        const SolverReal excess_e = (t_new[idx_gnd] - t0_s) * c_gnd;
                        const SolverReal melt_mm  = excess_e / lf_s;
                        if (melt_mm >= static_cast<SolverReal>(swe)) {
                            const SolverReal swe_prev = static_cast<SolverReal>(swe);
                            swe = Real(0.0);
                            t_new[idx_gnd] = t0_s + (excess_e - swe_prev * lf_s) / c_gnd;
                        } else {
                            swe -= static_cast<Real>(melt_mm);
                            t_new[idx_gnd] = t0_s;
                        }
                        col.snow_swe() = swe;
                    }
                }
            } else if (swe > Real(0.01) && t_new[idx_gnd] > t0_s) {
                const SolverReal excess_e = (t_new[idx_gnd] - t0_s) * c_gnd;
                const SolverReal melt_mm  = excess_e / static_cast<SolverReal>(phys::Lf);
                if (melt_mm >= static_cast<SolverReal>(swe)) {
                    const SolverReal swe_prev = static_cast<SolverReal>(swe);
                    swe = Real(0.0);
                    t_new[idx_gnd] = t0_s + (excess_e - swe_prev * static_cast<SolverReal>(phys::Lf)) / c_gnd;
                } else {
                    swe -= static_cast<Real>(melt_mm);
                    t_new[idx_gnd] = t0_s;
                }
                col.snow_swe() = swe;
            }

            const Real t_gnd_new = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(SolverReal(340.0), t_new[idx_gnd])));
            if constexpr (has_snow_2layer) {
                if (!use_snow_2layer) {
                    if (swe <= Real(1.0e-6)) {
                        col.t_snow0()       = Real(-1.0);
                        col.t_snow1()       = Real(-1.0);
                        col.snow_liq()      = Real(0.0);
                        col.snow_age_days() = Real(0.0);
                        col.rho_snow()      = Real(240.0);
                    } else {
                        const Real t_sn_sync = Kokkos::min(t0_r, t_gnd_new);
                        col.t_snow0() = t_sn_sync;
                        col.t_snow1() = t_sn_sync;
                    }
                }
            }
            Real t_veg_new = t_gnd_new;
            if constexpr (has_canopy) {
                if (use_canopy) {
                    t_veg_new = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(SolverReal(345.0), t_new[idx_veg])));
                    col.t_veg() = t_veg_new;
                } else {
                    col.t_veg() = t_gnd_new;
                }
            }
            for (int l = 0; l < 4; ++l) {
                col.t_soil(l) = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(SolverReal(340.0), t_new[idx_soil0 + l])));
            }

            // Composite land fluxes & T^4-weighted radiative skin temperature
            const Real hfx_land     = use_canopy ? (f_can * tf_veg.hfx     + (Real(1.0) - f_can) * tf_gnd.hfx)     : tf_gnd.hfx;
            const Real lhfx_land    = use_canopy ? (f_can * tf_veg.lhfx    + (Real(1.0) - f_can) * tf_gnd.lhfx)    : tf_gnd.lhfx;
            // v5.4.3 F4a: SBL-only ctopo stress inflation (1.0 in daytime CBL hfx >= 0, full ctopo
            // in nocturnal SBL hfx <= -8 W/m^2) paired with nocturnal-only u10 valley sheltering.
            const Real ctopo_tau    = nocturnal_ctopo_stress_factor(ctopo, hfx_land);
            const Real ctopo_sqrt   = (ctopo_tau > Real(1.0001)) ? Kokkos::sqrt(ctopo_tau) : Real(1.0);
            const Real cd_wspd_land = (use_canopy ? (f_can * tf_veg.cd_wspd + (Real(1.0) - f_can) * tf_gnd.cd_wspd) : tf_gnd.cd_wspd) * ctopo_tau;
            const Real us_land      = (use_canopy ? (f_can * tf_veg.ustar   + (Real(1.0) - f_can) * tf_gnd.ustar)   : tf_gnd.ustar) * ctopo_sqrt;
            const Real t2_land   = use_canopy ? (f_can * tf_veg.t2      + (Real(1.0) - f_can) * tf_gnd.t2)      : tf_gnd.t2;
            const Real q2_land   = use_canopy ? (f_can * tf_veg.q2      + (Real(1.0) - f_can) * tf_gnd.q2)      : tf_gnd.q2;
            // v5.4.1: Nocturnal-only valley sheltering on u10_fac (1.0 in daytime CBL hfx >= 0,
            // smoothly ramping to 1/sqrt(ctopo) in stable nocturnal SBL hfx < 0).
            const Real u10_land  = (use_canopy ? (f_can * tf_veg.u10_fac + (Real(1.0) - f_can) * tf_gnd.u10_fac)
                                               : tf_gnd.u10_fac) *
                                   nocturnal_ctopo_u10_shelter(ctopo, hfx_land);

            Real ts_l_new = t_gnd_new;
            if (use_canopy) {
                const SolverReal tv_n = static_cast<SolverReal>(t_veg_new);
                const SolverReal tg_n = static_cast<SolverReal>(t_gnd_new);
                const SolverReal tv4  = tv_n * tv_n * tv_n * tv_n;
                const SolverReal tg4  = tg_n * tg_n * tg_n * tg_n;
                const SolverReal w_v_lw = fc_s * em_veg * svf_for_c;
                const SolverReal w_g_lw = f_sky_gnd * em_g * svf_urb;
                const SolverReal em_tot = w_v_lw + w_g_lw;
                em_land_out = static_cast<Real>(em_tot);
                svf_land_out = Real(1.0);  // Both svf_for_c and svf_urb already folded into em_land_out
                const SolverReal t_rad4 = (w_v_lw * tv4 + w_g_lw * tg4) / Kokkos::max(SolverReal(0.1), em_tot);
                ts_l_new = static_cast<Real>(Kokkos::sqrt(Kokkos::sqrt(Kokkos::max(SolverReal(1.0e8), t_rad4))));
            }

            // Prognostic dew & canopy wetness reservoir w_dew (exact water conservation:
            // overnight lhfx < 0 accumulates into w_dew; morning lhfx > 0 evaporates w_dew first).
            Real evap_soil_land_mm = (!gnd_is_snow)
                                         ? (Kokkos::max(Real(0.0), lhfx_land) * dt_r / static_cast<Real>(phys::Lv))
                                         : Real(0.0);
            Real dew_drain_land_mm = Real(0.0);
            if constexpr (has_w_dew) {
                if (dt_r > Real(0.0) && !gnd_is_snow) {
                    if (lhfx_land < Real(0.0)) {
                        const Real dew_add_mm = (-lhfx_land) * dt_r / static_cast<Real>(phys::Lv);
                        const Real w_sum = w_dew_cur + dew_add_mm;
                        const Real w_new = Kokkos::min(w_dew_max, w_sum);
                        dew_drain_land_mm = Kokkos::max(Real(0.0), w_sum - w_new);
                        col.w_dew() = w_new;
                    } else if (w_dew_cur > Real(0.0)) {
                        const Real evap_dew_mm = Kokkos::min(w_dew_cur, evap_soil_land_mm);
                        col.w_dew() = Kokkos::max(Real(0.0), w_dew_cur - evap_dew_mm);
                        evap_soil_land_mm = Kokkos::max(Real(0.0), evap_soil_land_mm - evap_dew_mm);
                    }
                }
            }

            // Soil moisture bucket (with urban impervious runoff, snowmelt infiltration, & closed
            // warm sunlit snow-forest root-zone transpiration debit).
            if constexpr (has_qsoil_mut) {
                const Real f_imp = use_urban ? (Real(0.80) * f_urb) : Real(0.0);
                const Real rain_raw = (!use_snow_2layer) ? Kokkos::max(Real(0.0), d_precip_rain_mm) : Real(0.0);
                const Real water_in_raw = rain_raw + snow_runoff_mm;
                const Real urb_runoff = f_imp * water_in_raw;
                if constexpr (has_urban_runoff_cb) {
                    if (urb_runoff > Real(0.0)) col.add_urban_runoff(urb_runoff);
                }
                const Real infil_mm = (Real(1.0) - f_imp) * water_in_raw + dew_drain_land_mm;
                if ((dt_r > Real(0.0) || infil_mm > Real(0.0)) &&
                    ((!gnd_is_snow && t_gnd_new > t0_r) || infil_mm > Real(0.0)) &&
                    col.t_soil(0) > t0_r &&
                    col.q_soil(0) > Real(0.0) && col.q_soil(1) > Real(0.0)) {
                    update_soil_moisture_hydrology(col, sp, soil_cls, gvf_val, dt_r, infil_mm, evap_soil_land_mm);
                }
                // Close warm sunlit snow-forest water budget: debit unfrozen root-zone soil moisture
                // (preferentially 10-40 cm layer 1, then 0-10 cm layer 0) for canopy transpiration above snow.
                if (use_canopy && gnd_is_snow && t_veg_r > t0_r && tf_veg.lhfx > Real(0.0) && dt_r > Real(0.0)) {
                    SolverReal rem_mm = static_cast<SolverReal>(f_can * tf_veg.lhfx * dt_r) / static_cast<SolverReal>(phys::Lv);
                    const SolverReal q_wilt_s = static_cast<SolverReal>(sp.theta_wilt);
                    if (t_soil1_safe > t0_r && col.q_soil(1) > sp.theta_wilt) {
                        const SolverReal q1_s   = static_cast<SolverReal>(col.q_soil(1));
                        const SolverReal take1  = Kokkos::min(rem_mm, Kokkos::max(SolverReal(0.0), (q1_s - q_wilt_s) * SolverReal(300.0)));
                        col.q_soil(1) = static_cast<Real>(q1_s - take1 / SolverReal(300.0));
                        rem_mm -= take1;
                    }
                    if (rem_mm > SolverReal(0.0) && t_soil0_safe > t0_r && col.q_soil(0) > sp.theta_wilt) {
                        const SolverReal q0_s   = static_cast<SolverReal>(col.q_soil(0));
                        const SolverReal take0  = Kokkos::min(rem_mm, Kokkos::max(SolverReal(0.0), (q0_s - q_wilt_s) * SolverReal(100.0)));
                        col.q_soil(0) = static_cast<Real>(q0_s - take0 / SolverReal(100.0));
                        rem_mm -= take0;
                    }
                }
            }

            tot_hfx     += f_land * hfx_land;
            tot_lhfx    += f_land * lhfx_land;
            tot_cd_wspd += f_land * cd_wspd_land;
            tot_ustar   += f_land * us_land;
            tot_t2      += f_land * t2_land;
            tot_q2      += f_land * q2_land;
            tot_u10f    += f_land * u10_land;
            tot_tskin   += f_land * ts_l_new;
        }
    }

    col.hfx()    = tot_hfx;
    col.lhfx()   = tot_lhfx;
    col.ustar()  = tot_ustar;
    col.taux()   = -rho1 * tot_cd_wspd * u1_s;
    col.tauy()   = -rho1 * tot_cd_wspd * v1_s;
    col.t_skin() = tot_tskin;
    if constexpr (has_lw_ref) {
        if (use_live_lw) {
            Real em_sfc = f_land * em_land_out * svf_land_out + em_nonland_acc;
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
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real nu_air = Real(1.5e-5);
    constexpr bool has_qsoil0    = requires(const SurfaceColumnAccessor& c) { c.q_soil0(); };
    constexpr bool has_sw_down   = requires(const SurfaceColumnAccessor& c) { c.sw_down(); };
    constexpr bool has_sw_net    = requires(const SurfaceColumnAccessor& c) { c.sw_net(); };
    constexpr bool has_tskin_c   = requires(SurfaceColumnAccessor& c) { c.t_skin(); };
    constexpr bool has_t2m_ref   = requires(SurfaceColumnAccessor& c) { c.t2m() = Real(0.0); };
    constexpr bool has_q2m_ref   = requires(SurfaceColumnAccessor& c) { c.q2m() = Real(0.0); };
    constexpr bool has_gvf       = requires(const SurfaceColumnAccessor& c) { c.gvf(); };
    constexpr bool has_soil_type = requires(const SurfaceColumnAccessor& c) { c.soil_type(); };
    constexpr bool has_forest    = requires(const SurfaceColumnAccessor& c) { c.forest_frac(); };
    constexpr bool has_urban     = requires(const SurfaceColumnAccessor& c) { c.urban_frac(); };
    constexpr bool has_t_veg     = requires(const SurfaceColumnAccessor& c) { c.t_veg(); };
    constexpr bool has_t_snow0   = requires(const SurfaceColumnAccessor& c) { c.t_snow0(); };
    constexpr bool has_rho_snow  = requires(const SurfaceColumnAccessor& c) { c.rho_snow(); };
    constexpr bool has_lake_diag = requires(const SurfaceColumnAccessor& c) {
        c.lake_depth();
        c.lake_t_ml();
        c.lake_h_ice();
    };
    constexpr bool has_ctopo_drag = requires(const SurfaceColumnAccessor& c) { c.ctopo_drag(Real(1.0), Real(1.0)); };
    constexpr bool has_w_dew_r    = requires(const SurfaceColumnAccessor& c) { c.w_dew(); };
    constexpr bool has_emiss_r    = requires(const SurfaceColumnAccessor& c) { c.emiss_land(); };
    constexpr bool has_spp_z0     = requires(const SurfaceColumnAccessor& c) { c.spp_z0(); };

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

    const Real f_land    = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    const Real f_nonland = Kokkos::max(Real(0.0), Real(1.0) - f_land);
    Real lake_d_val = Real(0.0);
    if constexpr (has_lake_diag) {
        const Real raw_ld = col.lake_depth();
        if (Kokkos::isfinite(raw_ld) && raw_ld > Real(0.0)) lake_d_val = raw_ld;
    }
    const bool use_lake = has_lake_diag && (lake_d_val > Real(0.1)) && (f_nonland > Real(1.0e-4));

    Real eff_ice_frac = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac()));
    if constexpr (has_lake_diag) {
        if (use_lake) {
            const Real raw_hi = col.lake_h_ice();
            if (Kokkos::isfinite(raw_hi) && raw_hi >= Real(0.0)) {
                eff_ice_frac = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw_hi / Real(0.10)));
            }
        }
    }
    const Real f_ice = f_nonland * eff_ice_frac;
    const Real f_wat = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    const Real us_prev = Kokkos::max(Real(0.05), col.ustar());

    Real tot_u10f = Real(0.0);
    Real tot_t2   = Real(0.0);
    Real tot_q2   = Real(0.0);
    Real ts_w_ref = t0_r;
    Real ts_i_ref = t0_r;

    if (f_wat > Real(1.0e-4)) {
        const Real z0_w = Kokkos::min(Real(2.85e-3),
                                      Kokkos::max(Real(1.5e-4),
                                                  Real(0.11) * nu_air / us_prev + Real(0.018) * us_prev * us_prev / g_r));
        const Real rr_w = Kokkos::max(Real(1.0e-3), z0_w * us_prev / nu_air);
        const Real z0h_w = Kokkos::max(Real(1.0e-6),
                                       Kokkos::min(Real(1.1e-4), Real(5.5e-5) * Kokkos::pow(rr_w, Real(-0.6))));
        Real raw_tw = col.sst();
        if constexpr (has_lake_diag) {
            if (use_lake && Kokkos::isfinite(col.lake_t_ml()) && col.lake_t_ml() >= Real(200.0)) {
                raw_tw = col.lake_t_ml();
            }
        }
        ts_w_ref = Kokkos::isfinite(raw_tw) ? Kokkos::max(Real(265.0), Kokkos::min(Real(320.0), raw_tw)) : t0_r;
        const TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                              ts_w_ref, z0_w, z0h_w, Real(1.0), false);
        tot_u10f += f_wat * tf.u10_fac;
        tot_t2   += f_wat * tf.t2;
        tot_q2   += f_wat * tf.q2;
    }

    if (f_ice > Real(1.0e-4)) {
        const Real raw_ti = col.t_ice();
        ts_i_ref = Kokkos::isfinite(raw_ti) ? Kokkos::max(Real(200.0), Kokkos::min(t0_r, raw_ti)) : t0_r;
        const TileFlux tf = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                              ts_i_ref, Real(0.003), Real(0.001), Real(1.0), true);
        tot_u10f += f_ice * tf.u10_fac;
        tot_t2   += f_ice * tf.t2;
        tot_q2   += f_ice * tf.q2;
    }

    if (f_land > Real(1.0e-4)) {
        const Real swe = Kokkos::max(Real(0.0), col.snow_swe());
        Real f_urb = Real(0.0);
        if constexpr (has_urban) {
            const Real raw_u = col.urban_frac();
            if (Kokkos::isfinite(raw_u)) f_urb = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw_u));
        }
        const bool use_urban = (f_urb > Real(1.0e-4));
        const Real f_snow_raw = Kokkos::min(Real(1.0), swe / snow_full_cover_swe());
        const Real f_snow = use_urban ? (f_snow_raw * (Real(1.0) - Real(0.5) * f_urb)) : f_snow_raw;
        Real rho_sn = Real(200.0);
        if constexpr (has_rho_snow) {
            const Real raw_r = col.rho_snow();
            if (Kokkos::isfinite(raw_r) && raw_r >= Real(50.0)) rho_sn = Kokkos::max(Real(80.0), Kokkos::min(Real(450.0), raw_r));
        }
        const Real d_snow_m = (swe > Real(0.0)) ? (swe / rho_sn) : Real(0.0);

        Real qs0_val = Real(0.0);
        if constexpr (has_qsoil0) qs0_val = col.q_soil0();
        Real gvf_val = Real(-1.0);
        if constexpr (has_gvf) gvf_val = col.gvf();
        Real forest_val = Real(0.0);
        if constexpr (has_forest) {
            const Real raw_f = col.forest_frac();
            if (Kokkos::isfinite(raw_f)) forest_val = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw_f));
        }
        int soil_cls = 0;
        if constexpr (has_soil_type) soil_cls = col.soil_type();
        const UsdaSoilProps sp = usda_soil_props(soil_cls);
        Real sw_dn_stom = Real(0.0);
        constexpr bool has_sw_any = has_sw_down || has_sw_net;
        if constexpr (has_sw_any) {
            if constexpr (has_sw_down) {
                const Real raw_swd = col.sw_down();
                if (Kokkos::isfinite(raw_swd) && raw_swd > Real(0.0)) {
                    sw_dn_stom = raw_swd;
                } else if constexpr (has_sw_net) {
                    const Real raw_swn = col.sw_net();
                    if (Kokkos::isfinite(raw_swn)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swn * Real(1.25));
                }
            } else {
                const Real raw_swn = col.sw_net();
                if (Kokkos::isfinite(raw_swn)) sw_dn_stom = Kokkos::max(Real(0.0), raw_swn * Real(1.25));
            }
        }

        const Real f_can_raw = has_t_veg ? compute_canopy_cover(gvf_val, forest_val, d_snow_m) : Real(0.0);
        const Real f_can = use_urban ? (f_can_raw * (Real(1.0) - f_urb)) : f_can_raw;
        const bool use_canopy = has_t_veg && (f_can > Real(0.01));

        const bool use_v5_z0sn = (gvf_val >= Real(0.0) || (soil_cls >= 1 && soil_cls <= 12) ||
                                  use_canopy || use_urban || (has_t_snow0 && swe >= snow_2layer_min_swe()));
        Real z0_land_eff = col.z0_land();
        if constexpr (has_spp_z0) {
            const Real m_z0 = col.spp_z0();
            if (m_z0 != Real(1.0)) z0_land_eff = Kokkos::max(Real(1.0e-4), z0_land_eff * m_z0);
        }
        const Real z0_snow = compute_z0_snow(z0_land_eff, forest_val, use_v5_z0sn);
        Real z0_eff = (Real(1.0) - f_snow) * z0_land_eff + f_snow * z0_snow;
        if (use_urban) {
            z0_eff = Kokkos::max(z0_eff, (Real(1.0) - f_urb) * z0_eff + f_urb * Real(0.40));
        }
        const Real z0h_eff = compute_land_z0h(
            z0_eff, f_snow, us_prev, use_v5_z0sn, use_canopy ? Real(0.0) : forest_val,
            use_urban ? f_urb : Real(0.0));

        const Real t_air_safe_r = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), th1 * pi1_v));
        const Real t_soil0_raw_r = col.t_soil(0);
        const Real t_soil0_safe_r =
            (Kokkos::isfinite(t_soil0_raw_r) && t_soil0_raw_r > Real(150.0) && t_soil0_raw_r < Real(360.0))
                ? t_soil0_raw_r
                : t_air_safe_r;
        Real ts_l = t_soil0_safe_r;
        if constexpr (has_tskin_c) {
            const Real ts_c = col.t_skin();
            if (f_land > Real(0.01) && Kokkos::isfinite(ts_c)) {
                Real ts_l_rec = (f_land > Real(0.99))
                                    ? ts_c
                                    : ((ts_c - f_wat * ts_w_ref - f_ice * ts_i_ref) / f_land);
                if (f_land <= Real(0.99)) {
                    const Real ts_lo = Kokkos::min(t_soil0_safe_r, t_air_safe_r) - Real(15.0);
                    const Real ts_hi = Kokkos::max(t_soil0_safe_r, t_air_safe_r) + Real(20.0);
                    ts_l_rec = Kokkos::max(ts_lo, Kokkos::min(ts_hi, ts_l_rec));
                }
                if (ts_l_rec > Real(180.0) && ts_l_rec < Real(350.0)) ts_l = ts_l_rec;
            }
        }
        const bool use_snow_2layer_r = has_t_snow0 && (swe >= snow_2layer_min_swe()) &&
                                       (!use_urban || f_snow >= Real(0.48));
        const bool full_snow_2l_r    = use_snow_2layer_r && (f_snow >= Real(0.999));
        if constexpr (has_t_snow0) {
            if (full_snow_2l_r && Kokkos::isfinite(col.t_snow0()) && col.t_snow0() > Real(150.0)) {
                ts_l = col.t_snow0();
            }
        }
        if constexpr (has_t_veg) {
            if (use_canopy && !full_snow_2l_r) {
                const Real raw_tv = col.t_veg();
                if (Kokkos::isfinite(raw_tv) && raw_tv > Real(150.0) && raw_tv < Real(360.0)) {
                    constexpr SolverReal em_v_r = SolverReal(0.97);
                    Real em_land_v_r = Real(0.96);
                    if constexpr (has_emiss_r) {
                        const Real raw_em = col.emiss_land();
                        if (Kokkos::isfinite(raw_em) && raw_em > Real(0.5) && raw_em <= Real(1.0)) {
                            em_land_v_r = raw_em;
                        }
                    }
                    const Real f_snow_em_r = Kokkos::max(Real(0.0), (f_snow - Real(0.2)) / Real(0.8));
                    const Real em_land_eff_r =
                        em_land_v_r + f_snow_em_r * Kokkos::max(Real(0.0), Real(0.985) - em_land_v_r);
                    const SolverReal em_g_r = static_cast<SolverReal>(em_land_eff_r);
                    const SolverReal fc_r = static_cast<SolverReal>(f_can);
                    const SolverReal svf_f_r = SolverReal(1.0) - SolverReal(0.22) * static_cast<SolverReal>(forest_val);
                    const SolverReal svf_u_r = use_urban ? (SolverReal(1.0) - SolverReal(0.10) * static_cast<SolverReal>(f_urb)) : SolverReal(1.0);
                    const SolverReal f_sky_r = SolverReal(1.0) - fc_r * em_v_r;
                    const SolverReal w_v_r = fc_r * em_v_r * svf_f_r;
                    const SolverReal w_g_r = f_sky_r * em_g_r * svf_u_r;
                    const SolverReal em_tot_r = w_v_r + w_g_r;
                    const SolverReal ts_s = static_cast<SolverReal>(ts_l);
                    const SolverReal tv_s = static_cast<SolverReal>(raw_tv);
                    const SolverReal tg4 = (em_tot_r * ts_s * ts_s * ts_s * ts_s - w_v_r * tv_s * tv_s * tv_s * tv_s) /
                                           Kokkos::max(SolverReal(0.05), w_g_r);
                    if (tg4 > SolverReal(1.0e8)) {
                        ts_l = static_cast<Real>(Kokkos::max(SolverReal(180.0), Kokkos::min(SolverReal(350.0), Kokkos::sqrt(Kokkos::sqrt(tg4)))));
                    }
                }
            }
        }
        const bool clamp_snow_r = has_t_snow0 ? (f_snow >= Real(0.999)) : (f_snow > Real(0.50));
        if (clamp_snow_r && ts_l > t0_r) {
            ts_l = t0_r;
        }

        const Real w_dew_max_r = dew_reservoir_max_mm(f_urb);
        Real w_dew_cur_r = Real(0.0);
        if constexpr (has_w_dew_r) {
            const Real raw_wd = col.w_dew();
            if (Kokkos::isfinite(raw_wd) && raw_wd > Real(0.0)) {
                w_dew_cur_r = Kokkos::min(w_dew_max_r, raw_wd);
            }
        }
        const Real beta_dew_r = (w_dew_cur_r > Real(0.0) && f_snow < Real(0.5))
                                    ? Kokkos::min(Real(1.0), w_dew_cur_r / Kokkos::max(Real(0.05), w_dew_max_r))
                                    : Real(0.0);

        const Real beta_gnd_nat_r = compute_land_beta_evap(
            col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, has_sw_any, f_snow,
            use_canopy ? Real(0.0) : gvf_val, sp.theta_wilt, sp.theta_fc, ts_l,
            sp.theta_sat, t_soil0_safe_r);
        Real beta_gnd = beta_gnd_nat_r;
        if (use_urban) {
            const Real beta_urb_b = compute_urban_beta_base(
                qs0_val, has_qsoil0, sp.theta_wilt, sp.theta_fc, f_urb, sw_dn_stom, has_sw_any);
            beta_gnd = (Real(1.0) - f_urb) * beta_gnd + f_urb * beta_urb_b;
        }
        if (beta_dew_r > Real(0.0)) {
            beta_gnd = beta_dew_r + (Real(1.0) - beta_dew_r) * beta_gnd;
        }
        const bool apply_rsoil_r =
            has_qsoil0 && (qs0_val > Real(0.0)) && (gvf_val >= Real(0.0)) && (f_snow < Real(0.999));
        const Real g_gnd_res_r = use_canopy
                                     ? Real(0.0)
                                     : (apply_rsoil_r
                                            ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), gvf_val))
                                            : Real(1.0));
        const Real f_bare_gnd_r = apply_rsoil_r
                                      ? ((Real(1.0) - beta_dew_r) * (Real(1.0) - f_urb) *
                                         (Real(1.0) - f_snow) * (Real(1.0) - g_gnd_res_r))
                                      : Real(0.0);
        const Real r_soil_gnd_r =
            (apply_rsoil_r && f_bare_gnd_r > Real(0.0))
                ? bare_soil_vapor_resistance(qs0_val, sp, usda_hyd_props(soil_cls), forest_val)
                : Real(0.0);
        const Real f_liq_gnd_r = (r_soil_gnd_r > Real(0.0)) ? bare_soil_liquid_frac(t_soil0_safe_r) : Real(1.0);
        const Real beta_bare_gnd_r =
            (r_soil_gnd_r > Real(0.0))
                ? ((use_canopy && f_snow <= Real(0.0))
                       ? beta_gnd_nat_r
                       : compute_land_beta_evap(col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, has_sw_any,
                                                Real(0.0), Real(0.0), sp.theta_wilt, sp.theta_fc, ts_l,
                                                sp.theta_sat, t_soil0_safe_r))
                : Real(-1.0);
        Real ctopo_r = Real(1.0);
        if constexpr (has_ctopo_drag) {
            ctopo_r = Kokkos::max(Real(1.0), col.ctopo_drag(f_land, u1_spd));
        }
        const bool gnd_is_snow_r = (f_snow >= Real(0.5));
        const TileFlux tf_gnd = compute_most_tile(z1, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                                  ts_l, z0_eff, z0h_eff, beta_gnd, gnd_is_snow_r,
                                                  Real(0.0), r_soil_gnd_r, f_bare_gnd_r, f_liq_gnd_r,
                                                  beta_bare_gnd_r);
        if constexpr (has_t_veg) {
            if (use_canopy) {
                Real tv = ts_l;
                const Real raw_tv = col.t_veg();
                if (Kokkos::isfinite(raw_tv) && raw_tv > Real(150.0) && raw_tv < Real(360.0)) tv = raw_tv;
                const Real z1_veg = z1;
                Real z0_veg = Kokkos::max(
                    col.z0_land(),
                    Real(0.05) * Kokkos::min(Real(1.0), forest_val * Real(5.0)) + Real(0.85) * forest_val);
                if constexpr (has_spp_z0) {
                    const Real m_z0 = col.spp_z0();
                    if (m_z0 != Real(1.0)) z0_veg = Kokkos::max(Real(1.0e-4), z0_veg * m_z0);
                }
                const Real z0h_veg = compute_land_z0h(z0_veg, Real(0.0), us_prev, true, forest_val);
                Real beta_veg_dry = compute_canopy_beta_evap(
                    col.soil_avail(), qs0_val, has_qsoil0, sw_dn_stom, has_sw_any,
                    tv, sp.theta_wilt, sp.theta_fc, f_snow, gvf_val, forest_val);
                Real f_liq_veg_r = Real(1.0);
                if (gnd_is_snow_r && tv > t0_r) {
                    const Real t_soil1_raw_r = col.t_soil(1);
                    const Real t_soil1_safe_r =
                        (Kokkos::isfinite(t_soil1_raw_r) && t_soil1_raw_r > Real(150.0) && t_soil1_raw_r < Real(360.0))
                            ? t_soil1_raw_r
                            : t_soil0_safe_r;
                    f_liq_veg_r = canopy_snow_root_factor(t_soil0_safe_r, t_soil1_safe_r);
                    constexpr bool has_qsoil_l_r = requires(SurfaceColumnAccessor& c) { c.q_soil(1); };
                    if constexpr (has_qsoil_l_r) {
                        const bool has_w1 = (t_soil1_safe_r > t0_r) && (col.q_soil(1) > sp.theta_wilt);
                        const bool has_w0 = (t_soil0_safe_r > t0_r) && (col.q_soil(0) > sp.theta_wilt);
                        if (!has_w1 && !has_w0) f_liq_veg_r = Real(0.0);
                    } else if (has_qsoil0 && qs0_val <= sp.theta_wilt) {
                        f_liq_veg_r = Real(0.0);
                    }
                    beta_veg_dry *= f_liq_veg_r;
                }
                const Real beta_veg_can = (beta_dew_r > Real(0.0))
                                              ? (beta_dew_r + (Real(1.0) - beta_dew_r) * beta_veg_dry)
                                              : beta_veg_dry;
                const Real f_dry_veg_r = Real(1.0) - beta_dew_r;
                const Real r_c_veg_r = (f_dry_veg_r > Real(0.0) && beta_veg_dry > Real(0.0))
                                           ? canopy_stomatal_resistance(tv, t_air_safe_r, qv1, p1, gvf_val, forest_val, f_can, gnd_is_snow_r,
                                                                        has_sw_any ? sw_dn_stom : Real(-1.0))
                                           : Real(0.0);
                const TileFlux tf_veg = compute_most_tile(z1_veg, u1_spd, th1, thv1, qv1, rho1, p1, pi1_v,
                                                          tv, z0_veg, z0h_veg, beta_veg_can, gnd_is_snow_r,
                                                          Real(0.0), r_c_veg_r, f_dry_veg_r, f_liq_veg_r, beta_veg_dry);
                const Real hfx_l_eff = f_can * tf_veg.hfx + (Real(1.0) - f_can) * tf_gnd.hfx;
                const Real u10_l_eff = (f_can * tf_veg.u10_fac + (Real(1.0) - f_can) * tf_gnd.u10_fac) *
                                       nocturnal_ctopo_u10_shelter(ctopo_r, hfx_l_eff);
                tot_u10f += f_land * u10_l_eff;
                tot_t2   += f_land * (f_can * tf_veg.t2      + (Real(1.0) - f_can) * tf_gnd.t2);
                tot_q2   += f_land * (f_can * tf_veg.q2      + (Real(1.0) - f_can) * tf_gnd.q2);
            } else {
                tot_u10f += f_land * tf_gnd.u10_fac * nocturnal_ctopo_u10_shelter(ctopo_r, tf_gnd.hfx);
                tot_t2   += f_land * tf_gnd.t2;
                tot_q2   += f_land * tf_gnd.q2;
            }
        } else {
            tot_u10f += f_land * tf_gnd.u10_fac * nocturnal_ctopo_u10_shelter(ctopo_r, tf_gnd.hfx);
            tot_t2   += f_land * tf_gnd.t2;
            tot_q2   += f_land * tf_gnd.q2;
        }
    }

    col.u10m() = tot_u10f * u1_s;
    col.v10m() = tot_u10f * v1_s;
    if constexpr (has_t2m_ref) col.t2m() = tot_t2;
    if constexpr (has_q2m_ref) col.q2m() = tot_q2;
}

}  // namespace echo::surface
