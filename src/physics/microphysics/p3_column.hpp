#pragma once

#include "core/types.hpp"
#include "physics/microphysics/p3.hpp"

namespace echo::microphysics {

// Fast hardware powf/expf on CUDA/HIP (<=2 ULP accuracy, 5-10x faster than IEEE libm; exact Kokkos math on CPU)
ECHO_INLINE Real fast_pow_pos(Real x, Real e) {
    Real xs = Kokkos::max(Real(1.0e-30), x);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) {
        return __powf(static_cast<float>(xs), static_cast<float>(e));
    }
#endif
    return Kokkos::pow(xs, e);
}

ECHO_INLINE Real p3_fast_exp(Real x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(Real) == sizeof(float)) {
        return __expf(static_cast<float>(x));
    }
#endif
    return Kokkos::exp(x);
}

ECHO_INLINE Real p3_esat_liquid(Real T) {
    Real Tc = Kokkos::max(Real(-80.0), Kokkos::min(Real(60.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * p3_fast_exp(Real(17.67) * Tc / (Tc + Real(243.5)));
}

ECHO_INLINE Real p3_esat_ice(Real T) {
    Real Tc = Kokkos::max(Real(-100.0), Kokkos::min(Real(0.0), T - static_cast<Real>(phys::T0)));
    return Real(611.2) * p3_fast_exp(Real(21.8745584) * Tc / (Tc + Real(265.49)));
}

// Continuous P3 ice bulk properties derived from (qi, qir, bir, ni)
struct IceProps {
    Real fr;       // Rime mass fraction qir / qi in [0, 1]
    Real rho_r;    // Effective rime density [kg m^-3] in [50, 900]
    Real rho_eff;  // Effective bulk particle density [kg m^-3]
    Real d_mean;   // Characteristic ice particle diameter [m]
    Real vt_mass;  // Mass-weighted terminal fall speed [m s^-1]
    Real vt_num;   // Number-weighted terminal fall speed [m s^-1]
};

ECHO_INLINE IceProps compute_p3_ice_props(Real qi, Real qir, Real bir, Real ni, Real rho_air) {
    IceProps p{};
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) {
        return p;
    }

    Real ni_safe = Kokkos::max(Real(1.0), ni);
    Real fr = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real rho_r = (bir > Real(1.0e-15) && qir > q_tiny)
                     ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir / bir))
                     : Real(300.0);

    // Smooth blend of unrimed snow/dendrite density (~100 kg/m^3) and rimed density rho_r
    Real rho_unrimed = Real(100.0);
    Real rho_eff = (Real(1.0) - fr) * rho_unrimed + fr * rho_r;
    rho_eff = Kokkos::max(Real(50.0), Kokkos::min(Real(917.0), rho_eff));

    // Characteristic volume-equivalent diameter D = (6 * m_mean / (pi * rho_eff))^(1/3)
    Real m_mean = qi / ni_safe;
    Real d_mean = Kokkos::cbrt(Real(6.0) * m_mean / (static_cast<Real>(phys::pi_num) * rho_eff));
    d_mean = Kokkos::max(Real(2.0e-5), Kokkos::min(Real(0.03), d_mean));

    // Density air-drag correction (rho0 / rho)^0.54
    Real rho_fac = fast_pow_pos(Real(1.225) / Kokkos::max(Real(0.05), rho_air), Real(0.54));

    // Continuous fallspeed law spanning fluffy snow (~0.6-1.5 m/s) -> rimed graupel (~3-6 m/s) -> hail (~12-20 m/s)
    Real vt_snow = Real(11.72) * fast_pow_pos(d_mean, Real(0.41)) * rho_fac;
    Real cd_rime = Real(0.6) + Real(0.6) * (Real(1.0) - fr);
    Real vt_rime = Kokkos::sqrt(Real(4.0 / 3.0) * static_cast<Real>(phys::g) * rho_eff * d_mean /
                                (Kokkos::max(Real(0.05), rho_air) * cd_rime));

    Real vt_m = ((Real(1.0) - fr) * vt_snow + fr * vt_rime);
    vt_m = Kokkos::max(Real(0.1), Kokkos::min(Real(25.0), vt_m));

    p.fr = fr;
    p.rho_r = rho_r;
    p.rho_eff = rho_eff;
    p.d_mean = d_mean;
    p.vt_mass = vt_m;
    // Bound ice number fallspeed (0.85 * vt_m) to prevent excessive gravitational
    // size-sorting collapse of ni/qi at falling graupel/snow leading edges.
    p.vt_num = Real(0.85) * vt_m;
    return p;
}

// Physical lower bound on ice number concentration ni [kg^-1] matching max mean diameter
// (d_i <= 8 mm for Cat 1 snow/ice; d_i <= 25 mm for Cat 2 severe hail; prevents unbounded
// gravitational size-sorting collapse of ni/qi at falling leading edges).
template <bool IsCat2 = false>
ECHO_INLINE Real p3_ice_ni_min(Real qi, Real qir, Real bir) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) return Real(0.0);
    Real fr = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real rho_r = (bir > Real(1.0e-15) && qir > q_tiny)
                     ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir / bir))
                     : Real(300.0);
    Real rho_eff = Kokkos::max(Real(50.0), Kokkos::min(Real(917.0), (Real(1.0) - fr) * Real(100.0) + fr * rho_r));
    // Cat 1: m_max(8 mm) = (pi/6)*(8e-3)^3 * rho_eff; Cat 2: m_max(25 mm) = (pi/6)*(25e-3)^3 * rho_eff
    Real m_max = (IsCat2 ? Real(8.1812309e-6) : Real(2.68082573e-7)) * rho_eff;
    return qi / m_max;
}

template <bool IsCat2 = false>
ECHO_INLINE void p3_ice_sanitize(Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi_k <= q_tiny) {
        qi_k = qir_k = bir_k = ni_k = Real(0.0);
    } else {
        qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), qir_k));
        bir_k = Kokkos::max(qir_k / Real(900.0), Kokkos::min(qir_k / Real(50.0), bir_k));
        ni_k  = Kokkos::max(ni_k, p3_ice_ni_min<IsCat2>(qi_k, qir_k, bir_k));
    }
}

// Stage-A bimodal ni-dilution guard (Milbrandt & Morrison 2016, JAS Part III):
// active ONLY once genuine rimed graupel/hail mass occupies the single ice category
// (qir > 0.1 g/kg, smooth ramp to 0.5 g/kg), so initial storm glaciation, winter snow,
// and stratiform clouds (fr ~ 0 or qir <= 0.1 g/kg) stay 100% untouched while mature
// hail cores are protected from 10^5..10^8 kg^-1 small-crystal ni collapse.
ECHO_INLINE Real p3_bimodal_nuc_weight(Real qi, Real qir, Real& fr_out) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qi <= q_tiny) {
        fr_out = Real(0.0);
        return Real(1.0);
    }
    fr_out = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir / qi));
    Real f_core = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (qir - Real(1.0e-4)) * Real(2500.0)));
    Real om = Real(1.0) - fr_out * f_core;
    return om * om;
}

// Raindrop mean diameter and analytical exponential-PSD mass/number-weighted fall speeds
// (Morrison & Milbrandt 2015 / Atlas-Ulbrich integrated over N(D) = N0 * exp(-lambda * D))
ECHO_INLINE void compute_rain_fallspeed(Real qr, Real nr, Real rho_air,
                                        Real& d_rain, Real& vt_m, Real& vt_n) {
    constexpr Real q_tiny = Real(1.0e-12);
    if (qr <= q_tiny) {
        d_rain = Real(0.0);
        vt_m = Real(0.0);
        vt_n = Real(0.0);
        return;
    }
    Real nr_safe = Kokkos::max(Real(1.0), nr);
    Real m_r = qr / nr_safe;
    d_rain = Kokkos::cbrt(Real(6.0) * m_r / (static_cast<Real>(phys::pi_num) * static_cast<Real>(phys::rho_w)));
    d_rain = Kokkos::max(Real(8.0e-5), Kokkos::min(Real(5.0e-3), d_rain));

    // Exponential PSD slope parameter lambda = (pi * rho_w * Nr / qr)^(1/3) = 6^(1/3) / d_rain [m^-1]
    constexpr Real cbrt6 = Real(1.8171205928321397);
    Real lam      = cbrt6 / d_rain;
    Real inv_fac  = Real(1.0) / (Real(1.0) + Real(600.0) / lam);
    Real inv_fac2 = inv_fac * inv_fac;
    Real inv_fac4 = inv_fac2 * inv_fac2;

    Real rho_fac = Kokkos::sqrt(Real(1.225) / Kokkos::max(Real(0.05), rho_air));
    Real vtm_raw = (Real(9.65) - Real(10.3) * inv_fac4) * rho_fac;
    Real vtn_raw = (Real(9.65) - Real(10.3) * inv_fac)  * rho_fac;
    vt_m = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), vtm_raw));
    // Bound rain number fallspeed (vt_n >= 0.80 * vt_m, matching narrowed Gamma mu_r > 0
    // PSD in Morrison & Milbrandt 2015 P3) to prevent unphysical 2M exponential size-sorting
    // collapse of nr at rain-shaft leading edges (restores sub-cloud cold-pool evaporation
    // and eliminates +14 dB big-drop reflectivity inflation).
    vt_n = Kokkos::max(Real(0.80) * vt_m, Kokkos::min(vt_m, vtn_raw));
}

// Fast exact Exner->pressure approximation p = p0 * pi^(cp/Rd) using pi^3.5 = pi^3 * sqrt(pi)
ECHO_INLINE Real fast_p_from_pi(Real pi_tot, Real p0_r) {
    return p0_r * (pi_tot * pi_tot * pi_tot * Kokkos::sqrt(pi_tot));
}

// Warp-strided shared-memory (0 B local-memory spill) or thread-local sedimentation buffer
// accessor for step_p3_column_impl (6 x 64 floats/thread = 1,536 B/thread).
constexpr int P3_SED_BUF = 64;
constexpr int P3_SED_SMEM_FLOATS_PER_THREAD = 6 * P3_SED_BUF;

struct LocalP3SedBuf {
    Real rho_b[P3_SED_BUF];
    Real mass_b[P3_SED_BUF];
    Real s0_b[P3_SED_BUF];
    Real s1_b[P3_SED_BUF];
    Real s2_b[P3_SED_BUF];
    Real s3_b[P3_SED_BUF];

    ECHO_INLINE Real& rho(int k)  { return rho_b[k]; }
    ECHO_INLINE Real& mass(int k) { return mass_b[k]; }
    ECHO_INLINE Real& s0(int k)   { return s0_b[k]; }
    ECHO_INLINE Real& s1(int k)   { return s1_b[k]; }
    ECHO_INLINE Real& s2(int k)   { return s2_b[k]; }
    ECHO_INLINE Real& s3(int k)   { return s3_b[k]; }
};

struct SmemP3SedBuf {
    Real* base;
    int tid;
    int stride;

    ECHO_INLINE Real& slot(int s, int k) { return base[(s * P3_SED_BUF + k) * stride + tid]; }
    ECHO_INLINE Real& rho(int k)  { return slot(0, k); }
    ECHO_INLINE Real& mass(int k) { return slot(1, k); }
    ECHO_INLINE Real& s0(int k)   { return slot(2, k); }
    ECHO_INLINE Real& s1(int k)   { return slot(3, k); }
    ECHO_INLINE Real& s2(int k)   { return slot(4, k); }
    ECHO_INLINE Real& s3(int k)   { return slot(5, k); }
};

// Shared sub-zero (T < T0) P3 ice microphysics step for Cat 1 (IsCat2=false) or Cat 2 (IsCat2=true):
// vapor deposition/porosity-sublimation, Macklin+Schumann-Ludlam qc riming + Hallett-Mossop
// (C1-TRAP-2: Cat-2 HM splinters split dq_hm directly from newly-rimed qc -> Cat 1),
// qr collection, and (Cat 1 only) aggregation + (1-cat only) MP-2.2 cirrus sweep.
template <bool Enable2Cat, bool IsCat2>
ECHO_INLINE void p3_ice_subzero_step(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                     Real& qv_k, Real& qc_k, Real& nc_k, Real& qr_k, Real& nr_k,
                                     Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k,
                                     Real& qi1_hm, Real& ni1_hm) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    if constexpr (!(Enable2Cat && IsCat2)) {
        (void)qi1_hm;
        (void)ni1_hm;
    }
    if (qi_k <= q_tiny) return;
    IceProps ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho);

    Real es_i = p3_esat_ice(T);
    Real qs_i = qsat_from_es(es_i, p_tot);
    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
    Real ka = Real(2.43e-2) * (T / t0_r);
    Real ab_i = Kokkos::max(Real(1.0),
                            (ls_r * ls_r) / (ka * rv_r * T * T) +
                            (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_i)));
    Real re_i = rho * ip.vt_mass * ip.d_mean / Real(1.7e-5);
    Real f_vent = Real(0.78) + Real(0.31) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_i));
    Real s_i = (qv_k - qs_i) / Kokkos::max(Real(1.0e-8), qs_i);
    Real dep_rate = Real(0.0);
    if (s_i >= Real(0.0)) {
        dep_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * ni_k *
                   ip.d_mean * f_vent * s_i / ab_i;
    } else {
        // Porosity-weighted snow & rimed-outflow sublimation in subsaturated air
        Real por = Kokkos::max(Real(0.0),
                               Kokkos::min(Real(1.0),
                                           Real(1.0) - (ip.rho_eff - Real(100.0)) * Real(1.0 / 800.0)));
        Real ni_sub = Kokkos::max(ni_k, por * Kokkos::min(Real(2.0e4), qi_k / Real(1.8e-7)));
        Real d_sub  = (ni_sub > ni_k)
                          ? Kokkos::max(Real(2.0e-5),
                                        Kokkos::min(Real(0.03),
                                                    Kokkos::cbrt(Real(6.0) * (qi_k / Kokkos::max(Real(1.0), ni_sub)) /
                                                                 (static_cast<Real>(phys::pi_num) * ip.rho_eff))))
                          : ip.d_mean;
        Real psd_sub = Real(1.0) + Real(0.8) * por;
        dep_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * psd_sub * ni_sub *
                   d_sub * f_vent * s_i / ab_i;
    }

    Real dq_dep = dep_rate * dt_r;
    if (dq_dep > Real(0.0)) {
        Real max_dep = Kokkos::max(Real(0.0), (qv_k - qs_i) /
                       (Real(1.0) + (ls_r * ls_r * qs_i) / (cp_r * rv_r * T * T)));
        dq_dep = Kokkos::min(dq_dep, max_dep);
    } else {
        Real max_sub = Kokkos::min(qi_k, Kokkos::max(Real(0.0), (qs_i - qv_k) /
                       (Real(1.0) + (ls_r * ls_r * qs_i) / (cp_r * rv_r * T * T))));
        dq_dep = -Kokkos::min(-dq_dep, max_sub);
    }
    qv_k -= dq_dep;
    if (dq_dep < Real(0.0) && qi_k > q_tiny) {
        Real frac_rem = Kokkos::max(Real(0.0), (qi_k + dq_dep) / qi_k);
        qir_k *= frac_rem;
        bir_k *= frac_rem;
        ni_k  *= frac_rem;
    }
    qi_k = Kokkos::max(Real(0.0), qi_k + dq_dep);
    th_tot += (ls_r / (cp_r * pi_tot)) * dq_dep;
    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

    // Riming of cloud water qc onto ice (Macklin 1962 + Schumann-Ludlam wet-growth density)
    if (qc_k > q_tiny && qi_k > q_tiny) {
        Real area_i = static_cast<Real>(phys::pi_num * 0.25) * ip.d_mean * ip.d_mean;
        Real e_ci = Real(0.5);
        Real rime_rate = e_ci * rho * ni_k * area_i * ip.vt_mass * qc_k;
        Real dq_rim = Kokkos::min(qc_k, rime_rate * dt_r);

        Real nc_rim_safe = Kokkos::max(Real(1.0e5), nc_k);
        Real r_v_drop    = Kokkos::cbrt(Real(2.38732415e-4) * (qc_k / nc_rim_safe));
        Real r_eff_um    = Kokkos::max(Real(6.0), Kokkos::min(Real(25.0), Real(1.25e6) * r_v_drop));
        Real dT_s        = (lf_r * e_ci * rho * qc_k * ip.d_mean * ip.vt_mass) /
                           Kokkos::max(Real(1.0e-6), Real(8.0) * ka * f_vent);
        Real tc_surf     = Kokkos::max(Real(0.5), (t0_r - T) - dT_s);
        Real ri_param    = r_eff_um * ip.vt_mass / tc_surf;
        Real rho_rim_new = Kokkos::max(Real(100.0),
                           Kokkos::min(Real(900.0),
                                       Real(110.0) * fast_pow_pos(Kokkos::max(Real(0.1), ri_param), Real(0.76))));

        Real frac_rim = dq_rim / Kokkos::max(q_tiny, qc_k);
        qc_k  -= dq_rim;
        nc_k  *= Kokkos::max(Real(0.0), Real(1.0) - frac_rim);
        th_tot += (lf_r / (cp_r * pi_tot)) * dq_rim;
        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

        if constexpr (Enable2Cat && IsCat2) {
            // C1-TRAP-2 / GUARD C1-2: split Hallett-Mossop secondary-ice seed mass directly from
            // newly-rimed qc (dq_hm -> Cat 1; dq_rim - dq_hm -> Cat 2) so qir2 <= qi2, bir2 bounds,
            // and Delta(qc + qi1 + qi2) == 0 hold by construction.
            Real dq_hm = Real(0.0);
            Real dn_hm = Real(0.0);
            if (T >= Real(265.15) && T <= Real(269.15)) {
                Real hm_fac = (T < Real(267.15))
                                  ? (T - Real(265.15)) * Real(0.5)
                                  : (Real(269.15) - T) * Real(0.5);
                dn_hm = Real(3.5e8) * hm_fac * dq_rim;
                dq_hm = Kokkos::min(Real(0.01) * dq_rim, dn_hm * Real(1.0e-12));
                if (dq_hm <= q_tiny) {
                    dq_hm = Real(0.0);
                    dn_hm = Real(0.0);
                }
            }
            Real dq_to_cat2 = dq_rim - dq_hm;
            qi_k  += dq_to_cat2;
            qir_k += dq_to_cat2;
            bir_k += dq_to_cat2 / rho_rim_new;
            if (dq_hm > Real(0.0)) {
                qi1_hm += dq_hm;
                ni1_hm += dn_hm;
            }
        } else {
            qi_k  += dq_rim;
            qir_k += dq_rim;
            bir_k += dq_rim / rho_rim_new;
            if (T >= Real(265.15) && T <= Real(269.15)) {
                Real nuc_w_hm = Real(1.0);
                if constexpr (!Enable2Cat) {
                    Real fr_hm = Real(0.0);
                    nuc_w_hm = p3_bimodal_nuc_weight(qi_k, qir_k, fr_hm);
                }
                Real hm_fac = (T < Real(267.15))
                                  ? (T - Real(265.15)) * Real(0.5)
                                  : (Real(269.15) - T) * Real(0.5);
                ni_k += nuc_w_hm * Real(3.5e8) * hm_fac * dq_rim;
            }
        }
    }

    // Rain-ice collection
    if (qr_k > q_tiny && qi_k > q_tiny) {
        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
        compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
        Real dv_ri = Kokkos::abs(vtr_m - ip.vt_mass) + Real(0.5);
        Real cross = static_cast<Real>(phys::pi_num * 0.25) *
                     (ip.d_mean + d_r) * (ip.d_mean + d_r);
        Real coll_rate = Real(0.8) * rho * ni_k * cross * dv_ri * qr_k;
        Real dq_ri = Kokkos::min(qr_k, coll_rate * dt_r);
        Real frac_r = dq_ri / Kokkos::max(q_tiny, qr_k);
        qr_k  -= dq_ri;
        nr_k  *= (Real(1.0) - frac_r);
        qi_k  += dq_ri;
        qir_k += dq_ri;
        bir_k += dq_ri / Real(900.0);
        th_tot += (lf_r / (cp_r * pi_tot)) * dq_ri;
        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
    }

    // Ice self-collection (aggregation): Cat 1 unrimed/partially-rimed snow only
    if constexpr (!IsCat2) {
        if (qi_k > q_tiny && qv_k >= Real(0.95) * qs_i && ip.fr < Real(0.99)) {
            Real ni_floor = Real(10.0) + (Real(1.0) - ip.fr) * Kokkos::min(Real(2.0e4), qi_k / Real(1.8e-7));
            if (ni_k > ni_floor) {
                Real e_agg = (Real(1.0) - ip.fr) *
                             Kokkos::min(Real(0.5), Real(0.1) * p3_fast_exp(Real(0.03) * (T - t0_r)));
                Real agg_c = e_agg * rho * static_cast<Real>(phys::pi_num * 0.25) *
                             ip.d_mean * ip.d_mean * Real(0.2) * ip.vt_mass;
                ni_k = Kokkos::max(ni_floor, ni_k / (Real(1.0) + agg_c * ni_k * dt_r));
            }
        }
    }

    // MP-2.2: Single-category rimed-core cirrus sweep (1-cat mode ONLY; 2-cat separates categories physically)
    if constexpr (!Enable2Cat && !IsCat2) {
        if (qir_k > Real(2.0e-4) && ip.fr > Real(0.70) && ip.rho_r >= Real(400.0) &&
            ni_k > Real(3000.0)) {
            Real n_g = Real(3000.0);
            Real d_g = Kokkos::cbrt(Real(6.0) * (qir_k / n_g) /
                                    (static_cast<Real>(phys::pi_num) * ip.rho_r));
            d_g = Kokkos::max(Real(5.0e-4), Kokkos::min(Real(0.015), d_g));
            Real vt_g = Kokkos::sqrt(Real(4.0 / 3.0) * static_cast<Real>(phys::g) * ip.rho_r * d_g /
                                     (Kokkos::max(Real(0.05), rho) * Real(0.6)));
            Real dv_sweep = Kokkos::max(Real(1.0), Kokkos::min(Real(20.0), vt_g) - Real(1.0));
            Real area_g = static_cast<Real>(phys::pi_num * 0.25) * d_g * d_g;
            Real sweep_rate = Real(0.50) * rho * n_g * area_g * dv_sweep;
            ni_k = n_g + (ni_k - n_g) / (Real(1.0) + sweep_rate * dt_r);
        }
    }
}

// Shared above-0 C (T >= T0) exact First-Law conservative wet-bulb melting & warm-rain
// collection melting heat (conserves d(qv + qr + qi) == 0 and cp*dT + Lv*dqv - Lf*dqi == 0).
template <bool IsCat2 = false>
ECHO_INLINE void p3_ice_melt_wetbulb(Real& T, Real& th_tot, Real pi_tot, Real p_tot, Real rho, Real dt_r,
                                     Real& qv_k, Real& qr_k, Real& nr_k,
                                     Real& qi_k, Real& qir_k, Real& bir_k, Real& ni_k) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    if (qi_k <= q_tiny) return;
    IceProps ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho);
    ni_k = Kokkos::max(ni_k, p3_ice_ni_min<IsCat2>(qi_k, qir_k, bir_k));

    Real ka = Real(2.43e-2) * (T / t0_r);
    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
    Real qs0 = qsat_from_es(Real(611.2), p_tot);
    Real re_i = rho * ip.vt_mass * ip.d_mean / Real(1.7e-5);
    Real f_vent = Real(0.78) + Real(0.31) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_i));
    Real g_vent = Real(2.0) * static_cast<Real>(phys::pi_num) * ni_k * ip.d_mean * f_vent;

    Real q_cond_j = g_vent * ka * (T - t0_r) * dt_r;
    Real q_rain_j = Real(0.0);
    if (qr_k > q_tiny && T > t0_r) {
        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
        compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
        Real dv_ri = Kokkos::abs(vtr_m - ip.vt_mass) + Real(0.5);
        Real cross = static_cast<Real>(phys::pi_num * 0.25) *
                     (ip.d_mean + d_r) * (ip.d_mean + d_r);
        Real dq_ri_warm = Kokkos::min(qr_k, Real(0.8) * rho * ni_k * cross * dv_ri * qr_k * dt_r);
        q_rain_j = Real(4186.0) * (T - t0_r) * dq_ri_warm;
    }
    Real q_sens_j = q_cond_j + q_rain_j;
    Real dq_vap_raw = g_vent * rho * dv * (qv_k - qs0) * dt_r;

    Real dq_ice_lost = Real(0.0);
    Real dq_rain_add = Real(0.0);
    Real dq_qv_add   = Real(0.0);
    if (dq_vap_raw >= Real(0.0)) {
        Real q_net_j = q_sens_j + lv_r * dq_vap_raw;
        Real dq_m_raw = q_net_j / lf_r;
        Real f_s = Real(1.0);
        if (dq_m_raw > qi_k && dq_m_raw > q_tiny) {
            f_s = Kokkos::min(f_s, qi_k / dq_m_raw);
        }
        Real qv_ex = Kokkos::max(Real(0.0), qv_k - qs0);
        if (dq_vap_raw > qv_ex && dq_vap_raw > q_tiny) {
            f_s = Kokkos::min(f_s, qv_ex / dq_vap_raw);
        }
        Real max_sens_j = Kokkos::max(Real(0.0), cp_r * (T - t0_r));
        if (q_sens_j > max_sens_j && q_sens_j > Real(1.0e-12)) {
            f_s = Kokkos::min(f_s, max_sens_j / q_sens_j);
        }
        f_s = Kokkos::max(Real(0.0), f_s);
        dq_ice_lost = f_s * dq_m_raw;
        Real dq_c   = f_s * dq_vap_raw;
        dq_rain_add = dq_ice_lost + dq_c;
        dq_qv_add   = -dq_c;
    } else {
        Real dq_ev_raw = -dq_vap_raw;
        Real q_melt_rem = q_sens_j - ls_r * dq_ev_raw;
        if (q_melt_rem > Real(0.0)) {
            Real dq_r_raw = q_melt_rem / lf_r;
            Real dq_i_raw = dq_r_raw + dq_ev_raw;
            Real f_s = Real(1.0);
            if (dq_i_raw > qi_k && dq_i_raw > q_tiny) {
                f_s = Kokkos::min(f_s, qi_k / dq_i_raw);
            }
            Real qv_def = Kokkos::max(Real(0.0), qs0 - qv_k);
            if (dq_ev_raw > qv_def && dq_ev_raw > q_tiny) {
                f_s = Kokkos::min(f_s, qv_def / dq_ev_raw);
            }
            Real max_sens_j = Kokkos::max(Real(0.0), cp_r * (T - t0_r));
            if (q_sens_j > max_sens_j && q_sens_j > Real(1.0e-12)) {
                f_s = Kokkos::min(f_s, max_sens_j / q_sens_j);
            }
            f_s = Kokkos::max(Real(0.0), f_s);
            dq_rain_add = f_s * dq_r_raw;
            dq_qv_add   = f_s * dq_ev_raw;
            dq_ice_lost = dq_rain_add + dq_qv_add;
        } else {
            Real es_l = p3_esat_liquid(T);
            Real qs_l = qsat_from_es(es_l, p_tot);
            Real ab_s = Kokkos::max(Real(1.0),
                                    (ls_r * ls_r) / (ka * rv_r * T * T) +
                                    (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_l)));
            Real sub_s = Kokkos::max(Real(0.0), (qs_l - qv_k) / Kokkos::max(Real(1.0e-8), qs_l));
            Real dq_sub_raw = g_vent * sub_s * dt_r / ab_s;
            Real max_sub = Kokkos::min(
                qi_k,
                Kokkos::max(Real(0.0), (qs_l - qv_k) /
                                       (Real(1.0) + (ls_r * lv_r * qs_l) / (cp_r * rv_r * T * T))));
            dq_qv_add   = Kokkos::min(dq_sub_raw, max_sub);
            dq_ice_lost = dq_qv_add;
            dq_rain_add = Real(0.0);
        }
    }

    Real frac_m = dq_ice_lost / Kokkos::max(q_tiny, qi_k);
    frac_m = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), frac_m));
    Real dn_melt = ni_k * frac_m;

    qi_k  = Kokkos::max(Real(0.0), qi_k - dq_ice_lost);
    qir_k = Kokkos::min(qi_k, qir_k * (Real(1.0) - frac_m));
    bir_k *= (Real(1.0) - frac_m);
    ni_k  = Kokkos::max(Real(0.0), ni_k - dn_melt);

    qv_k = Kokkos::max(Real(0.0), qv_k + dq_qv_add);
    if (dq_rain_add > Real(0.0)) {
        qr_k += dq_rain_add;
        Real dn_to_rain = (dq_ice_lost > q_tiny)
                              ? (dn_melt * Kokkos::min(Real(1.0), dq_rain_add / dq_ice_lost))
                              : Real(0.0);
        nr_k += Kokkos::max(dn_to_rain, dq_rain_add / Real(5.23599e-7));
    }
    th_tot -= (lv_r * dq_qv_add + lf_r * dq_ice_lost) / (cp_r * pi_tot);
    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
}

// Exact zero-heat, mass/rime/volume-conserving Stage-B inter-category transfers
// (Milbrandt & Morrison 2016, JAS Part III, §2c-d) with C1-TRAP-1 anti-dilution & GUARD C1-3 dt invariance.
ECHO_INLINE void p3_ice_intercategory_transfers(Real T, Real rho, Real dt_r,
                                                Real& qi1, Real& qir1, Real& bir1, Real& ni1,
                                                Real& qi2, Real& qir2, Real& bir2, Real& ni2) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);

    // 1. Cat-2 collection of Cat-1 (T < T0, vt2 > vt1): hail sweeps crystals without diluting ni2
    if (T < t0_r && qi1 > q_tiny && qi2 > q_tiny) {
        IceProps ip1 = compute_p3_ice_props(qi1, qir1, bir1, ni1, rho);
        IceProps ip2 = compute_p3_ice_props(qi2, qir2, bir2, ni2, rho);
        if (ip2.vt_mass > ip1.vt_mass) {
            Real e_12 = Kokkos::min(Real(0.5), Real(0.1) * p3_fast_exp(Real(0.03) * (T - t0_r)));
            Real dv_12 = ip2.vt_mass - ip1.vt_mass;
            Real cross_12 = static_cast<Real>(phys::pi_num * 0.25) *
                            (ip2.d_mean + ip1.d_mean) * (ip2.d_mean + ip1.d_mean);
            Real coll_rate = e_12 * rho * ni2 * cross_12 * dv_12;
            Real frac_12 = Real(1.0) - p3_fast_exp(-coll_rate * dt_r);
            Real dq_12  = qi1 * frac_12;
            Real dqr_12 = qir1 * frac_12;
            Real dbr_12 = bir1 * frac_12;
            Real dn_12  = ni1 * frac_12;
            qi1  -= dq_12;
            qir1 -= dqr_12;
            bir1 -= dbr_12;
            ni1  -= dn_12;
            qi2  += dq_12;
            qir2 += dqr_12;
            bir2 += dbr_12;
        }
    }

    // 2. Cat-1 -> Cat-2 rimed-core promotion (C1-TRAP-1 size gate + GUARD C1-3 dt-invariant rate)
    if (qi1 > Real(1.0e-6)) {
        IceProps ip1 = compute_p3_ice_props(qi1, qir1, bir1, ni1, rho);
        if (ip1.fr >= Real(0.65) && ip1.rho_r >= Real(300.0) && ip1.d_mean >= Real(1.5e-3)) {
            bool size_ok = true;
            if (qi2 > Real(1.0e-4)) {
                IceProps ip2 = compute_p3_ice_props(qi2, qir2, bir2, ni2, rho);
                size_ok = (ip1.d_mean >= Real(0.35) * ip2.d_mean);
            }
            if (size_ok) {
                Real f_raw = Kokkos::min(Real(1.0), (ip1.fr - Real(0.65)) * Real(5.0)) *
                             Kokkos::min(Real(1.0), (ip1.rho_r - Real(300.0)) / Real(150.0));
                Real f_tr = Real(1.0) - p3_fast_exp(-f_raw * dt_r / Real(60.0));
                Real dq_t  = qi1 * f_tr;
                Real dqr_t = qir1 * f_tr;
                Real dbr_t = bir1 * f_tr;
                Real dn_t  = ni1 * f_tr;
                qi1  -= dq_t;  qir1 -= dqr_t;  bir1 -= dbr_t;  ni1 -= dn_t;
                qi2  += dq_t;  qir2 += dqr_t;  bir2 += dbr_t;  ni2 += dn_t;
            }
        }
    }

    // 3. Decayed Cat-2 -> Cat-1 return (fr2 < 0.25 hysteresis gap + GUARD C1-3 dt-invariant rate)
    if (qi2 > q_tiny) {
        Real fr2 = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), qir2 / qi2));
        if (fr2 < Real(0.25)) {
            Real f_raw = Kokkos::min(Real(1.0), (Real(0.25) - fr2) / Real(0.15));
            Real f_ret = Real(1.0) - p3_fast_exp(-f_raw * dt_r / Real(120.0));
            Real dq_r  = qi2 * f_ret;
            Real dqr_r = qir2 * f_ret;
            Real dbr_r = bir2 * f_ret;
            Real dn_r  = ni2 * f_ret;
            qi2  -= dq_r;  qir2 -= dqr_r;  bir2 -= dbr_r;  ni2 -= dn_r;
            qi1  += dq_r;  qir1 += dqr_r;  bir1 += dbr_r;  ni1 += dn_r;
        }
    }
}

// Shared single-cell implicit sedimentation update for Cat 1 (IsCat2=false) or Cat 2 (IsCat2=true).
template <bool IsCat2>
ECHO_INLINE void p3_sediment_ice_cell(Real qi_k, Real qir_k, Real bir_k, Real ni_k,
                                      Real rho_f, SolverReal mass_k, SolverReal dt_sed_i,
                                      SolverReal& flux_qi, SolverReal& flux_qir,
                                      SolverReal& flux_bir, SolverReal& flux_ni,
                                      Real& qi_out, Real& qir_out, Real& bir_out, Real& ni_out) {
    const SolverReal rho_k   = static_cast<SolverReal>(rho_f);
    const SolverReal qi_est  = static_cast<SolverReal>(qi_k)  + dt_sed_i * flux_qi  / mass_k;
    const SolverReal qir_est = static_cast<SolverReal>(qir_k) + dt_sed_i * flux_qir / mass_k;
    const SolverReal bir_est = static_cast<SolverReal>(bir_k) + dt_sed_i * flux_bir / mass_k;
    const SolverReal ni_est  = static_cast<SolverReal>(ni_k)  + dt_sed_i * flux_ni  / mass_k;
    IceProps ip = compute_p3_ice_props(static_cast<Real>(qi_est), static_cast<Real>(qir_est),
                                       static_cast<Real>(bir_est), static_cast<Real>(ni_est),
                                       rho_f);

    const SolverReal vti_m = static_cast<SolverReal>(ip.vt_mass);
    const SolverReal vti_n = static_cast<SolverReal>(ip.vt_num);
    const SolverReal denom_im = mass_k + dt_sed_i * rho_k * vti_m;
    const SolverReal denom_in = mass_k + dt_sed_i * rho_k * vti_n;

    const SolverReal qi_new  = (mass_k * static_cast<SolverReal>(qi_k)  + dt_sed_i * flux_qi)  / denom_im;
    SolverReal qir_new       = (mass_k * static_cast<SolverReal>(qir_k) + dt_sed_i * flux_qir) / denom_im;
    const SolverReal bir_new = (mass_k * static_cast<SolverReal>(bir_k) + dt_sed_i * flux_bir) / denom_im;
    const SolverReal ni_new  = (mass_k * static_cast<SolverReal>(ni_k)  + dt_sed_i * flux_ni)  / denom_in;

    flux_qi  = rho_k * vti_m * qi_new;
    flux_qir = rho_k * vti_m * qir_new;
    flux_bir = rho_k * vti_m * bir_new;
    flux_ni  = rho_k * vti_n * ni_new;

    if (qi_new > SolverReal(1.0e-12)) {
        qir_new = (qir_new > qi_new) ? qi_new : qir_new;
        const Real qi_r  = static_cast<Real>(qi_new);
        const Real qir_r = static_cast<Real>(qir_new);
        const Real bir_r = Kokkos::max(qir_r / Real(900.0),
                                       Kokkos::min(qir_r / Real(50.0), static_cast<Real>(bir_new)));
        const Real ni_r  = Kokkos::max(static_cast<Real>(ni_new),
                                       p3_ice_ni_min<IsCat2>(qi_r, qir_r, bir_r));
        qi_out  = qi_r;
        qir_out = qir_r;
        bir_out = bir_r;
        ni_out  = ni_r;
    } else {
        qi_out  = Real(0.0);
        qir_out = Real(0.0);
        bir_out = Real(0.0);
        ni_out  = Real(0.0);
    }
}

// Shared column-local implicit ice sedimentation sweep (reuses buf.s0..s3 sequentially for Cat 1 then Cat 2).
template <bool IsCat2, typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void p3_sediment_ice_column(ColumnAccessor& col, SedBufAccessor& buf,
                                        int k_top_ice, int& k_metric_loaded,
                                        Real dt_r, SolverReal dt_s) {
    constexpr Real q_tiny = Real(1.0e-12);
    SolverReal precip_ice_acc = SolverReal(0.0);
    Real cfl_i = Real(0.0);
    Real dz_prev = Real(1.0);
    for (int k = 0; k <= k_top_ice; ++k) {
        const Real dz_k  = Kokkos::max(Real(1.0), col.dz_s(k));
        const Real rho_k = (k < P3_SED_BUF && k <= k_metric_loaded)
                               ? buf.rho(k)
                               : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
        if (k < P3_SED_BUF && k > k_metric_loaded) {
            buf.rho(k)  = rho_k;
            buf.mass(k) = rho_k * dz_k;
        }
        Real qi_k = Real(0.0), qir_k = Real(0.0), bir_k = Real(0.0), ni_k = Real(0.0);
        if constexpr (IsCat2) {
            qi_k = col.get_qi2(k);
            if (qi_k > q_tiny) { qir_k = col.get_qir2(k); bir_k = col.get_bir2(k); ni_k = col.get_ni2(k); }
        } else {
            qi_k = static_cast<Real>(col.qi(k));
            if (qi_k > q_tiny) {
                qir_k = static_cast<Real>(col.qir(k));
                bir_k = static_cast<Real>(col.bir(k));
                ni_k  = static_cast<Real>(col.ni(k));
            }
        }
        if (qi_k > q_tiny) {
            const Real dz_cfl = (k > 0) ? Kokkos::min(dz_k, dz_prev) : dz_k;
            IceProps ip = compute_p3_ice_props(qi_k, qir_k, bir_k, ni_k, rho_k);
            cfl_i = Kokkos::max(cfl_i, ip.vt_mass * dt_r / dz_cfl);
        }
        dz_prev = dz_k;
    }
    if (k_top_ice < P3_SED_BUF && k_top_ice > k_metric_loaded) k_metric_loaded = k_top_ice;

    const int n_sed_i = Kokkos::max(1, Kokkos::min(16, static_cast<int>(Kokkos::ceil(cfl_i))));
    const SolverReal dt_sed_i = dt_s / static_cast<SolverReal>(n_sed_i);

    if (n_sed_i == 1) {
        SolverReal flux_qi = SolverReal(0.0), flux_qir = SolverReal(0.0),
                   flux_bir = SolverReal(0.0), flux_ni = SolverReal(0.0);
        for (int k = k_top_ice; k >= 0; --k) {
            Real qi_k = Real(0.0), qir_k = Real(0.0), bir_k = Real(0.0), ni_k = Real(0.0);
            if constexpr (IsCat2) {
                qi_k = col.get_qi2(k);
                if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                qir_k = col.get_qir2(k); bir_k = col.get_bir2(k); ni_k = col.get_ni2(k);
            } else {
                qi_k = static_cast<Real>(col.qi(k));
                if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                qir_k = static_cast<Real>(col.qir(k));
                bir_k = static_cast<Real>(col.bir(k));
                ni_k  = static_cast<Real>(col.ni(k));
            }
            const Real rho_f = (k < P3_SED_BUF) ? buf.rho(k) : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
            const SolverReal mass_k = (k < P3_SED_BUF)
                                          ? static_cast<SolverReal>(buf.mass(k))
                                          : (static_cast<SolverReal>(rho_f) *
                                             static_cast<SolverReal>(Kokkos::max(Real(1.0), col.dz_s(k))));
            Real qi_o = Real(0.0), qir_o = Real(0.0), bir_o = Real(0.0), ni_o = Real(0.0);
            const SolverReal flux_qi_in = flux_qi;
            p3_sediment_ice_cell<IsCat2>(qi_k, qir_k, bir_k, ni_k, rho_f, mass_k, dt_sed_i,
                                         flux_qi, flux_qir, flux_bir, flux_ni, qi_o, qir_o, bir_o, ni_o);
            Real qi_st = qi_o;
            if constexpr (IsCat2) {
                col.set_ice2(k, qi_o, qir_o, bir_o, ni_o);
                qi_st = col.get_qi2(k);
            } else {
                col.qi(k) = qi_o; col.qir(k) = qir_o; col.bir(k) = bir_o; col.ni(k) = ni_o;
                qi_st = static_cast<Real>(col.qi(k));
            }
            if (qi_st != qi_o) {
                const SolverReal f_exact = flux_qi_in + mass_k * (static_cast<SolverReal>(qi_k) - static_cast<SolverReal>(qi_st)) / dt_sed_i;
                if (f_exact >= SolverReal(0.0)) {
                    flux_qi = f_exact;
                } else {
                    flux_qi = SolverReal(0.0);
                    const Real dq_rem = static_cast<Real>((f_exact * dt_sed_i) / mass_k);
                    if (col.qv(k) + dq_rem >= Real(0.0)) col.qv(k) += dq_rem;
                }
            }
        }
        precip_ice_acc = dt_sed_i * flux_qi;
    } else if (k_top_ice < P3_SED_BUF) {
        for (int k = 0; k <= k_top_ice; ++k) {
            if constexpr (IsCat2) {
                buf.s0(k) = col.get_qi2(k); buf.s1(k) = col.get_qir2(k);
                buf.s2(k) = col.get_bir2(k); buf.s3(k) = col.get_ni2(k);
            } else {
                buf.s0(k) = static_cast<Real>(col.qi(k)); buf.s1(k) = static_cast<Real>(col.qir(k));
                buf.s2(k) = static_cast<Real>(col.bir(k)); buf.s3(k) = static_cast<Real>(col.ni(k));
            }
        }
        for (int sed = 0; sed < n_sed_i; ++sed) {
            SolverReal flux_qi = SolverReal(0.0), flux_qir = SolverReal(0.0),
                       flux_bir = SolverReal(0.0), flux_ni = SolverReal(0.0);
            for (int k = k_top_ice; k >= 0; --k) {
                const Real qi_k = buf.s0(k);
                if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                Real qi_o = Real(0.0), qir_o = Real(0.0), bir_o = Real(0.0), ni_o = Real(0.0);
                p3_sediment_ice_cell<IsCat2>(qi_k, buf.s1(k), buf.s2(k), buf.s3(k),
                                             buf.rho(k), static_cast<SolverReal>(buf.mass(k)), dt_sed_i,
                                             flux_qi, flux_qir, flux_bir, flux_ni, qi_o, qir_o, bir_o, ni_o);
                buf.s0(k) = qi_o; buf.s1(k) = qir_o; buf.s2(k) = bir_o; buf.s3(k) = ni_o;
            }
            precip_ice_acc += dt_sed_i * flux_qi;
        }
        for (int k = 0; k <= k_top_ice; ++k) {
            Real qi_st = buf.s0(k);
            if constexpr (IsCat2) {
                col.set_ice2(k, buf.s0(k), buf.s1(k), buf.s2(k), buf.s3(k));
                qi_st = col.get_qi2(k);
            } else {
                col.qi(k) = buf.s0(k); col.qir(k) = buf.s1(k);
                col.bir(k) = buf.s2(k); col.ni(k) = buf.s3(k);
                qi_st = static_cast<Real>(col.qi(k));
            }
            const Real dq_i = buf.s0(k) - qi_st;
            if (dq_i != Real(0.0)) {
                if (col.qv(k) + dq_i >= Real(0.0)) {
                    col.qv(k) += dq_i;
                } else {
                    const SolverReal dm_i = static_cast<SolverReal>(buf.mass(k)) * static_cast<SolverReal>(dq_i);
                    if (precip_ice_acc + dm_i >= SolverReal(0.0)) precip_ice_acc += dm_i;
                }
            }
        }
    } else {
        for (int sed = 0; sed < n_sed_i; ++sed) {
            SolverReal flux_qi = SolverReal(0.0), flux_qir = SolverReal(0.0),
                       flux_bir = SolverReal(0.0), flux_ni = SolverReal(0.0);
            for (int k = k_top_ice; k >= 0; --k) {
                Real qi_k = Real(0.0), qir_k = Real(0.0), bir_k = Real(0.0), ni_k = Real(0.0);
                if constexpr (IsCat2) {
                    qi_k = col.get_qi2(k);
                    if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                    qir_k = col.get_qir2(k); bir_k = col.get_bir2(k); ni_k = col.get_ni2(k);
                } else {
                    qi_k = static_cast<Real>(col.qi(k));
                    if (qi_k <= q_tiny && flux_qi <= SolverReal(0.0)) continue;
                    qir_k = static_cast<Real>(col.qir(k));
                    bir_k = static_cast<Real>(col.bir(k));
                    ni_k  = static_cast<Real>(col.ni(k));
                }
                const Real rho_f = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                const SolverReal mass_k = static_cast<SolverReal>(rho_f) *
                                          static_cast<SolverReal>(Kokkos::max(Real(1.0), col.dz_s(k)));
                Real qi_o = Real(0.0), qir_o = Real(0.0), bir_o = Real(0.0), ni_o = Real(0.0);
                const SolverReal flux_qi_in = flux_qi;
                p3_sediment_ice_cell<IsCat2>(qi_k, qir_k, bir_k, ni_k, rho_f, mass_k, dt_sed_i,
                                             flux_qi, flux_qir, flux_bir, flux_ni, qi_o, qir_o, bir_o, ni_o);
                Real qi_st = qi_o;
                if constexpr (IsCat2) {
                    col.set_ice2(k, qi_o, qir_o, bir_o, ni_o);
                    qi_st = col.get_qi2(k);
                } else {
                    col.qi(k) = qi_o; col.qir(k) = qir_o; col.bir(k) = bir_o; col.ni(k) = ni_o;
                    qi_st = static_cast<Real>(col.qi(k));
                }
                if (qi_st != qi_o) {
                    const SolverReal f_exact = flux_qi_in + mass_k * (static_cast<SolverReal>(qi_k) - static_cast<SolverReal>(qi_st)) / dt_sed_i;
                    if (f_exact >= SolverReal(0.0)) {
                        flux_qi = f_exact;
                    } else {
                        flux_qi = SolverReal(0.0);
                        const Real dq_rem = static_cast<Real>((f_exact * dt_sed_i) / mass_k);
                        if (col.qv(k) + dq_rem >= Real(0.0)) col.qv(k) += dq_rem;
                    }
                }
            }
            precip_ice_acc += dt_sed_i * flux_qi;
        }
    }
    col.add_precip_ice(static_cast<Real>(precip_ice_acc));
}

// Shared column-local P3 microphysics kernel (Morrison & Milbrandt 2015 + 2M Twomey cloud):
// Called identically across ECHO's 4D RK3-HEVI engine and column-generic dynamical cores.
//
// Required ColumnAccessor methods:
//   Real& thp(int k);  Real pip(int k) const;  Real w_half(int k) const;
//   Real& qv(int k);   Real& qc(int k);   Real& nc(int k);
//   Real& qr(int k);   Real& nr(int k);
//   Real& qi(int k);   Real& qir(int k);  Real& bir(int k);  Real& ni(int k);
//   Real th_bar(int k) const; Real pi_bar(int k) const; Real rho_bar(int k) const; Real dz_s(int k) const;
//   Real land_frac() const;
//   void add_precip_rain(Real dmm);  void add_precip_ice(Real dmm);
// Optional Stage-B 2-cat ColumnAccessor methods (required ONLY when Enable2Cat == true):
//   Real get_qi2(int k) const;  Real get_qir2(int k) const;
//   Real get_bir2(int k) const; Real get_ni2(int k) const;
//   void set_ice2(int k, Real qi2_v, Real qir2_v, Real bir2_v, Real ni2_v);
template <bool Enable2Cat = false, typename ColumnAccessor, typename SedBufAccessor>
ECHO_INLINE void step_p3_column_impl(ColumnAccessor& col, SedBufAccessor& buf,
                                     int nz, double dt, bool enable_ice,
                                     Real nc0, int n_substeps = 1) {
    constexpr Real q_tiny = Real(1.0e-12);
    constexpr Real cp_r   = static_cast<Real>(phys::cp);
    constexpr Real lv_r   = static_cast<Real>(phys::Lv);
    constexpr Real lf_r   = static_cast<Real>(phys::Lf);
    constexpr Real ls_r   = static_cast<Real>(phys::Ls);
    constexpr Real rv_r   = static_cast<Real>(phys::Rv);
    constexpr Real t0_r   = static_cast<Real>(phys::T0);
    constexpr Real p0_r   = static_cast<Real>(phys::p0);

    // P3-C: Calm stratiform n_sub=1 fast path — keep full n_substeps (>=2) whenever convective
    // updrafts/downdrafts (|w| >= 1 m/s) or heavy condensate (max(qc,qr,qi,qi2) >= 0.5 g/kg) are
    // present; calm stratiform/cirrus columns run 1 Phase-1 pass while Phase-2 sedimentation
    // still substeps independently via exact per-column Courant n_sed = ceil(cfl).
    int nsub = (n_substeps > 1) ? n_substeps : 1;
    if (nsub > 1) {
        bool need_substep = false;
        for (int k = 0; k < nz; ++k) {
            bool has_heavy_i2 = false;
            if constexpr (Enable2Cat) {
                has_heavy_i2 = (enable_ice && col.get_qi2(k) >= Real(5.0e-4));
            }
            if (static_cast<Real>(col.qc(k)) >= Real(5.0e-4) || static_cast<Real>(col.qr(k)) >= Real(5.0e-4) ||
                (enable_ice && static_cast<Real>(col.qi(k)) >= Real(5.0e-4)) || has_heavy_i2 ||
                Kokkos::abs(col.w_half(k)) >= Real(1.0)) {
                need_substep = true;
                break;
            }
        }
        if (!need_substep) nsub = 1;
    }

    const double dt_sub = dt / static_cast<double>(nsub);
    const Real dt_r = static_cast<Real>(dt_sub);
    const SolverReal dt_s = static_cast<SolverReal>(dt_sub);

    const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_frac()));
    // Sublinear Twomey CCN scaling anchored at default p3_nc0 = 1.0e8 kg^-1 (condensational
    // supersaturation depletion limits Nc growth when aerosol loading nc0 increases).
    const Real ccn_scale = fast_pow_pos(Kokkos::max(Real(0.05), nc0 / Real(1.0e8)), Real(0.25));
    // Twomey CCN spectrum C [kg^-1 at 1% supersat]: continental/urban 4.0e8 vs clean lake/marine 1.0e8
    const Real c_ccn = ccn_scale * (f_land * Real(4.0e8) + (Real(1.0) - f_land) * Real(1.0e8));

    int k_metric_loaded = -1;

    int k_scan_max = nz - 1;
    for (int sub = 0; sub < nsub; ++sub) {
        bool col_any_active = false;
        int  k_top_rain     = -1;
        int  k_top_ice      = -1;
        int  k_top_ice2     = -1;
        int  k_top_active   = -1;

        // Phase 1: Local thermodynamic & microphysical conversions across active levels [0, k_scan_max]
        for (int k = 0; k <= k_scan_max; ++k) {
            Real qv_k  = Kokkos::max(Real(0.0), col.qv(k));
            Real qc_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.qc(k)));
            Real qr_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.qr(k)));
            Real qi_k  = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.qi(k))) : Real(0.0);
            Real qi2_k = Real(0.0);
            if constexpr (Enable2Cat) {
                qi2_k = enable_ice ? Kokkos::max(Real(0.0), col.get_qi2(k)) : Real(0.0);
            }

            // Ultra-fast dry-stratosphere skip BEFORE computing p_tot / T / esat_liquid / esat_ice
            // C1-TRAP-3: always include qi2_k so a pure falling Cat-2 hail shaft in dry air is never skipped!
            const bool any_cond = (qc_k > q_tiny) || (qr_k > q_tiny) || (qi_k > q_tiny) || (qi2_k > q_tiny);
            if (!any_cond && qv_k <= Real(1.0e-6)) {
                continue;
            }

            Real pi_tot = Kokkos::max(Real(0.05), col.pi_bar(k) + col.pip(k));
            Real p_tot  = Kokkos::max(Real(100.0), fast_p_from_pi(pi_tot, p0_r));
            Real th_tot = col.th_bar(k) + col.thp(k);
            Real T      = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));

            // Fast clear-sky skip
            Real es_l0 = p3_esat_liquid(T);
            Real qs_l0 = qsat_from_es(es_l0, p_tot);
            if (!any_cond && qv_k <= qs_l0) {
                if (!enable_ice || T >= Real(268.15)) {
                    continue;
                }
                Real es_i0 = p3_esat_ice(T);
                Real qs_i0 = qsat_from_es(es_i0, p_tot);
                if (qv_k <= Real(1.15) * qs_i0) {
                    continue;
                }
            }
            col_any_active = true;
            k_top_active   = k;

            Real rho   = Kokkos::max(Real(1.0e-4), col.rho_bar(k));
            Real nc_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.nc(k)));
            Real nr_k  = Kokkos::max(Real(0.0), static_cast<Real>(col.nr(k)));
            Real qir_k = enable_ice ? Kokkos::min(qi_k, Kokkos::max(Real(0.0), static_cast<Real>(col.qir(k)))) : Real(0.0);
            Real bir_k = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.bir(k))) : Real(0.0);
            Real ni_k  = enable_ice ? Kokkos::max(Real(0.0), static_cast<Real>(col.ni(k))) : Real(0.0);
            Real qir2_k = Real(0.0), bir2_k = Real(0.0), ni2_k = Real(0.0);
            if constexpr (Enable2Cat) {
                if (enable_ice) {
                    qir2_k = Kokkos::min(qi2_k, Kokkos::max(Real(0.0), col.get_qir2(k)));
                    bir2_k = Kokkos::max(Real(0.0), col.get_bir2(k));
                    ni2_k  = Kokkos::max(Real(0.0), col.get_ni2(k));
                }
            }

            // Twomey (1959) updraft CCN activation (0.25 m/s subgrid turbulent activation floor +
            // condensational supersaturation depletion cap at 0.45% so marine stratiform stays ~55-70 cm^-3,
            // continental stays ~215-260 cm^-3, and strong convective updrafts never over-suppress warm rain)
            Real w_up = Kokkos::max(Real(0.25), Real(0.5) * (col.w_half(k) + col.w_half(k + 1)));
            Real s_max_pct = Kokkos::min(Real(0.45), Real(0.36) * fast_pow_pos(w_up, Real(0.35)));
            Real n_act_twomey = c_ccn * Kokkos::sqrt(s_max_pct);

            if (qc_k > q_tiny && nc_k < Real(1.0)) {
                nc_k = n_act_twomey;
            }
            if (qr_k > q_tiny && nr_k < Real(1.0)) {
                nr_k = qr_k / (static_cast<Real>(phys::pi_num / 6.0) * Real(1000.0) * Real(1.0e-9));
            }
            if (enable_ice && qi_k > q_tiny && ni_k < Real(1.0)) {
                ni_k = Kokkos::max(Real(100.0), qi_k / Real(1.0e-8));
            }
            if constexpr (Enable2Cat) {
                if (enable_ice && qi2_k > q_tiny && ni2_k < Real(1.0)) {
                    ni2_k = Kokkos::max(Real(10.0), p3_ice_ni_min<true>(qi2_k, qir2_k, bir2_k));
                }
            }

            // 1A. Warm-Rain Processes (Khairoutdinov & Kogan 2000)
            if (qc_k > q_tiny) {
                Real nc_cm3 = Kokkos::max(Real(10.0), Kokkos::min(Real(2000.0), nc_k * rho * Real(1.0e-6)));
                Real auto_rate = Real(1350.0) * fast_pow_pos(qc_k, Real(2.47)) *
                                 fast_pow_pos(nc_cm3, Real(-1.79));
                Real dq_auto = Kokkos::min(qc_k, auto_rate * dt_r);

                Real dq_accr = Real(0.0);
                if (qr_k > q_tiny) {
                    Real accr_rate = Real(67.0) * fast_pow_pos(qc_k * qr_k, Real(1.15));
                    dq_accr = Kokkos::min(qc_k - dq_auto, accr_rate * dt_r);
                }

                Real d_warm = dq_auto + dq_accr;
                Real frac_w = d_warm / Kokkos::max(q_tiny, qc_k);
                qc_k -= d_warm;
                nc_k *= Kokkos::max(Real(0.0), Real(1.0) - frac_w);
                qr_k += d_warm;
                nr_k += dq_auto / Real(6.545e-11);
            }

            // Rain self-collection & collisional breakup (unconditionally stable for any dt_r)
            if (qr_k > q_tiny) {
                Real d_r = Real(0.0), vtm = Real(0.0), vtn = Real(0.0);
                compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtm, vtn);
                // Morrison & Milbrandt (2015) P3 rain self-collection / breakup threshold
                // (d_th = 0.90 mm -> equilibrium D_v,eq = 1.201 mm, D_mean = 0.66 mm):
                // preserves light/moderate stratiform snowmelt rain (D_v < 0.90 mm bit-identical)
                // while preventing convective rain from over-coalescing to D_0 = 3.0 mm.
                Real ec = (d_r < Real(0.90e-3))
                              ? Real(1.0)
                              : Kokkos::max(Real(-5.0), Real(2.0) - p3_fast_exp(Real(2300.0) * (d_r - Real(0.90e-3))));
                Real rate_sc = Real(5.78) * ec * rho * qr_k * dt_r;
                Real nr_new = (rate_sc >= Real(0.0))
                                  ? (nr_k * p3_fast_exp(-rate_sc))
                                  : (nr_k * Kokkos::min(Real(4.0), Real(1.0) - rate_sc));
                nr_k = Kokkos::max(qr_k / Real(6.5e-5), Kokkos::min(qr_k / Real(2.0e-11), nr_new));
            }

            // 1B. P3 Cold / Mixed-Phase Ice & Rime Processes (1-cat bit-identical when Enable2Cat=false)
            if (enable_ice) {
                // Homogeneous freezing below -40 C
                if (T < Real(233.15)) {
                    if (qc_k > q_tiny) {
                        Real dqf = qc_k;
                        qc_k = Real(0.0);
                        nc_k = Real(0.0);
                        if constexpr (Enable2Cat) {
                            qi_k += dqf;
                            ni_k += dqf / Real(4.2e-12);
                        } else {
                            Real fr_hom = Real(0.0);
                            Real nuc_w_hom = p3_bimodal_nuc_weight(qi_k, qir_k, fr_hom);
                            if (fr_hom > Real(0.5) && nuc_w_hom < Real(0.99)) {
                                Real dq_accr_i = (Real(1.0) - nuc_w_hom) * dqf;
                                Real rho_r_cur = (bir_k > Real(1.0e-15) && qir_k > q_tiny)
                                                     ? Kokkos::max(Real(100.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                                     : Real(500.0);
                                qir_k += dq_accr_i;
                                bir_k += dq_accr_i / rho_r_cur;
                            }
                            qi_k += dqf;
                            ni_k += nuc_w_hom * (dqf / Real(4.2e-12));
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dqf;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                    if (qr_k > q_tiny) {
                        Real dqf = qr_k;
                        if constexpr (Enable2Cat) {
                            qi2_k  += dqf;
                            qir2_k += dqf;
                            bir2_k += dqf / Real(900.0);
                            ni2_k  += nr_k;
                        } else {
                            qi_k  += dqf;
                            qir_k += dqf;
                            bir_k += dqf / Real(900.0);
                            ni_k  += nr_k;
                        }
                        qr_k = Real(0.0);
                        nr_k = Real(0.0);
                        th_tot += (lf_r / (cp_r * pi_tot)) * dqf;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                }

                // Ice nucleation (Cooper 1986: requires liquid water OR >= 15% ice supersaturation [H3] + Bigg 1953)
                if (T < Real(268.15)) {
                    Real es_i = p3_esat_ice(T);
                    Real qs_i = qsat_from_es(es_i, p_tot);
                    Real super_i = qv_k - qs_i;
                    if ((qc_k > q_tiny || qv_k > Real(1.15) * qs_i) && super_i > Real(1.0e-6)) {
                        Real nuc_w = Real(1.0);
                        if constexpr (!Enable2Cat) {
                            Real fr_nuc = Real(0.0);
                            nuc_w = p3_bimodal_nuc_weight(qi_k, qir_k, fr_nuc);
                        }
                        Real dT_nuc = Kokkos::max(Real(0.0), Kokkos::min(Real(45.0), t0_r - T));
                        Real n_cooper = Real(5.0) * p3_fast_exp(Real(0.304) * dT_nuc) / rho;
                        n_cooper = Kokkos::min(Real(5.0e5), n_cooper) * nuc_w;
                        if (ni_k < n_cooper) {
                            Real dn_nuc = n_cooper - ni_k;
                            Real dq_nuc = Kokkos::min(Real(0.5) * super_i, dn_nuc * Real(1.0e-12));
                            qv_k -= dq_nuc;
                            qi_k += dq_nuc;
                            ni_k += dq_nuc / Real(1.0e-12);
                            th_tot += (ls_r / (cp_r * pi_tot)) * dq_nuc;
                            T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                        }
                    }

                    // Bigg (1953) / Morrison & Milbrandt (2015) immersion freezing of cloud droplets & raindrops
                    if (qc_k > q_tiny && T < Real(269.15)) {
                        Real exp_b = p3_fast_exp(Real(0.66) * Kokkos::max(Real(0.0), Kokkos::min(Real(36.0), t0_r - T))) - Real(1.0);
                        Real nc_safe = Kokkos::max(Real(1.0e5), nc_k);
                        Real v_drop_c = qc_k / (static_cast<Real>(phys::rho_w) * nc_safe);
                        Real prob_frz = Real(1.0) - p3_fast_exp(-Real(100.0) * v_drop_c * exp_b * dt_r);
                        Real dq_imm = qc_k * prob_frz;
                        Real dn_imm = nc_k * prob_frz;
                        qc_k -= dq_imm;
                        nc_k = Kokkos::max(Real(0.0), nc_k - dn_imm);
                        if constexpr (Enable2Cat) {
                            qi_k += dq_imm;
                            ni_k += dn_imm;
                        } else {
                            Real fr_b = Real(0.0);
                            Real nuc_w_b = p3_bimodal_nuc_weight(qi_k, qir_k, fr_b);
                            if (fr_b > Real(0.5) && nuc_w_b < Real(0.99)) {
                                Real dq_accr_i = (Real(1.0) - nuc_w_b) * dq_imm;
                                Real rho_r_cur = (bir_k > Real(1.0e-15) && qir_k > q_tiny)
                                                     ? Kokkos::max(Real(100.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                                     : Real(500.0);
                                qir_k += dq_accr_i;
                                bir_k += dq_accr_i / rho_r_cur;
                            }
                            qi_k += dq_imm;
                            ni_k += nuc_w_b * dn_imm;
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dq_imm;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                    if (qr_k > q_tiny && T < Real(269.15)) {
                        Real exp_b = p3_fast_exp(Real(0.66) * Kokkos::max(Real(0.0), Kokkos::min(Real(36.0), t0_r - T))) - Real(1.0);
                        Real nr_safe = Kokkos::max(Real(1.0), nr_k);
                        Real v_drop_r = qr_k / (static_cast<Real>(phys::rho_w) * nr_safe);
                        Real prob_r = Real(1.0) - p3_fast_exp(-Real(100.0) * v_drop_r * exp_b * dt_r);
                        Real dq_rfrz = qr_k * prob_r;
                        Real dn_rfrz = nr_k * prob_r;
                        qr_k -= dq_rfrz;
                        nr_k = Kokkos::max(Real(0.0), nr_k - dn_rfrz);
                        if constexpr (Enable2Cat) {
                            qi2_k  += dq_rfrz;
                            qir2_k += dq_rfrz;
                            bir2_k += dq_rfrz / Real(900.0);
                            ni2_k  += dn_rfrz;
                        } else {
                            qi_k  += dq_rfrz;
                            qir_k += dq_rfrz;
                            bir_k += dq_rfrz / Real(900.0);
                            ni_k  += dn_rfrz;
                        }
                        th_tot += (lf_r / (cp_r * pi_tot)) * dq_rfrz;
                        T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                    }
                }

                // Active ice interactions (shared lean helpers; Cat 2 runs first when Enable2Cat=true)
                if constexpr (Enable2Cat) {
                    if (qi2_k > q_tiny) {
                        if (T < t0_r) {
                            p3_ice_subzero_step<true, true>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                            qv_k, qc_k, nc_k, qr_k, nr_k,
                                                            qi2_k, qir2_k, bir2_k, ni2_k, qi_k, ni_k);
                        } else {
                            p3_ice_melt_wetbulb<true>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                      qv_k, qr_k, nr_k, qi2_k, qir2_k, bir2_k, ni2_k);
                        }
                    }
                    if (qi_k > q_tiny) {
                        if (T < t0_r) {
                            Real dummy_q = Real(0.0), dummy_n = Real(0.0);
                            p3_ice_subzero_step<true, false>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                             qv_k, qc_k, nc_k, qr_k, nr_k,
                                                             qi_k, qir_k, bir_k, ni_k, dummy_q, dummy_n);
                        } else {
                            p3_ice_melt_wetbulb<false>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                       qv_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k);
                        }
                    }
                    p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                    p3_ice_sanitize<true>(qi2_k, qir2_k, bir2_k, ni2_k);
                    p3_ice_intercategory_transfers(T, rho, dt_r,
                                                   qi_k, qir_k, bir_k, ni_k,
                                                   qi2_k, qir2_k, bir2_k, ni2_k);
                    p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                    p3_ice_sanitize<true>(qi2_k, qir2_k, bir2_k, ni2_k);
                } else {
                    if (qi_k > q_tiny) {
                        if (T < t0_r) {
                            Real dummy_q = Real(0.0), dummy_n = Real(0.0);
                            p3_ice_subzero_step<false, false>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                              qv_k, qc_k, nc_k, qr_k, nr_k,
                                                              qi_k, qir_k, bir_k, ni_k, dummy_q, dummy_n);
                        } else {
                            p3_ice_melt_wetbulb<false>(T, th_tot, pi_tot, p_tot, rho, dt_r,
                                                       qv_k, qr_k, nr_k, qi_k, qir_k, bir_k, ni_k);
                        }
                    }
                    p3_ice_sanitize<false>(qi_k, qir_k, bir_k, ni_k);
                }
            }

            // 1C-pre. Quick subsaturated cloud evaporation BEFORE rain evaporation so trace qc
            //         never blocks cold-pool rain evaporation in subsaturated downdrafts!
            if (qc_k > q_tiny) {
                Real qc_pre = qc_k;
                for (int iter = 0; iter < 2; ++iter) {
                    Real es_l = p3_esat_liquid(T);
                    Real qs_l = qsat_from_es(es_l, p_tot);
                    if (qv_k >= qs_l || qc_k <= q_tiny) break;
                    Real dqs_dT = qs_l * lv_r / (rv_r * T * T);
                    Real dq_ev  = Kokkos::min(qc_k, (qs_l - qv_k) / (Real(1.0) + (lv_r / cp_r) * dqs_dT));
                    qv_k   += dq_ev;
                    qc_k    = Kokkos::max(Real(0.0), qc_k - dq_ev);
                    th_tot -= (lv_r / (cp_r * pi_tot)) * dq_ev;
                    T       = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                }
                if (qc_k <= q_tiny) {
                    qc_k = Real(0.0);
                    nc_k = Real(0.0);
                } else if (qc_k < qc_pre) {
                    nc_k *= Kokkos::sqrt(Kokkos::max(Real(0.0), qc_k / qc_pre));
                }
            }

            // 1C. Rain Evaporation in Sub-Saturated Air
            if (qr_k > q_tiny && qc_k <= q_tiny) {
                Real es_l = p3_esat_liquid(T);
                Real qs_l = qsat_from_es(es_l, p_tot);
                if (qv_k < qs_l) {
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(qr_k, nr_k, rho, d_r, vtr_m, vtr_n);
                    Real dv = Real(2.11e-5) * fast_pow_pos(T / t0_r, Real(1.94)) * (p0_r / p_tot);
                    Real ka = Real(2.43e-2) * (T / t0_r);
                    Real ab_l = Kokkos::max(Real(1.0),
                                            (lv_r * lv_r) / (ka * rv_r * T * T) +
                                            (rv_r * T) / (dv * Kokkos::max(Real(1.0), es_l)));
                    Real re_r = rho * vtr_m * d_r / Real(1.7e-5);
                    Real f_vent = Real(0.78) + Real(0.31) * Kokkos::sqrt(Kokkos::max(Real(0.0), re_r));
                    Real sub_sat = (qs_l - qv_k) / Kokkos::max(Real(1.0e-8), qs_l);
                    Real evap_rate = Real(2.0) * static_cast<Real>(phys::pi_num) * nr_k *
                                     d_r * f_vent * sub_sat / ab_l;
                    Real max_evap = (qs_l - qv_k) /
                                    (Real(1.0) + (lv_r * lv_r * qs_l) / (cp_r * rv_r * T * T));
                    Real dq_evap = Kokkos::min(qr_k, Kokkos::min(max_evap, evap_rate * dt_r));
                    Real frac_e = dq_evap / Kokkos::max(q_tiny, qr_k);
                    qr_k = Kokkos::max(Real(0.0), qr_k - dq_evap);
                    nr_k *= (Real(1.0) - frac_e);
                    qv_k += dq_evap;
                    th_tot -= (lv_r / (cp_r * pi_tot)) * dq_evap;
                    T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
                }
            }

            // 1D. Exact 2-Iteration Cloud Water Saturation Adjustment + Twomey Activation
            Real qc_before_sat = qc_k;
            for (int iter = 0; iter < 2; ++iter) {
                Real es_l = p3_esat_liquid(T);
                Real qs_l = qsat_from_es(es_l, p_tot);
                Real dqs_dT = qs_l * lv_r / (rv_r * T * T);
                Real dq = (qv_k - qs_l) / (Real(1.0) + (lv_r / cp_r) * dqs_dT);
                if (dq < Real(0.0)) {
                    dq = Kokkos::max(-qc_k, dq);
                } else {
                    dq = Kokkos::min(qv_k, dq);
                }
                qv_k -= dq;
                qc_k += dq;
                th_tot += (lv_r / (cp_r * pi_tot)) * dq;
                T = Kokkos::max(Real(150.0), Kokkos::min(Real(380.0), th_tot * pi_tot));
            }

            if (qc_k > q_tiny) {
                if (qc_k > qc_before_sat + q_tiny) {
                    nc_k = Kokkos::max(nc_k, n_act_twomey);
                } else if (qc_k < qc_before_sat && qc_before_sat > q_tiny) {
                    nc_k *= Kokkos::sqrt(qc_k / qc_before_sat);
                }
                Real nc_min = qc_k / Real(1.796e-10);
                Real nc_max = qc_k / Real(1.131e-13);
                nc_k = Kokkos::max(nc_min, Kokkos::min(nc_max, nc_k));
            } else {
                nc_k = Real(0.0);
            }

            const Real qv_w = Kokkos::max(Real(0.0), qv_k);
            const Real qc_w = Kokkos::max(Real(0.0), qc_k);
            const Real qr_w = Kokkos::max(Real(0.0), qr_k);
            col.thp(k) = th_tot - col.th_bar(k);
            col.qc(k)  = qc_w;
            col.nc(k)  = (qc_k > q_tiny) ? Kokkos::max(Real(0.0), nc_k) : Real(0.0);
            col.qr(k)  = qr_w;
            col.nr(k)  = (qr_k > q_tiny) ? Kokkos::max(Real(0.0), nr_k) : Real(0.0);
            Real dq_bf = (qc_w - static_cast<Real>(col.qc(k))) +
                         (qr_w - static_cast<Real>(col.qr(k)));
            if (qr_k > q_tiny) k_top_rain = k;
            if (enable_ice) {
                col.qi(k)  = qi_k;
                col.qir(k) = qir_k;
                col.bir(k) = bir_k;
                col.ni(k)  = (qi_k > q_tiny) ? ni_k : Real(0.0);
                dq_bf += (qi_k - static_cast<Real>(col.qi(k)));
                if (qi_k > q_tiny) k_top_ice = k;
                if constexpr (Enable2Cat) {
                    col.set_ice2(k, qi2_k, qir2_k, bir2_k, (qi2_k > q_tiny) ? ni2_k : Real(0.0));
                    dq_bf += (qi2_k - col.get_qi2(k));
                    if (qi2_k > q_tiny) k_top_ice2 = k;
                }
            }
            col.qv(k) = (dq_bf != Real(0.0) && qv_w + dq_bf >= Real(0.0)) ? (qv_w + dq_bf) : qv_w;
        }

        // Exact clear-sky early exit: if no level was active and nothing can sediment,
        // subsequent substeps are mathematically identical no-ops!
        const bool col_has_rain = (k_top_rain >= 0);
        const bool col_has_ice  = (k_top_ice >= 0);
        const bool col_has_ice2 = (k_top_ice2 >= 0);
        if (!col_any_active && !col_has_rain && !col_has_ice && !col_has_ice2) break;

        // Narrow subsequent substep scans to the highest active/sedimenting level
        // (sedimentation only moves condensate downward, so dry levels above stay inactive).
        int k_top_max = (k_top_rain > k_top_ice) ? k_top_rain : k_top_ice;
        if (k_top_ice2 > k_top_max) k_top_max = k_top_ice2;
        k_scan_max = (k_top_active > k_top_max) ? k_top_active : k_top_max;

        // Phase 2: Exactly Mass-Conserving Top-Down Implicit Sedimentation with
        //          Decoupled Split (n_sed_rain, n_sed_ice, n_sed_ice2) Courant Substepping &
        //          Sequential Column-Local Buffer Reuse (0 B extra SMEM for Cat 2!)
        if (!col_has_rain && !col_has_ice && !col_has_ice2) continue;

        // 2A. Rain Sedimentation [0 .. k_top_rain]
        if (col_has_rain) {
            SolverReal precip_rain_acc = SolverReal(0.0);
            Real cfl_r = Real(0.0);
            Real dz_prev = Real(1.0);
            for (int k = 0; k <= k_top_rain; ++k) {
                const Real dz_k = Kokkos::max(Real(1.0), col.dz_s(k));
                const Real rho_k = Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                if (k < P3_SED_BUF && k > k_metric_loaded) {
                    buf.rho(k)  = rho_k;
                    buf.mass(k) = rho_k * dz_k;
                }
                const Real qr_k = static_cast<Real>(col.qr(k));
                if (qr_k > q_tiny) {
                    const Real dz_cfl = (k > 0) ? Kokkos::min(dz_k, dz_prev) : dz_k;
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(qr_k, static_cast<Real>(col.nr(k)), rho_k, d_r, vtr_m, vtr_n);
                    cfl_r = Kokkos::max(cfl_r, vtr_m * dt_r / dz_cfl);
                }
                dz_prev = dz_k;
            }
            if (k_top_rain < P3_SED_BUF && k_top_rain > k_metric_loaded) k_metric_loaded = k_top_rain;

            const int n_sed_r = Kokkos::max(1, Kokkos::min(16, static_cast<int>(Kokkos::ceil(cfl_r))));
            const SolverReal dt_sed_r = dt_s / static_cast<SolverReal>(n_sed_r);

            if (n_sed_r == 1) {
                // Zero-copy single-pass sweep (eliminates all local/SMEM buffer traffic when CFL <= 1)
                SolverReal flux_qr = SolverReal(0.0);
                SolverReal flux_nr = SolverReal(0.0);
                for (int k = k_top_rain; k >= 0; --k) {
                    const Real qr_k = static_cast<Real>(col.qr(k));
                    if (qr_k <= q_tiny && flux_qr <= SolverReal(0.0)) continue;
                    const Real nr_k = static_cast<Real>(col.nr(k));
                    const Real rho_f = (k < P3_SED_BUF) ? buf.rho(k) : Kokkos::max(Real(1.0e-5), col.rho_bar(k));
                    const SolverReal rho_k  = static_cast<SolverReal>(rho_f);
                    const SolverReal mass_k = (k < P3_SED_BUF)
                                                  ? static_cast<SolverReal>(buf.mass(k))
                                                  : (rho_k * static_cast<SolverReal>(Kokkos::max(Real(1.0), col.dz_s(k))));
                    const SolverReal qr_est = static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr / mass_k;
                    const SolverReal nr_est = static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr / mass_k;
                    Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                    compute_rain_fallspeed(static_cast<Real>(qr_est), static_cast<Real>(nr_est),
                                           rho_f, d_r, vtr_m, vtr_n);
                    const SolverReal flux_qr_in = flux_qr;
                    const SolverReal denom_qr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_m);
                    const SolverReal qr_new   = (mass_k * static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr) / denom_qr;
                    flux_qr = rho_k * static_cast<SolverReal>(vtr_m) * qr_new;
                    const SolverReal denom_nr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_n);
                    const SolverReal nr_new   = (mass_k * static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr) / denom_nr;
                    flux_nr = rho_k * static_cast<SolverReal>(vtr_n) * nr_new;
                    const Real qr_new_r = static_cast<Real>(qr_new);
                    col.qr(k) = qr_new_r;
                    col.nr(k) = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                    const Real qr_st = static_cast<Real>(col.qr(k));
                    if (qr_st != qr_new_r) {
                        const SolverReal f_exact = flux_qr_in + mass_k * (static_cast<SolverReal>(qr_k) - static_cast<SolverReal>(qr_st)) / dt_sed_r;
                        if (f_exact >= SolverReal(0.0)) {
                            flux_qr = f_exact;
                        } else {
                            flux_qr = SolverReal(0.0);
                            const Real dq_rem = static_cast<Real>((f_exact * dt_sed_r) / mass_k);
                            if (col.qv(k) + dq_rem >= Real(0.0)) col.qv(k) += dq_rem;
                        }
                    }
                }
                precip_rain_acc = dt_sed_r * flux_qr;
            } else if (k_top_rain < P3_SED_BUF) {
                for (int k = 0; k <= k_top_rain; ++k) {
                    buf.s0(k) = static_cast<Real>(col.qr(k));
                    buf.s1(k) = static_cast<Real>(col.nr(k));
                }
                for (int sed = 0; sed < n_sed_r; ++sed) {
                    SolverReal flux_qr = SolverReal(0.0);
                    SolverReal flux_nr = SolverReal(0.0);
                    for (int k = k_top_rain; k >= 0; --k) {
                        const Real qr_k = buf.s0(k);
                        if (qr_k <= q_tiny && flux_qr <= SolverReal(0.0)) continue;
                        const Real nr_k = buf.s1(k);
                        const Real rho_f = buf.rho(k);
                        const SolverReal rho_k  = static_cast<SolverReal>(rho_f);
                        const SolverReal mass_k = static_cast<SolverReal>(buf.mass(k));
                        const SolverReal qr_est = static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr / mass_k;
                        const SolverReal nr_est = static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr / mass_k;
                        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                        compute_rain_fallspeed(static_cast<Real>(qr_est), static_cast<Real>(nr_est),
                                               rho_f, d_r, vtr_m, vtr_n);

                        const SolverReal denom_qr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_m);
                        const SolverReal qr_new   = (mass_k * static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr) / denom_qr;
                        flux_qr = rho_k * static_cast<SolverReal>(vtr_m) * qr_new;

                        const SolverReal denom_nr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_n);
                        const SolverReal nr_new   = (mass_k * static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr) / denom_nr;
                        flux_nr = rho_k * static_cast<SolverReal>(vtr_n) * nr_new;

                        buf.s0(k) = static_cast<Real>(qr_new);
                        buf.s1(k) = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                    }
                    precip_rain_acc += dt_sed_r * flux_qr;
                }
                for (int k = 0; k <= k_top_rain; ++k) {
                    col.qr(k) = buf.s0(k);
                    col.nr(k) = buf.s1(k);
                    const Real dq_r = buf.s0(k) - static_cast<Real>(col.qr(k));
                    if (dq_r != Real(0.0)) {
                        if (col.qv(k) + dq_r >= Real(0.0)) {
                            col.qv(k) += dq_r;
                        } else {
                            const SolverReal dm_r = static_cast<SolverReal>(buf.mass(k)) * static_cast<SolverReal>(dq_r);
                            if (precip_rain_acc + dm_r >= SolverReal(0.0)) precip_rain_acc += dm_r;
                        }
                    }
                }
            } else {
                // Arbitrary-nz (> 64) multi-substep direct fallback
                for (int sed = 0; sed < n_sed_r; ++sed) {
                    SolverReal flux_qr = SolverReal(0.0);
                    SolverReal flux_nr = SolverReal(0.0);
                    for (int k = k_top_rain; k >= 0; --k) {
                        const Real qr_k = static_cast<Real>(col.qr(k));
                        if (qr_k <= q_tiny && flux_qr <= SolverReal(0.0)) continue;
                        const Real nr_k = static_cast<Real>(col.nr(k));
                        const SolverReal rho_k  = Kokkos::max(SolverReal(1.0e-5), static_cast<SolverReal>(col.rho_bar(k)));
                        const SolverReal mass_k = rho_k * Kokkos::max(SolverReal(1.0), static_cast<SolverReal>(col.dz_s(k)));
                        const SolverReal qr_est = static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr / mass_k;
                        const SolverReal nr_est = static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr / mass_k;
                        Real d_r = Real(0.0), vtr_m = Real(0.0), vtr_n = Real(0.0);
                        compute_rain_fallspeed(static_cast<Real>(qr_est), static_cast<Real>(nr_est),
                                               static_cast<Real>(rho_k), d_r, vtr_m, vtr_n);
                        const SolverReal flux_qr_in = flux_qr;
                        const SolverReal denom_qr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_m);
                        const SolverReal qr_new   = (mass_k * static_cast<SolverReal>(qr_k) + dt_sed_r * flux_qr) / denom_qr;
                        flux_qr = rho_k * static_cast<SolverReal>(vtr_m) * qr_new;
                        const SolverReal denom_nr = mass_k + dt_sed_r * rho_k * static_cast<SolverReal>(vtr_n);
                        const SolverReal nr_new   = (mass_k * static_cast<SolverReal>(nr_k) + dt_sed_r * flux_nr) / denom_nr;
                        flux_nr = rho_k * static_cast<SolverReal>(vtr_n) * nr_new;
                        const Real qr_new_r = static_cast<Real>(qr_new);
                        col.qr(k) = qr_new_r;
                        col.nr(k) = (qr_new > SolverReal(1.0e-12)) ? static_cast<Real>(nr_new) : Real(0.0);
                        const Real qr_st = static_cast<Real>(col.qr(k));
                        if (qr_st != qr_new_r) {
                            const SolverReal f_exact = flux_qr_in + mass_k * (static_cast<SolverReal>(qr_k) - static_cast<SolverReal>(qr_st)) / dt_sed_r;
                            if (f_exact >= SolverReal(0.0)) {
                                flux_qr = f_exact;
                            } else {
                                flux_qr = SolverReal(0.0);
                                const Real dq_rem = static_cast<Real>((f_exact * dt_sed_r) / mass_k);
                                if (col.qv(k) + dq_rem >= Real(0.0)) col.qv(k) += dq_rem;
                            }
                        }
                    }
                    precip_rain_acc += dt_sed_r * flux_qr;
                }
            }
            col.add_precip_rain(static_cast<Real>(precip_rain_acc));
        }

        // 2B. Cat-1 Ice Sedimentation [0 .. k_top_ice]
        if (col_has_ice) {
            p3_sediment_ice_column<false>(col, buf, k_top_ice, k_metric_loaded, dt_r, dt_s);
        }

        // 2C. Cat-2 Graupel/Hail Sedimentation [0 .. k_top_ice2] (reuses buf.s0..s3 -> 0 B extra SMEM!)
        if constexpr (Enable2Cat) {
            if (col_has_ice2) {
                p3_sediment_ice_column<true>(col, buf, k_top_ice2, k_metric_loaded, dt_r, dt_s);
            }
        }
    }
}

// Backward-compatible default entry point (thread-local buffer + zero-copy n_sed == 1 fast path)
template <bool Enable2Cat = false, typename ColumnAccessor>
ECHO_INLINE void step_p3_column(ColumnAccessor& col, int nz, double dt,
                                bool enable_ice, Real nc0, int n_substeps = 1) {
    LocalP3SedBuf buf;
    step_p3_column_impl<Enable2Cat>(col, buf, nz, dt, enable_ice, nc0, n_substeps);
}

// TeamPolicy / GPU shared-memory entry point (0 B thread-local spill; caller provides
// stride * P3_SED_SMEM_FLOATS_PER_THREAD floats of warp-strided shared memory).
template <bool Enable2Cat = false, typename ColumnAccessor>
ECHO_INLINE void step_p3_column_smem(ColumnAccessor& col, Real* smem_base, int tid, int stride,
                                     int nz, double dt, bool enable_ice,
                                     Real nc0, int n_substeps = 1) {
    SmemP3SedBuf buf{smem_base, tid, stride};
    step_p3_column_impl<Enable2Cat>(col, buf, nz, dt, enable_ice, nc0, n_substeps);
}

}  // namespace echo::microphysics
