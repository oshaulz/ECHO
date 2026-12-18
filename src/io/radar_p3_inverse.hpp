#pragma once

#include "core/types.hpp"

namespace echo::radar_p3 {

// Physical constants & bounds for exact analytical P3 reflectivity inversion
// matching src/ensemble/diagnostics.hpp::compute_p3_reflectivity_dbz.
constexpr double kN0Rain         = 8.0e6;   // Marshall-Palmer rain intercept [m^-4]
constexpr double kN0Snow         = 4.0e6;   // Unrimed snow intercept [m^-4] (blends to 4e4 for dense rimed hail)
constexpr double kQMaxHydrometeor = 0.008;  // Cap rain / ice mixing ratio [kg kg^-1] (8 g/kg supercell cores)
constexpr double kQTiny          = 1.0e-10; // Hydrometeor active threshold [kg kg^-1]
constexpr double kZeMin          = 1.0e-3;  // Minimum valid linear reflectivity [mm^6 m^-3] (-30 dBZ)
constexpr double kRhoAirMin      = 0.05;    // Safe lower bound on air density [kg m^-3]
constexpr double kRhoRimeMin     = 120.0;   // Unrimed dendrite / low-density rime lower bound [kg m^-3]
constexpr double kRhoRimeMax     = 800.0;   // Dense rimed graupel / hail upper bound [kg m^-3]
constexpr double kQcMax          = 0.0008;  // Maximum seeded updraft cloud water [kg kg^-1] (0.8 g/kg)
constexpr double kNcDefault      = 2.0e8;   // Twomey continental cloud droplet number [kg^-1]

// Diagnose exact Marshall-Palmer rain number concentration [kg^-1] from (qr, rho):
//   N(D) = N0r * exp(-lam * D), lam = (pi * rho_w * N0r / (rho * qr))^(1/4), Nr = N0r / (rho * lam).
ECHO_INLINE double diagnose_mp_nr(double qr, double rho) {
    if (qr <= kQTiny) return 0.0;
    const double rho_s = Kokkos::max(double(kRhoAirMin), rho);
    const double lam = Kokkos::pow((phys::pi_num * phys::rho_w * kN0Rain) / (rho_s * qr), 0.25);
    return Kokkos::max(1.0, kN0Rain / (rho_s * lam));
}

// Diagnose P3-consistent ice number concentration [kg^-1] from (qi, rho, f_rime):
//   N0i(f_rime) = 4e6 * 10^(-2 * f_rime) blends unrimed snow (4e6 m^-4) -> graupel/hail (4e4 m^-4).
ECHO_INLINE double diagnose_p3_ni(double qi, double rho, double f_rime) {
    if (qi <= kQTiny) return 0.0;
    const double rho_s = Kokkos::max(double(kRhoAirMin), rho);
    const double fr = Kokkos::max(0.0, Kokkos::min(1.0, f_rime));
    const double n0_i = kN0Snow * Kokkos::pow(10.0, -2.0 * fr);
    const double lam = Kokkos::pow((phys::pi_num * phys::rho_w * n0_i) / (rho_s * qi), 0.25);
    return Kokkos::max(1.0, n0_i / (rho_s * lam));
}

// Exact analytical inverse of compute_p3_reflectivity_dbz rain branch from linear Ze [mm^6 m^-3]:
//   Ze = 20 * rho * Nr * Dv^6 * 1e18 = 720 * N0r / lam^7 * 1e18.
ECHO_INLINE void invert_ze_to_p3_rain(double ze_eff, double rho,
                                      double& qr_tgt, double& nr_tgt) {
    if (ze_eff <= kZeMin) {
        qr_tgt = 0.0;
        nr_tgt = 0.0;
        return;
    }
    const double rho_s = Kokkos::max(double(kRhoAirMin), rho);
    const double lam = Kokkos::pow((720.0 * kN0Rain * 1.0e18) / ze_eff, 1.0 / 7.0);
    const double lam2 = lam * lam;
    const double qr_raw = (phys::pi_num * phys::rho_w * kN0Rain) / (rho_s * lam2 * lam2);
    qr_tgt = Kokkos::max(0.0, Kokkos::min(double(kQMaxHydrometeor), qr_raw));
    nr_tgt = diagnose_mp_nr(qr_tgt, rho_s);
}

// Exact analytical Marshall-Palmer rain inversion from reflectivity [dBZ].
ECHO_INLINE void invert_dbz_to_p3_rain(double dbz, double rho,
                                       double& qr_tgt, double& nr_tgt) {
    if (dbz <= -30.0) {
        qr_tgt = 0.0;
        nr_tgt = 0.0;
        return;
    }
    const double ze_eff = Kokkos::pow(10.0, 0.1 * Kokkos::min(85.0, dbz));
    invert_ze_to_p3_rain(ze_eff, rho, qr_tgt, nr_tgt);
}

// Gently nudge rain mass toward qr_tgt and diagnose physically consistent MP nr from post-nudge qr.
// Strict warm-cycle guard: never overwrites (qr, nr) where qr >= qr_tgt (protects mature DSDs).
ECHO_INLINE void nudge_p3_rain(double& qr, double& nr, double qr_tgt,
                               double weight, double rho) {
    const double w = Kokkos::max(0.0, Kokkos::min(1.0, weight));
    const double qt = Kokkos::max(0.0, Kokkos::min(double(kQMaxHydrometeor), qr_tgt));
    if (w <= 0.0 || qt <= kQTiny || qr >= qt) return;

    const double qr_old = Kokkos::max(0.0, qr);
    const double qr_new = Kokkos::min(double(kQMaxHydrometeor), qr_old + w * (qt - qr_old));
    qr = qr_new;
    nr = diagnose_mp_nr(qr_new, rho);
}

// Exact analytical inverse of compute_p3_reflectivity_dbz ice branch from linear Ze [mm^6 m^-3]:
//   Ze = psd_fac * rime_boost * 36 * N0i / lam^7 * 1e18
// with N0i(f_rime) = 4e6 * 10^(-2 * f_rime), rho_eff = (1 - fr)*100 + fr*rho_rime.
// Pass rho_rime < 0 to use the default f_rime-mapped rime density (300 + 500 * f_rime).
ECHO_INLINE void invert_ze_to_p3_ice(double ze_eff, double rho, double f_rime,
                                     double& qi_tgt, double& ni_tgt,
                                     double rho_rime = -1.0) {
    if (ze_eff <= kZeMin) {
        qi_tgt = 0.0;
        ni_tgt = 0.0;
        return;
    }
    const double rho_s = Kokkos::max(double(kRhoAirMin), rho);
    const double fr = Kokkos::max(0.0, Kokkos::min(1.0, f_rime));
    const double rr_raw = (rho_rime > 0.0) ? rho_rime : (300.0 + 500.0 * fr);
    const double rr = Kokkos::max(double(kRhoRimeMin), Kokkos::min(double(kRhoRimeMax), rr_raw));
    const double rho_eff = (1.0 - fr) * 100.0 + fr * rr;

    const double n0_i = kN0Snow * Kokkos::pow(10.0, -2.0 * fr);
    const double rime_boost = 0.208 * (0.8 + 0.5 * (rho_eff / 900.0));
    const double psd_fac = 6.0 + 12.0 * fr;

    const double lam = Kokkos::pow((psd_fac * rime_boost * 36.0 * n0_i * 1.0e18) / ze_eff, 1.0 / 7.0);
    const double lam2 = lam * lam;
    const double qi_raw = (phys::pi_num * phys::rho_w * n0_i) / (rho_s * lam2 * lam2);
    qi_tgt = Kokkos::max(0.0, Kokkos::min(double(kQMaxHydrometeor), qi_raw));
    ni_tgt = diagnose_p3_ni(qi_tgt, rho_s, fr);
}

// Exact analytical P3 ice inversion from reflectivity [dBZ].
ECHO_INLINE void invert_dbz_to_p3_ice(double dbz, double rho, double f_rime,
                                      double& qi_tgt, double& ni_tgt,
                                      double rho_rime = -1.0) {
    if (dbz <= -30.0) {
        qi_tgt = 0.0;
        ni_tgt = 0.0;
        return;
    }
    const double ze_eff = Kokkos::pow(10.0, 0.1 * Kokkos::min(85.0, dbz));
    invert_ze_to_p3_ice(ze_eff, rho, f_rime, qi_tgt, ni_tgt, rho_rime);
}

// Gently nudge P3 ice moments (qi, qir, bir, ni) toward target while preserving:
//   1) strict warm-cycle guard: never overwrites (qi, qir, bir, ni) where qi >= qi_tgt;
//   2) qir <= qi and effective rime density qir / bir in [120, 800] kg m^-3;
//   3) physically consistent post-nudge ni from diagnose_p3_ni(qi_new, rho, f_rime).
ECHO_INLINE void nudge_p3_ice(double& qi, double& qir, double& bir, double& ni,
                              double qi_tgt, double f_rime, double rho_rime,
                              double weight, double rho) {
    const double w = Kokkos::max(0.0, Kokkos::min(1.0, weight));
    const double qt = Kokkos::max(0.0, Kokkos::min(double(kQMaxHydrometeor), qi_tgt));
    if (w <= 0.0 || qt <= kQTiny || qi >= qt) return;

    const double fr = Kokkos::max(0.0, Kokkos::min(1.0, f_rime));
    const double rr = Kokkos::max(double(kRhoRimeMin), Kokkos::min(double(kRhoRimeMax), rho_rime));

    const double qi_old  = Kokkos::max(0.0, qi);
    const double qir_old = Kokkos::min(qi_old, Kokkos::max(0.0, qir));
    const double bir_old = Kokkos::max(0.0, bir);

    const double qi_new  = Kokkos::min(double(kQMaxHydrometeor), qi_old + w * (qt - qi_old));
    const double qir_tgt = fr * qt;
    const double dqir    = (qir_tgt > qir_old) ? (w * (qir_tgt - qir_old)) : 0.0;
    const double qir_new = Kokkos::min(qi_new, Kokkos::max(0.0, qir_old + dqir));

    double bir_new = 0.0;
    if (qir_new > kQTiny) {
        bir_new = bir_old + (qir_new - qir_old) / rr;
        const double bir_min = qir_new / kRhoRimeMax;
        const double bir_max = qir_new / kRhoRimeMin;
        bir_new = Kokkos::max(bir_min, Kokkos::min(bir_max, bir_new));
    }

    qi  = qi_new;
    qir = qir_new;
    bir = bir_new;
    ni  = diagnose_p3_ni(qi_new, rho, fr);
}

// Compute spread-preserving aloft moisture increment inside active radar echoes (>= 25 dBZ):
// strictly aloft (z_agl >= 600 m, zero PBL touch) and strictly subsaturated (0.96 * qsat_eff)
// so rain/ice evaporation shock is prevented without triggering a Step-1 deposition flash.
ECHO_INLINE double compute_core_qv_increment(double qv_ref, double qsat_eff,
                                             double z_agl, double dbz, double weight) {
    if (z_agl < 600.0 || dbz < 25.0 || weight <= 0.0 || qsat_eff <= 0.0) return 0.0;
    const double w = Kokkos::max(0.0, Kokkos::min(1.0, weight));
    const double q_tgt = 0.96 * qsat_eff;
    if (qv_ref >= q_tgt) return 0.0;
    return w * (q_tgt - qv_ref);
}

// In-place aloft moisture nudging inside active radar echoes (>= 25 dBZ, z_agl >= 600 m).
ECHO_INLINE void nudge_core_qv(double& qv, double qsat_eff,
                               double z_agl, double dbz, double weight) {
    qv += compute_core_qv_increment(qv, qsat_eff, z_agl, dbz, weight);
}

// Gently seed cloud liquid water (qc, nc) inside active aloft convective cores to fuel P3
// warm-rain accretion and graupel riming without artificial latent-heat detonation.
// Strict guards: dBZ >= 35, T_K > 243 K, z_agl >= 800 m, wa >= 0 (no PBL, no downdrafts),
// qc_tgt = min(0.0008, 0.15 * (qr_tgt + qi_tgt)), nc_tgt = 2.0e8 kg^-1 (bounded to P3 drop sizes).
ECHO_INLINE void seed_updraft_qc(double& qc, double& nc,
                                 double qr_tgt, double qi_tgt,
                                 double dbz, double T_K, double z_agl,
                                 double wa, double weight) {
    if (dbz < 35.0 || T_K <= 243.0 || z_agl < 800.0 || wa < 0.0 || weight <= 0.0) return;
    const double w = Kokkos::max(0.0, Kokkos::min(1.0, weight));
    const double qc_tgt = Kokkos::min(double(kQcMax), 0.15 * Kokkos::max(0.0, qr_tgt + qi_tgt));
    if (qc_tgt <= kQTiny || qc >= qc_tgt) return;

    const double qc_old = Kokkos::max(0.0, qc);
    const double qc_new = Kokkos::min(double(kQcMax), qc_old + w * (qc_tgt - qc_old));
    qc = qc_new;

    const double nc_min = qc_new / 1.796e-10;
    const double nc_max = qc_new / 1.131e-13;
    const double nc_tgt = Kokkos::max(nc_min, Kokkos::min(nc_max, double(kNcDefault)));
    nc = Kokkos::max(nc, nc_tgt);
}

}  // namespace echo::radar_p3
