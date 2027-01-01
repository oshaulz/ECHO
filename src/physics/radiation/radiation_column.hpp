#pragma once

#include "core/types.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "physics/surface/surface_column.hpp"

namespace echo::radiation {

constexpr int RAD_MAX_NZ = 128;
constexpr Real SIGMA_SB = Real(5.670374419e-8);  // Stefan-Boltzmann constant [W m^-2 K^-4]
constexpr Real SOLAR_S0 = Real(1361.0);          // Total solar irradiance [W m^-2]
// Cloud-fraction Exp-Random overlap decorrelation length for 2 km CRM resolution [m]
// (larger than 50-100 km GCM L_cf ~ 2000 m; condensate overlap uses alpha_i = alpha_cf^2 -> L_i = 2750 m).
constexpr Real CLOUD_OVERLAP_DECORR_M = Real(5500.0);

// Wave 3.3B calibrated biomass-burning wildfire smoke radiative parameters (Reid et al. 2005 / HRRR-Smoke):
//   - Mass extinction efficiency at 550 nm: 5.0 m^2/g = 5000 m^2/kg
//   - Single-scattering albedo (SW): omega_0 = 0.91 (produces both surface dimming & elevated plume heating)
//   - Asymmetry parameter (SW): g = 0.66
//   - Angstrom exponent alpha = 1.5 across ECHO's 4 SW bands (350, 550, 1000, 1800 nm)
//   - Column 550 nm AOD hard cap: tau_550 <= 4.0
//   - Tiny fine-mode LW absorption optical depth (Rayleigh small-particle IR limit ~0.0045 * tau_550; < 1 W/m^2 nocturnal LW)
constexpr Real SMOKE_EXT_550    = Real(5000.0);  // [m^2 kg^-1] (= 5.0 m^2 g^-1)
constexpr Real SMOKE_SSA_SW     = Real(0.91);
constexpr Real SMOKE_G_SW       = Real(0.66);
constexpr Real SMOKE_ANGSTROM   = Real(1.5);
constexpr Real SMOKE_AOD_CAP    = Real(4.0);
constexpr Real SMOKE_LW_EXT_FAC = Real(0.0045);  // Fine-mode 10 um LW absorption / 550 nm SW extinction (~0.027 * tau_SW_NIR2)

// Band-resolved wildfire smoke SW optical properties for ECHO's 4 SW bands [UV, Vis, NIR1, NIR2]
// using Angstrom scaling (550 nm / lambda_b)^1.5 with lambda = {350, 550, 1000, 1800} nm.
ECHO_INLINE void smoke_sw_band_optics(int band, Real dtau_550,
                                      Real& tau_b, Real& ssa_b, Real& g_b) {
    // Exact (550 / lambda_b)^1.5 precomputed constants:
    //   b=0 (350 nm):  1.97014, b=1 (550 nm): 1.00000,
    //   b=2 (1000 nm): 0.40789, b=3 (1800 nm): 0.16890
    const Real ang_scale = (band == 0) ? Real(1.97014)
                         : (band == 1) ? Real(1.00000)
                         : (band == 2) ? Real(0.40789)
                                       : Real(0.16890);
    tau_b = Kokkos::max(Real(0.0), dtau_550 * ang_scale);
    ssa_b = SMOKE_SSA_SW;
    g_b   = SMOKE_G_SW;
}

// Fine-mode wildfire smoke longwave absorption optical depth (tiny Rayleigh IR limit: 0.0045 * tau_550)
ECHO_INLINE Real smoke_lw_tau(Real dtau_550) {
    return Kokkos::max(Real(0.0), SMOKE_LW_EXT_FAC * dtau_550);
}

// Exact Spencer (1971) / WMO astronomical solar ephemeris:
//   - decl_rad : solar declination [rad] (< 0.02 deg error year-round)
//   - eot_hr   : equation of time [hours] (+9.4 min on Dec 5 -> eliminates 15Z morning lag)
//   - ecc_fac  : Earth-Sun inverse-square distance factor (r0/r)^2 (+3.0% Dec perihelion, -3.3% Jun aphelion)
ECHO_INLINE void solar_ephemeris(int day_of_year, double utc_sec,
                                 double& decl_rad, double& eot_hr, double& ecc_fac) {
    const double d_frac = static_cast<double>(day_of_year - 1) + utc_sec / 86400.0;
    const double g      = (2.0 * phys::pi_num / 365.0) * d_frac;
    const double cg     = Kokkos::cos(g);
    const double sg     = Kokkos::sin(g);
    const double c2g    = 2.0 * cg * cg - 1.0;
    const double s2g    = 2.0 * sg * cg;
    const double c3g    = cg * c2g - sg * s2g;
    const double s3g    = sg * c2g + cg * s2g;
    ecc_fac  = 1.000110 + 0.034221 * cg + 0.001280 * sg + 0.000719 * c2g + 0.000077 * s2g;
    decl_rad = 0.006918 - 0.399912 * cg + 0.070257 * sg
             - 0.006758 * c2g + 0.000907 * s2g
             - 0.002697 * c3g + 0.001480 * s3g;
    eot_hr   = (229.18 / 60.0) * (0.000075 + 0.001868 * cg - 0.032077 * sg
                                - 0.014615 * c2g - 0.040849 * s2g);
}

ECHO_INLINE Real earth_sun_eccentricity(int day_of_year, double utc_sec) {
    double decl = 0.0, eot = 0.0, ecc = 1.0;
    solar_ephemeris(day_of_year, utc_sec, decl, eot, ecc);
    return static_cast<Real>(ecc);
}

ECHO_INLINE Real cosine_solar_zenith(Real lat_deg, Real lon_deg, int day_of_year, double utc_sec) {
    constexpr double deg2rad = phys::pi_num / 180.0;
    double decl = 0.0, eot_hr = 0.0, ecc = 1.0;
    solar_ephemeris(day_of_year, utc_sec, decl, eot_hr, ecc);
    double utc_hr   = Kokkos::fmod(utc_sec / 3600.0, 24.0);
    double tst_hr   = utc_hr + static_cast<double>(lon_deg) / 15.0 + eot_hr;
    double hour_ang = (tst_hr - 12.0) * (phys::pi_num / 12.0);
    double phi      = static_cast<double>(lat_deg) * deg2rad;
    double mu0      = Kokkos::sin(phi) * Kokkos::sin(decl) +
                      Kokkos::cos(phi) * Kokkos::cos(decl) * Kokkos::cos(hour_ang);
    return static_cast<Real>(mu0);
}

// Unit sun direction vector in local Earth-relative (East, North, Up) coordinates for 3D topographic SW shading.
ECHO_INLINE void solar_unit_vector_enu(Real lat_deg, Real lon_deg, int day_of_year, double utc_sec,
                                       Real& s_e, Real& s_n, Real& mu0) {
    constexpr double deg2rad = phys::pi_num / 180.0;
    double decl = 0.0, eot_hr = 0.0, ecc = 1.0;
    solar_ephemeris(day_of_year, utc_sec, decl, eot_hr, ecc);
    const double utc_hr   = Kokkos::fmod(utc_sec / 3600.0, 24.0);
    const double tst_hr   = utc_hr + static_cast<double>(lon_deg) / 15.0 + eot_hr;
    const double hour_ang = (tst_hr - 12.0) * (phys::pi_num / 12.0);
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

// Shared Exp-Random cloud-fraction overlap decorrelation factor alpha_cf = exp(-dz / L_cf)
// used identically by both SW total cloud fraction (C_tot) and LW 3-stream Tripleclouds overlap.
ECHO_INLINE Real cloud_overlap_alpha(Real dz_mid) {
    return rad_fast_exp(-dz_mid / CLOUD_OVERLAP_DECORR_M);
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

// Compile-time 5 x 256 knot-aligned Planck emission LUT over [160, 364] K (dT = 0.8 K,
// exact knots at 180 K [idx=25] and 340 K [idx=225], max abs error < 0.004 W/m^2 across
// [160, 360] K, 5 KB total in hardware __constant__ memory on CUDA/HIP and .rodata on CPU).
// Direct constant aggregate literal (zero host-function initializer -> 100% nvcc/hipcc safe).
#define ECHO_PLANCK_LUT_5X256_INIT { \
    { \
        2.04085827e+01f, 2.08198242e+01f, 2.12372532e+01f, 2.16609249e+01f, 2.20909061e+01f, 2.25272560e+01f, 2.29700394e+01f, 2.34193172e+01f, \
        2.38751545e+01f, 2.43376141e+01f, 2.48067589e+01f, 2.52826538e+01f, 2.57653637e+01f, 2.62549534e+01f, 2.67514877e+01f, 2.72550316e+01f, \
        2.77656498e+01f, 2.82834110e+01f, 2.88083782e+01f, 2.93406219e+01f, 2.98802052e+01f, 3.04271965e+01f, 3.09816647e+01f, 3.15436764e+01f, \
        3.21133003e+01f, 3.26906013e+01f, 3.32056999e+01f, 3.37259636e+01f, 3.42514038e+01f, 3.47820320e+01f, 3.53178520e+01f, 3.58588791e+01f, \
        3.64051208e+01f, 3.69565811e+01f, 3.75132675e+01f, 3.80751915e+01f, 3.86423531e+01f, 3.92147636e+01f, 3.97924232e+01f, 4.03753357e+01f, \
        4.09635086e+01f, 4.15569420e+01f, 4.21556396e+01f, 4.27596016e+01f, 4.33688278e+01f, 4.39833221e+01f, 4.46030807e+01f, 4.52280998e+01f, \
        4.58583832e+01f, 4.64939270e+01f, 4.71347275e+01f, 4.77807770e+01f, 4.84320755e+01f, 4.90886154e+01f, 4.97503891e+01f, 5.04173889e+01f, \
        5.10896111e+01f, 5.17670441e+01f, 5.24486389e+01f, 5.30869102e+01f, 5.37290421e+01f, 5.43750153e+01f, 5.50247955e+01f, 5.56783562e+01f, \
        5.63356667e+01f, 5.69967003e+01f, 5.76614189e+01f, 5.83297958e+01f, 5.90017967e+01f, 5.96773834e+01f, 6.03565292e+01f, 6.10391922e+01f, \
        6.17253342e+01f, 6.24149246e+01f, 6.31079216e+01f, 6.38042831e+01f, 6.45039749e+01f, 6.52069473e+01f, 6.59131699e+01f, 6.66225891e+01f, \
        6.73351746e+01f, 6.80508652e+01f, 6.87696228e+01f, 6.94914093e+01f, 7.02161636e+01f, 7.09438400e+01f, 7.16744003e+01f, 7.24077835e+01f, \
        7.31439362e+01f, 7.38828125e+01f, 7.46243591e+01f, 7.53685226e+01f, 7.61152420e+01f, 7.68644638e+01f, 7.76161346e+01f, 7.83701859e+01f, \
        7.91107483e+01f, 7.98532639e+01f, 8.05976868e+01f, 8.13439484e+01f, 8.20919800e+01f, 8.28417206e+01f, 8.35931015e+01f, 8.43460541e+01f, \
        8.51005096e+01f, 8.58563995e+01f, 8.66136551e+01f, 8.73722000e+01f, 8.81319656e+01f, 8.88928757e+01f, 8.96548615e+01f, 9.04178391e+01f, \
        9.11817322e+01f, 9.19464722e+01f, 9.27119675e+01f, 9.34781418e+01f, 9.42449188e+01f, 9.50122147e+01f, 9.57799377e+01f, 9.65480118e+01f, \
        9.73163528e+01f, 9.80848694e+01f, 9.88534775e+01f, 9.96220856e+01f, 1.00390602e+02f, 1.01158936e+02f, 1.01926994e+02f, 1.02694695e+02f, \
        1.03461929e+02f, 1.04228607e+02f, 1.04994629e+02f, 1.05759903e+02f, 1.06524323e+02f, 1.07287788e+02f, 1.08050209e+02f, 1.08811470e+02f, \
        1.09571472e+02f, 1.10330109e+02f, 1.11087280e+02f, 1.11842865e+02f, 1.12596771e+02f, 1.13348877e+02f, 1.14099075e+02f, 1.14847252e+02f, \
        1.15593292e+02f, 1.16337090e+02f, 1.17078522e+02f, 1.17817474e+02f, 1.18553818e+02f, 1.19287453e+02f, 1.20018242e+02f, 1.20746063e+02f, \
        1.21470802e+02f, 1.22192329e+02f, 1.22910522e+02f, 1.23625244e+02f, 1.24336372e+02f, 1.25043785e+02f, 1.25747337e+02f, 1.26446899e+02f, \
        1.27142342e+02f, 1.27833527e+02f, 1.28520325e+02f, 1.29202591e+02f, 1.29880173e+02f, 1.30552963e+02f, 1.31220795e+02f, 1.31883530e+02f, \
        1.32541016e+02f, 1.33193130e+02f, 1.33839691e+02f, 1.34480591e+02f, 1.35115646e+02f, 1.35744720e+02f, 1.36367661e+02f, 1.36984314e+02f, \
        1.37594513e+02f, 1.38198105e+02f, 1.38794937e+02f, 1.39384857e+02f, 1.39967697e+02f, 1.40543274e+02f, 1.41111450e+02f, 1.41672058e+02f, \
        1.42224915e+02f, 1.42769867e+02f, 1.43306732e+02f, 1.43835342e+02f, 1.44355530e+02f, 1.44867126e+02f, 1.45369949e+02f, 1.45863815e+02f, \
        1.46348541e+02f, 1.46823975e+02f, 1.47289902e+02f, 1.47746155e+02f, 1.48192551e+02f, 1.48628906e+02f, 1.49055023e+02f, 1.49470703e+02f, \
        1.49875793e+02f, 1.50270050e+02f, 1.50653320e+02f, 1.51025406e+02f, 1.51386078e+02f, 1.51735168e+02f, 1.52072464e+02f, 1.52397781e+02f, \
        1.52710892e+02f, 1.53011597e+02f, 1.53299698e+02f, 1.53574982e+02f, 1.53837234e+02f, 1.54086273e+02f, 1.54321838e+02f, 1.54543762e+02f, \
        1.54751801e+02f, 1.54945724e+02f, 1.55125351e+02f, 1.55290436e+02f, 1.55440765e+02f, 1.55576111e+02f, 1.55696243e+02f, 1.55800949e+02f, \
        1.55889984e+02f, 1.55963120e+02f, 1.57436203e+02f, 1.58919693e+02f, 1.60413635e+02f, 1.61918091e+02f, 1.63433105e+02f, 1.64958725e+02f, \
        1.66494995e+02f, 1.68041977e+02f, 1.69599716e+02f, 1.71168259e+02f, 1.72747650e+02f, 1.74337952e+02f, 1.75939209e+02f, 1.77551483e+02f, \
        1.79174789e+02f, 1.80809219e+02f, 1.82454803e+02f, 1.84111588e+02f, 1.85779633e+02f, 1.87458984e+02f, 1.89149689e+02f, 1.90851822e+02f, \
        1.92565399e+02f, 1.94290497e+02f, 1.96027161e+02f, 1.97775452e+02f, 1.99535400e+02f, 2.01307068e+02f, 2.03090500e+02f, 2.04885773e+02f \
    }, \
    { \
        1.08964081e+01f, 1.11159763e+01f, 1.13388462e+01f, 1.15650501e+01f, 1.17946224e+01f, 1.20275955e+01f, 1.22640038e+01f, 1.25038786e+01f, \
        1.27472563e+01f, 1.29941692e+01f, 1.32446518e+01f, 1.34987392e+01f, 1.37564640e+01f, 1.40178623e+01f, 1.42829685e+01f, 1.45518169e+01f, \
        1.48244429e+01f, 1.51008816e+01f, 1.53811693e+01f, 1.56653404e+01f, 1.59534311e+01f, 1.62454777e+01f, 1.65415154e+01f, 1.68415794e+01f, \
        1.71457100e+01f, 1.74539394e+01f, 1.77705383e+01f, 1.80914745e+01f, 1.84167843e+01f, 1.87465096e+01f, 1.90806923e+01f, 1.94193726e+01f, \
        1.97625942e+01f, 2.01103954e+01f, 2.04628201e+01f, 2.08199120e+01f, 2.11817093e+01f, 2.15482578e+01f, 2.19195976e+01f, 2.22957745e+01f, \
        2.26768303e+01f, 2.30628090e+01f, 2.34537525e+01f, 2.38497066e+01f, 2.42507153e+01f, 2.46568203e+01f, 2.50680695e+01f, 2.54845066e+01f, \
        2.59061756e+01f, 2.63331223e+01f, 2.67653923e+01f, 2.72030315e+01f, 2.76460857e+01f, 2.80946007e+01f, 2.85486202e+01f, 2.90081959e+01f, \
        2.94733715e+01f, 2.99441948e+01f, 3.04201088e+01f, 3.08735466e+01f, 3.13318501e+01f, 3.17950516e+01f, 3.22631798e+01f, 3.27362709e+01f, \
        3.32143478e+01f, 3.36974487e+01f, 3.41856041e+01f, 3.46788406e+01f, 3.51771927e+01f, 3.56806908e+01f, 3.61893692e+01f, 3.67032547e+01f, \
        3.72223816e+01f, 3.77467804e+01f, 3.82764816e+01f, 3.88115158e+01f, 3.93519211e+01f, 3.98977203e+01f, 4.04489479e+01f, 4.10056381e+01f, \
        4.15678215e+01f, 4.21355247e+01f, 4.27087860e+01f, 4.32876358e+01f, 4.38721008e+01f, 4.44622192e+01f, 4.50580177e+01f, 4.56595306e+01f, \
        4.62667885e+01f, 4.68798256e+01f, 4.74986725e+01f, 4.81233559e+01f, 4.87539177e+01f, 4.93903809e+01f, 5.00327797e+01f, 5.06811485e+01f, \
        5.13252487e+01f, 5.19751129e+01f, 5.26307755e+01f, 5.32922630e+01f, 5.39595985e+01f, 5.46328163e+01f, 5.53119431e+01f, 5.59970055e+01f, \
        5.66880302e+01f, 5.73850517e+01f, 5.80880890e+01f, 5.87971764e+01f, 5.95123405e+01f, 6.02336121e+01f, 6.09610138e+01f, 6.16945763e+01f, \
        6.24343300e+01f, 6.31802979e+01f, 6.39325104e+01f, 6.46909943e+01f, 6.54557800e+01f, 6.62268906e+01f, 6.70043564e+01f, 6.77882156e+01f, \
        6.85784760e+01f, 6.93751755e+01f, 7.01783447e+01f, 7.09880066e+01f, 7.18041916e+01f, 7.26269302e+01f, 7.34562378e+01f, 7.42921524e+01f, \
        7.51346970e+01f, 7.59839096e+01f, 7.68397980e+01f, 7.77024078e+01f, 7.85717545e+01f, 7.94478683e+01f, 8.03307800e+01f, 8.12205124e+01f, \
        8.21170959e+01f, 8.30205612e+01f, 8.39309235e+01f, 8.48482208e+01f, 8.57724762e+01f, 8.67037125e+01f, 8.76419601e+01f, 8.85872498e+01f, \
        8.95396042e+01f, 9.04990540e+01f, 9.14656143e+01f, 9.24393234e+01f, 9.34202042e+01f, 9.44082870e+01f, 9.54035873e+01f, 9.64061432e+01f, \
        9.74159775e+01f, 9.84331131e+01f, 9.94575806e+01f, 1.00489403e+02f, 1.01528603e+02f, 1.02575211e+02f, 1.03629257e+02f, 1.04690765e+02f, \
        1.05759758e+02f, 1.06836258e+02f, 1.07920303e+02f, 1.09011902e+02f, 1.10111099e+02f, 1.11217903e+02f, 1.12332344e+02f, 1.13454460e+02f, \
        1.14584259e+02f, 1.15721779e+02f, 1.16867035e+02f, 1.18020058e+02f, 1.19180870e+02f, 1.20349503e+02f, 1.21525978e+02f, 1.22710312e+02f, \
        1.23902542e+02f, 1.25102684e+02f, 1.26310768e+02f, 1.27526817e+02f, 1.28750854e+02f, 1.29982895e+02f, 1.31222992e+02f, 1.32471130e+02f, \
        1.33727371e+02f, 1.34991714e+02f, 1.36264191e+02f, 1.37544830e+02f, 1.38833649e+02f, 1.40130676e+02f, 1.41435928e+02f, 1.42749435e+02f, \
        1.44071213e+02f, 1.45401306e+02f, 1.46739700e+02f, 1.48086456e+02f, 1.49441574e+02f, 1.50805084e+02f, 1.52177017e+02f, 1.53557388e+02f, \
        1.54946213e+02f, 1.56343521e+02f, 1.57749344e+02f, 1.59163681e+02f, 1.60586578e+02f, 1.62018051e+02f, 1.63458115e+02f, 1.64906799e+02f, \
        1.66364120e+02f, 1.67830109e+02f, 1.69304779e+02f, 1.70788147e+02f, 1.72280243e+02f, 1.73781097e+02f, 1.75290710e+02f, 1.76809128e+02f, \
        1.78336349e+02f, 1.79872391e+02f, 1.81417313e+02f, 1.82971085e+02f, 1.84533768e+02f, 1.86105362e+02f, 1.87685898e+02f, 1.89275391e+02f, \
        1.90873856e+02f, 1.92481323e+02f, 1.94299316e+02f, 1.96130157e+02f, 1.97973907e+02f, 1.99830627e+02f, 2.01700363e+02f, 2.03583206e+02f, \
        2.05479187e+02f, 2.07388397e+02f, 2.09310867e+02f, 2.11246689e+02f, 2.13195892e+02f, 2.15158554e+02f, 2.17134735e+02f, 2.19124512e+02f, \
        2.21127914e+02f, 2.23145035e+02f, 2.25175919e+02f, 2.27220642e+02f, 2.29279251e+02f, 2.31351822e+02f, 2.33438400e+02f, 2.35539078e+02f, \
        2.37653885e+02f, 2.39782913e+02f, 2.41926208e+02f, 2.44083847e+02f, 2.46255875e+02f, 2.48442383e+02f, 2.50643402e+02f, 2.52859024e+02f \
    }, \
    { \
        5.46595049e+00f, 5.57609224e+00f, 5.68789005e+00f, 5.80136061e+00f, 5.91652060e+00f, 6.03338671e+00f, 6.15197563e+00f, 6.27230406e+00f, \
        6.39438915e+00f, 6.51824760e+00f, 6.64389706e+00f, 6.77135420e+00f, 6.90063667e+00f, 7.03176165e+00f, 7.16474628e+00f, 7.29960823e+00f, \
        7.43636560e+00f, 7.57503510e+00f, 7.71563530e+00f, 7.85818386e+00f, 8.00269794e+00f, 8.14919662e+00f, 8.29769802e+00f, 8.44821930e+00f, \
        8.60077953e+00f, 8.75539589e+00f, 8.97709751e+00f, 9.20335674e+00f, 9.43424797e+00f, 9.66984558e+00f, 9.91022396e+00f, 1.01554585e+01f, \
        1.04056263e+01f, 1.06608057e+01f, 1.09210739e+01f, 1.11865120e+01f, 1.14571981e+01f, 1.17332163e+01f, 1.20146465e+01f, 1.23015738e+01f, \
        1.25940809e+01f, 1.28922529e+01f, 1.31961775e+01f, 1.35059404e+01f, 1.38216305e+01f, 1.41433353e+01f, 1.44711475e+01f, 1.48051558e+01f, \
        1.51454535e+01f, 1.54921341e+01f, 1.58452911e+01f, 1.62050190e+01f, 1.65714169e+01f, 1.69445782e+01f, 1.73246059e+01f, 1.77115955e+01f, \
        1.81056499e+01f, 1.85068703e+01f, 1.89149837e+01f, 1.93128128e+01f, 1.97173214e+01f, 2.01285954e+01f, 2.05467167e+01f, 2.09717751e+01f, \
        2.14038563e+01f, 2.18430462e+01f, 2.22894344e+01f, 2.27431068e+01f, 2.32041569e+01f, 2.36726742e+01f, 2.41487484e+01f, 2.46324711e+01f, \
        2.51239376e+01f, 2.56232395e+01f, 2.61304703e+01f, 2.66457272e+01f, 2.71691036e+01f, 2.77006969e+01f, 2.82406044e+01f, 2.87889252e+01f, \
        2.93457565e+01f, 2.99111996e+01f, 3.04853535e+01f, 3.10683193e+01f, 3.16602020e+01f, 3.22611008e+01f, 3.28711205e+01f, 3.34903679e+01f, \
        3.41189461e+01f, 3.47569618e+01f, 3.54045181e+01f, 3.60617332e+01f, 3.67287025e+01f, 3.74055481e+01f, 3.80923691e+01f, 3.87892838e+01f, \
        3.94885025e+01f, 4.01977501e+01f, 4.09171371e+01f, 4.16467628e+01f, 4.23867455e+01f, 4.31371918e+01f, 4.38982124e+01f, 4.46699181e+01f, \
        4.54524231e+01f, 4.62458344e+01f, 4.70502739e+01f, 4.78658485e+01f, 4.86926765e+01f, 4.95308762e+01f, 5.03805580e+01f, 5.12418480e+01f, \
        5.21148605e+01f, 5.29997101e+01f, 5.38965263e+01f, 5.48054237e+01f, 5.57265244e+01f, 5.66599503e+01f, 5.76058273e+01f, 5.85642776e+01f, \
        5.95354271e+01f, 6.05194016e+01f, 6.15163269e+01f, 6.25263329e+01f, 6.35495415e+01f, 6.45860901e+01f, 6.56361008e+01f, 6.66997147e+01f, \
        6.77770462e+01f, 6.88682480e+01f, 6.99734421e+01f, 7.10927582e+01f, 7.22263412e+01f, 7.33743286e+01f, 7.45368423e+01f, 7.57140350e+01f, \
        7.69060440e+01f, 7.81129990e+01f, 7.93350449e+01f, 8.05723267e+01f, 8.18249817e+01f, 8.30931549e+01f, 8.43769913e+01f, 8.56766281e+01f, \
        8.69922180e+01f, 8.83239136e+01f, 8.96718445e+01f, 9.10361710e+01f, 9.24170456e+01f, 9.38146057e+01f, 9.52290192e+01f, 9.66604233e+01f, \
        9.81089706e+01f, 9.95748291e+01f, 1.01058136e+02f, 1.02559059e+02f, 1.04077751e+02f, 1.05614365e+02f, 1.07169067e+02f, 1.08742012e+02f, \
        1.10333366e+02f, 1.11943275e+02f, 1.13571915e+02f, 1.15219444e+02f, 1.16886032e+02f, 1.18571838e+02f, 1.20277023e+02f, 1.22001762e+02f, \
        1.23746216e+02f, 1.25510567e+02f, 1.27294968e+02f, 1.29099594e+02f, 1.30924637e+02f, 1.32770233e+02f, 1.34636581e+02f, 1.36523849e+02f, \
        1.38432220e+02f, 1.40361862e+02f, 1.42312958e+02f, 1.44285675e+02f, 1.46280197e+02f, 1.48296707e+02f, 1.50335388e+02f, 1.52396439e+02f, \
        1.54480011e+02f, 1.56586304e+02f, 1.58715500e+02f, 1.60867783e+02f, 1.63043365e+02f, 1.65242401e+02f, 1.67465103e+02f, 1.69711639e+02f, \
        1.71982239e+02f, 1.74277054e+02f, 1.76596298e+02f, 1.78940170e+02f, 1.81308853e+02f, 1.83702545e+02f, 1.86121460e+02f, 1.88565781e+02f, \
        1.91035706e+02f, 1.93531448e+02f, 1.96053192e+02f, 1.98601166e+02f, 2.01175552e+02f, 2.03776581e+02f, 2.06404419e+02f, 2.09059311e+02f, \
        2.11741440e+02f, 2.14451035e+02f, 2.17188293e+02f, 2.19953430e+02f, 2.22746658e+02f, 2.25568192e+02f, 2.28418243e+02f, 2.31297028e+02f, \
        2.34204773e+02f, 2.37141693e+02f, 2.40108002e+02f, 2.43103912e+02f, 2.46129669e+02f, 2.49185471e+02f, 2.52271561e+02f, 2.55388138e+02f, \
        2.58535461e+02f, 2.61713745e+02f, 2.64185638e+02f, 2.66674988e+02f, 2.69181915e+02f, 2.71706451e+02f, 2.74248718e+02f, 2.76808777e+02f, \
        2.79386719e+02f, 2.81982635e+02f, 2.84596588e+02f, 2.87228699e+02f, 2.89878998e+02f, 2.92547607e+02f, 2.95234589e+02f, 2.97940033e+02f, \
        3.00664032e+02f, 3.03406677e+02f, 3.06168060e+02f, 3.08948212e+02f, 3.11747284e+02f, 3.14565308e+02f, 3.17402405e+02f, 3.20258667e+02f, \
        3.23134125e+02f, 3.26028931e+02f, 3.28943146e+02f, 3.31876862e+02f, 3.34830139e+02f, 3.37803070e+02f, 3.40795776e+02f, 3.43808319e+02f \
    }, \
    { \
        3.54931861e-01f, 3.62083912e-01f, 3.69343519e-01f, 3.76711726e-01f, 3.84189665e-01f, 3.91778350e-01f, 3.99478942e-01f, 4.07292485e-01f, \
        4.15220082e-01f, 4.23262835e-01f, 4.31421906e-01f, 4.39698339e-01f, 4.48093295e-01f, 4.56607908e-01f, 4.65243280e-01f, 4.74000543e-01f, \
        4.82880890e-01f, 4.91885394e-01f, 5.01015306e-01f, 5.10271668e-01f, 5.19655764e-01f, 5.29168665e-01f, 5.38811564e-01f, 5.48585653e-01f, \
        5.58492184e-01f, 5.68532228e-01f, 5.79354465e-01f, 5.90337217e-01f, 6.01482213e-01f, 6.12791240e-01f, 6.24266088e-01f, 6.35908484e-01f, \
        6.47720277e-01f, 6.59703314e-01f, 6.71859384e-01f, 6.84190333e-01f, 6.96698010e-01f, 7.09384263e-01f, 7.22251058e-01f, 7.35300243e-01f, \
        7.48533785e-01f, 7.61953473e-01f, 7.75561392e-01f, 7.89359450e-01f, 8.03349614e-01f, 8.17533851e-01f, 8.31914186e-01f, 8.46492648e-01f, \
        8.61271203e-01f, 8.76251936e-01f, 8.91436875e-01f, 9.06828165e-01f, 9.22427833e-01f, 9.38238025e-01f, 9.54260826e-01f, 9.70498383e-01f, \
        9.86952841e-01f, 1.00362635e+00f, 1.02254188e+00f, 1.13616979e+00f, 1.25306344e+00f, 1.37327921e+00f, 1.49687421e+00f, 1.62390602e+00f, \
        1.75443280e+00f, 1.88851333e+00f, 2.02620721e+00f, 2.16757417e+00f, 2.31267500e+00f, 2.46157122e+00f, 2.61432457e+00f, 2.77099729e+00f, \
        2.93165302e+00f, 3.09635544e+00f, 3.26516867e+00f, 3.43815827e+00f, 3.61538959e+00f, 3.79692936e+00f, 3.98284435e+00f, 4.17320204e+00f, \
        4.36807156e+00f, 4.56752110e+00f, 4.77162075e+00f, 4.98044062e+00f, 5.19405174e+00f, 5.41252613e+00f, 5.63593578e+00f, 5.86435366e+00f, \
        6.09785414e+00f, 6.33651114e+00f, 6.58039999e+00f, 6.82959604e+00f, 7.08417654e+00f, 7.34421825e+00f, 7.60979891e+00f, 7.88099766e+00f, \
        8.15626144e+00f, 8.43719006e+00f, 8.72385979e+00f, 9.01634789e+00f, 9.31473446e+00f, 9.61909866e+00f, 9.92951870e+00f, 1.02460775e+01f, \
        1.05688543e+01f, 1.08979321e+01f, 1.12333927e+01f, 1.15753202e+01f, 1.19237986e+01f, 1.22789116e+01f, 1.26407452e+01f, 1.30093861e+01f, \
        1.33849192e+01f, 1.37674332e+01f, 1.41570168e+01f, 1.45537577e+01f, 1.49577446e+01f, 1.53690701e+01f, 1.57878237e+01f, 1.62140961e+01f, \
        1.66479816e+01f, 1.70895729e+01f, 1.75389633e+01f, 1.79962463e+01f, 1.84615192e+01f, 1.89348774e+01f, 1.94164162e+01f, 1.99062347e+01f, \
        2.04044304e+01f, 2.09111023e+01f, 2.14263496e+01f, 2.19502735e+01f, 2.24829750e+01f, 2.30245552e+01f, 2.35751171e+01f, 2.41347656e+01f, \
        2.47036018e+01f, 2.52817345e+01f, 2.58692665e+01f, 2.64663048e+01f, 2.70729561e+01f, 2.76893311e+01f, 2.83155365e+01f, 2.89516811e+01f, \
        2.95978775e+01f, 3.02542343e+01f, 3.09208660e+01f, 3.15978832e+01f, 3.22854004e+01f, 3.29835320e+01f, 3.36923943e+01f, 3.44120979e+01f, \
        3.51427650e+01f, 3.58845139e+01f, 3.66374588e+01f, 3.74017181e+01f, 3.81774139e+01f, 3.89646721e+01f, 3.97636032e+01f, 4.05743408e+01f, \
        4.13969994e+01f, 4.22317085e+01f, 4.30785904e+01f, 4.39377708e+01f, 4.48093758e+01f, 4.56935349e+01f, 4.65903778e+01f, 4.75000267e+01f, \
        4.84226189e+01f, 4.93582802e+01f, 5.03071480e+01f, 5.12693443e+01f, 5.22450142e+01f, 5.32342834e+01f, 5.42372932e+01f, 5.52541733e+01f, \
        5.62850685e+01f, 5.73301086e+01f, 5.83894348e+01f, 5.94631844e+01f, 6.05515022e+01f, 6.16545296e+01f, 6.27724037e+01f, 6.39052734e+01f, \
        6.50532761e+01f, 6.62165604e+01f, 6.73952713e+01f, 6.85895538e+01f, 6.97995605e+01f, 7.10254288e+01f, 7.22673187e+01f, 7.35253830e+01f, \
        7.47997589e+01f, 7.60906067e+01f, 7.73980789e+01f, 7.87223282e+01f, 8.00635147e+01f, 8.14217834e+01f, 8.27973022e+01f, 8.41902161e+01f, \
        8.56007004e+01f, 8.70289001e+01f, 8.84749756e+01f, 8.99391022e+01f, 9.14214249e+01f, 9.29221191e+01f, 9.44413452e+01f, 9.59792633e+01f, \
        9.75360413e+01f, 9.91118546e+01f, 1.00706863e+02f, 1.02321243e+02f, 1.03955154e+02f, 1.05608772e+02f, 1.07282272e+02f, 1.08975822e+02f, \
        1.10689598e+02f, 1.12423775e+02f, 1.14178528e+02f, 1.15954025e+02f, 1.17750465e+02f, 1.19568008e+02f, 1.21406837e+02f, 1.23267143e+02f, \
        1.25149101e+02f, 1.27052887e+02f, 1.28252899e+02f, 1.29461411e+02f, 1.30678421e+02f, 1.31904007e+02f, 1.33138184e+02f, 1.34381012e+02f, \
        1.35632507e+02f, 1.36892731e+02f, 1.38161728e+02f, 1.39439514e+02f, 1.40726135e+02f, 1.42021652e+02f, 1.43326096e+02f, 1.44639496e+02f, \
        1.45961899e+02f, 1.47293365e+02f, 1.48633911e+02f, 1.49983582e+02f, 1.51342422e+02f, 1.52710480e+02f, 1.54087799e+02f, 1.55474411e+02f, \
        1.56870346e+02f, 1.58275681e+02f, 1.59690430e+02f, 1.61114639e+02f, 1.62548340e+02f, 1.63991608e+02f, 1.65444458e+02f, 1.66906937e+02f \
    }, \
    { \
        3.54931876e-02f, 3.62083912e-02f, 3.69343534e-02f, 3.76711749e-02f, 3.84189673e-02f, 3.91778350e-02f, 3.99478935e-02f, 4.07292470e-02f, \
        4.15220074e-02f, 4.23262827e-02f, 4.31421883e-02f, 4.39698324e-02f, 4.48093303e-02f, 4.56607901e-02f, 4.65243272e-02f, 4.74000536e-02f, \
        4.82880883e-02f, 4.91885394e-02f, 5.01015298e-02f, 5.10271676e-02f, 5.19655719e-02f, 5.29168621e-02f, 5.38811572e-02f, 5.48585653e-02f, \
        5.58492169e-02f, 5.68532199e-02f, 5.79354465e-02f, 5.90337180e-02f, 6.01482205e-02f, 6.12791218e-02f, 6.24266043e-02f, 6.35908470e-02f, \
        6.47720322e-02f, 6.59703314e-02f, 6.71859384e-02f, 6.84190318e-02f, 6.96697980e-02f, 7.09384307e-02f, 7.22251087e-02f, 7.35300258e-02f, \
        7.48533756e-02f, 7.61953518e-02f, 7.75561407e-02f, 7.89359435e-02f, 8.03349614e-02f, 8.17533880e-02f, 8.31914172e-02f, 8.46492648e-02f, \
        8.61271173e-02f, 8.76251906e-02f, 8.91436934e-02f, 9.06828195e-02f, 9.22427848e-02f, 9.38238055e-02f, 9.54260826e-02f, 9.70498398e-02f, \
        9.86952782e-02f, 1.00362629e-01f, 1.02050081e-01f, 1.03665121e-01f, 1.05299443e-01f, 1.06953211e-01f, 1.08626582e-01f, 1.10319704e-01f, \
        1.12032749e-01f, 1.13765866e-01f, 1.15519218e-01f, 1.17292970e-01f, 1.19087286e-01f, 1.20902322e-01f, 1.22738235e-01f, 1.24595203e-01f, \
        1.26473382e-01f, 1.28372937e-01f, 1.30294040e-01f, 1.32236853e-01f, 1.34201542e-01f, 1.36188284e-01f, 1.38197228e-01f, 1.40228570e-01f, \
        1.42282456e-01f, 1.44359067e-01f, 1.46458581e-01f, 1.48581162e-01f, 1.50726974e-01f, 1.52896211e-01f, 1.55089036e-01f, 1.57305628e-01f, \
        1.59546152e-01f, 1.61810800e-01f, 1.64099738e-01f, 1.66413158e-01f, 1.68751225e-01f, 1.71114117e-01f, 1.73502028e-01f, 1.75915122e-01f, \
        2.13981509e-01f, 2.53043383e-01f, 2.93115824e-01f, 3.34213883e-01f, 3.76352906e-01f, 4.19548303e-01f, 4.63815600e-01f, 5.09170473e-01f, \
        5.55628836e-01f, 6.03206575e-01f, 6.51919782e-01f, 7.01784730e-01f, 7.52817869e-01f, 8.05035591e-01f, 8.58454704e-01f, 9.13091898e-01f, \
        9.68964219e-01f, 1.02608871e+00f, 1.08448255e+00f, 1.14416325e+00f, 1.20514834e+00f, 1.26745534e+00f, 1.33110225e+00f, 1.39610696e+00f, \
        1.46248746e+00f, 1.53026223e+00f, 1.59944952e+00f, 1.67006791e+00f, 1.74213624e+00f, 1.81567323e+00f, 1.89069784e+00f, 1.96722937e+00f, \
        2.04528713e+00f, 2.12489057e+00f, 2.20605922e+00f, 2.28881288e+00f, 2.37317157e+00f, 2.45915508e+00f, 2.54678416e+00f, 2.63607860e+00f, \
        2.72705960e+00f, 2.81974721e+00f, 2.91416287e+00f, 3.01032710e+00f, 3.10826135e+00f, 3.20798707e+00f, 3.30952549e+00f, 3.41289830e+00f, \
        3.51812768e+00f, 3.62523508e+00f, 3.73424315e+00f, 3.84517360e+00f, 3.95804954e+00f, 4.07289314e+00f, 4.18972778e+00f, 4.30857563e+00f, \
        4.42946005e+00f, 4.55240488e+00f, 4.67743301e+00f, 4.80456877e+00f, 4.93383503e+00f, 5.06525612e+00f, 5.19885635e+00f, 5.33465958e+00f, \
        5.47269106e+00f, 5.61297512e+00f, 5.75553608e+00f, 5.90039968e+00f, 6.04759073e+00f, 6.19713402e+00f, 6.34905624e+00f, 6.50338221e+00f, \
        6.66013813e+00f, 6.81934977e+00f, 6.98104382e+00f, 7.14524603e+00f, 7.31198359e+00f, 7.48128271e+00f, 7.65317106e+00f, 7.82767487e+00f, \
        8.00482178e+00f, 8.18463993e+00f, 8.36715508e+00f, 8.55239773e+00f, 8.74039364e+00f, 8.93117142e+00f, 9.12476063e+00f, 9.32118893e+00f, \
        9.52048588e+00f, 9.72267914e+00f, 9.92779827e+00f, 1.01358728e+01f, 1.03469315e+01f, 1.05610056e+01f, 1.07781239e+01f, 1.09983168e+01f, \
        1.12216139e+01f, 1.14480457e+01f, 1.16776447e+01f, 1.19104385e+01f, 1.21464615e+01f, 1.23857422e+01f, 1.26283131e+01f, 1.28742056e+01f, \
        1.31234522e+01f, 1.33760834e+01f, 1.36321325e+01f, 1.38916321e+01f, 1.41546144e+01f, 1.44211111e+01f, 1.46911564e+01f, 1.49647837e+01f, \
        1.52420254e+01f, 1.55229149e+01f, 1.58074875e+01f, 1.60957756e+01f, 1.63878136e+01f, 1.66836357e+01f, 1.69832783e+01f, 1.72867737e+01f, \
        1.75941582e+01f, 1.79054661e+01f, 1.82207336e+01f, 1.85399971e+01f, 1.88632908e+01f, 1.91906509e+01f, 1.95221138e+01f, 1.98577156e+01f, \
        2.01974945e+01f, 2.05414848e+01f, 2.07355003e+01f, 2.09308853e+01f, 2.11276493e+01f, 2.13257980e+01f, 2.15253353e+01f, 2.17262707e+01f, \
        2.19286098e+01f, 2.21323586e+01f, 2.23375244e+01f, 2.25441132e+01f, 2.27521305e+01f, 2.29615841e+01f, 2.31724815e+01f, 2.33848286e+01f, \
        2.35986309e+01f, 2.38138962e+01f, 2.40306320e+01f, 2.42488422e+01f, 2.44685364e+01f, 2.46897202e+01f, 2.49123993e+01f, 2.51365814e+01f, \
        2.53622723e+01f, 2.55894814e+01f, 2.58182125e+01f, 2.60484734e+01f, 2.62802715e+01f, 2.65136127e+01f, 2.67485046e+01f, 2.69849548e+01f \
    } \
}

inline constexpr float kPlanckLutHost[5][256] = ECHO_PLANCK_LUT_5X256_INIT;
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __constant__ static const float kPlanckLutDev[5][256] = ECHO_PLANCK_LUT_5X256_INIT;
#endif
#undef ECHO_PLANCK_LUT_5X256_INIT

// Single-band Planck emission via 1-cycle constant-cache LUT lookup + linear interpolation
// (replaces 300 FP32 divisions + T^4 + clamps/col; exact to < 0.004 W/m^2 over [160, 360] K).
ECHO_INLINE Real planck_band_emission(Real T_k, int b) {
    const Real u = Kokkos::max(Real(0.0), Kokkos::min(Real(254.9999), (T_k - Real(160.0)) * Real(1.25)));
    const int idx = static_cast<int>(u);
    const Real f = u - static_cast<Real>(idx);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float* row = kPlanckLutDev[b];
#else
    const float* row = kPlanckLutHost[b];
#endif
    const Real v0 = static_cast<Real>(row[idx]);
    return v0 + f * (static_cast<Real>(row[idx + 1]) - v0);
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

// Exact 2-stream Delta-Eddington (Joseph et al. 1976 / Meador & Weaver 1980 / Briegleb 1992)
// split into direct-beam and diffuse-stream layer properties for exact multi-layer adding:
//   r_dir  : direct-beam reflectance
//   t_beam : unscattered delta-scaled direct-beam transmittance exp(-tau'/mu)
//   t_dd   : direct-to-diffuse downward transmittance (total direct trans = t_beam + t_dd)
//   r_dif  : diffuse-stream reflectance (homogeneous 2-stream solution)
//   t_dif  : diffuse-stream transmittance (homogeneous 2-stream solution)
// Guarantees r_dir + t_beam + t_dd == 1 and r_dif + t_dif == 1 identically for omega0 == 1,
// and exact 1-slab == N-slab layer-splitting invariance under Briegleb (1992)/RRTMG adding.
template <typename T>
ECHO_INLINE void delta_eddington_rt_split(T tau_in, T omega0_in, T g_in, T mu0_in,
                                          T& r_dir, T& t_beam, T& t_dd,
                                          T& r_dif, T& t_dif) {
    const T tau_d = Kokkos::max(T(0.0), tau_in);
    if (tau_d <= T(1.0e-12)) {
        r_dir = T(0.0); t_beam = T(1.0); t_dd = T(0.0);
        r_dif = T(0.0); t_dif  = T(1.0);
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

    // Pure absorption limit (diffusivity sqrt(3) matches Eddington w_p -> 0 limit)
    if (w_p <= T(1.0e-12)) {
        r_dir  = T(0.0);
        t_beam = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_p / mu));
        t_dd   = T(0.0);
        r_dif  = T(0.0);
        t_dif  = rad_fast_exp_t(-Kokkos::min(T(50.0), T(1.7320508075688772) * tau_p));
        return;
    }

    // Exact conservative scattering limit (omega0 -> 1): R + T === 1 identically for direct & diffuse
    constexpr T cons_eps = (sizeof(T) == sizeof(float)) ? T(1.0e-5) : T(1.0e-6);
    if (T(1.0) - w_p <= cons_eps) {
        const T gam1    = T(0.75) * (T(1.0) - g_p);
        const T gt      = gam1 * tau_p;
        const T inv_den = T(1.0) / (T(1.0) + gt);
        const T e_dir   = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_p / mu));
        const T r_raw   = (gt + (T(0.5) - T(0.75) * mu) * (T(1.0) - e_dir)) * inv_den;
        const T r_d     = Kokkos::max(T(0.0), Kokkos::min(T(1.0) - e_dir, r_raw));
        const T r_f     = Kokkos::max(T(0.0), Kokkos::min(T(1.0), gt * inv_den));
        r_dir  = r_d;
        t_beam = e_dir;
        t_dd   = Kokkos::max(T(0.0), (T(1.0) - r_d) - e_dir);
        r_dif  = r_f;
        t_dif  = T(1.0) - r_f;
        return;
    }

    // General non-conservative Meador & Weaver (1980) / Briegleb (1992) two-stream solution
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

    const T hom_den   = (k_val + gam1) + (k_val - gam1) * e_2m;
    const T hom_den_s = (Kokkos::abs(hom_den) > T(1.0e-20))
                            ? hom_den
                            : ((hom_den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T den       = (T(1.0) - k_mu * k_mu) * hom_den;
    const T den_s     = (Kokkos::abs(den) > T(1.0e-20))
                            ? den
                            : ((den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T r_num  = (T(1.0) - k_mu) * (alpha2 + k_val * gam3)
                   - (T(1.0) + k_mu) * (alpha2 - k_val * gam3) * e_2m
                   - T(2.0) * k_val * (gam3 - alpha2 * mu) * e_m * t_dir;
    const T td_num = T(2.0) * k_val * (gam4 + alpha1 * mu) * e_m
                   - (T(1.0) + k_mu) * (alpha1 + k_val * gam4) * t_dir
                   + (T(1.0) - k_mu) * (alpha1 - k_val * gam4) * e_2m * t_dir;

    const T r_raw  = (w_p * r_num) / den_s;
    const T dd_raw = (w_p * td_num) / den_s;
    const T r_d    = Kokkos::isfinite(r_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_raw)) : T(0.0);
    const T t_b    = Kokkos::isfinite(t_dir) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_d, t_dir)) : T(0.0);
    const T t_dd_v = Kokkos::isfinite(dd_raw)
                         ? Kokkos::max(T(0.0), Kokkos::min(Kokkos::max(T(0.0), T(1.0) - r_d - t_b), dd_raw))
                         : T(0.0);

    const T rf_raw = (gam2 * (T(1.0) - e_2m)) / hom_den_s;
    const T tf_raw = (T(2.0) * k_val * e_m) / hom_den_s;
    const T r_f    = Kokkos::isfinite(rf_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), rf_raw)) : T(0.0);
    const T t_f    = Kokkos::isfinite(tf_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_f, tf_raw)) : T(0.0);

    r_dir  = r_d;
    t_beam = t_b;
    t_dd   = t_dd_v;
    r_dif  = r_f;
    t_dif  = t_f;
}

// Exact algebraic specialization of delta_eddington_rt_split for isotropic clear-sky Rayleigh scattering (g == 0).
template <typename T>
ECHO_INLINE void delta_eddington_rt_iso_split(T tau_in, T omega0_in, T mu0_in,
                                              T& r_dir, T& t_beam, T& t_dd,
                                              T& r_dif, T& t_dif) {
    const T tau_d = Kokkos::max(T(0.0), tau_in);
    if (tau_d <= T(1.0e-12)) {
        r_dir = T(0.0); t_beam = T(1.0); t_dd = T(0.0);
        r_dif = T(0.0); t_dif  = T(1.0);
        return;
    }

    const T w0 = Kokkos::max(T(0.0), Kokkos::min(T(1.0), omega0_in));
    T mu       = Kokkos::max(T(0.05), Kokkos::min(T(1.0), mu0_in));

    if (w0 <= T(1.0e-12)) {
        r_dir  = T(0.0);
        t_beam = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_d / mu));
        t_dd   = T(0.0);
        r_dif  = T(0.0);
        t_dif  = rad_fast_exp_t(-Kokkos::min(T(50.0), T(1.7320508075688772) * tau_d));
        return;
    }

    constexpr T cons_eps = (sizeof(T) == sizeof(float)) ? T(1.0e-5) : T(1.0e-6);
    if (T(1.0) - w0 <= cons_eps) {
        const T gt      = T(0.75) * tau_d;
        const T inv_den = T(1.0) / (T(1.0) + gt);
        const T e_dir   = rad_fast_exp_t(-Kokkos::min(T(50.0), tau_d / mu));
        const T r_raw   = (gt + (T(0.5) - T(0.75) * mu) * (T(1.0) - e_dir)) * inv_den;
        const T r_d     = Kokkos::max(T(0.0), Kokkos::min(T(1.0) - e_dir, r_raw));
        const T r_f     = Kokkos::max(T(0.0), Kokkos::min(T(1.0), gt * inv_den));
        r_dir  = r_d;
        t_beam = e_dir;
        t_dd   = Kokkos::max(T(0.0), (T(1.0) - r_d) - e_dir);
        r_dif  = r_f;
        t_dif  = T(1.0) - r_f;
        return;
    }

    const T gam1  = T(1.75) - w0;
    const T gam2  = w0 - T(0.25);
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

    const T a_plus    = T(0.75) + T(0.5) * k_val;
    const T a_minus   = T(0.75) - T(0.5) * k_val;
    const T hom_den   = (k_val + gam1) + (k_val - gam1) * e_2m;
    const T hom_den_s = (Kokkos::abs(hom_den) > T(1.0e-20))
                            ? hom_den
                            : ((hom_den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T den       = (T(1.0) - k_mu * k_mu) * hom_den;
    const T den_s     = (Kokkos::abs(den) > T(1.0e-20))
                            ? den
                            : ((den >= T(0.0)) ? T(1.0e-20) : T(-1.0e-20));
    const T r_num  = (T(1.0) - k_mu) * a_plus
                   - (T(1.0) + k_mu) * a_minus * e_2m
                   - T(2.0) * k_val * (T(0.5) - T(0.75) * mu) * e_m * t_dir;
    const T td_num = T(2.0) * k_val * (T(0.5) + T(0.75) * mu) * e_m
                   - (T(1.0) + k_mu) * a_plus * t_dir
                   + (T(1.0) - k_mu) * a_minus * e_2m * t_dir;

    const T r_raw  = (w0 * r_num) / den_s;
    const T dd_raw = (w0 * td_num) / den_s;
    const T r_d    = Kokkos::isfinite(r_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), r_raw)) : T(0.0);
    const T t_b    = Kokkos::isfinite(t_dir) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_d, t_dir)) : T(0.0);
    const T t_dd_v = Kokkos::isfinite(dd_raw)
                         ? Kokkos::max(T(0.0), Kokkos::min(Kokkos::max(T(0.0), T(1.0) - r_d - t_b), dd_raw))
                         : T(0.0);

    const T rf_raw = (gam2 * (T(1.0) - e_2m)) / hom_den_s;
    const T tf_raw = (T(2.0) * k_val * e_m) / hom_den_s;
    const T r_f    = Kokkos::isfinite(rf_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0), rf_raw)) : T(0.0);
    const T t_f    = Kokkos::isfinite(tf_raw) ? Kokkos::max(T(0.0), Kokkos::min(T(1.0) - r_f, tf_raw)) : T(0.0);

    r_dir  = r_d;
    t_beam = t_b;
    t_dd   = t_dd_v;
    r_dif  = r_f;
    t_dif  = t_f;
}

// Exact Gamma PSD 6th-moment dispersion factor G(mu) = (mu+6)(mu+5)(mu+4) / ((mu+3)(mu+2)(mu+1))
ECHO_INLINE Real rad_gamma_G(Real mu) {
    const Real m = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), mu));
    return ((m + Real(6.0)) * (m + Real(5.0)) * (m + Real(4.0))) /
           ((m + Real(3.0)) * (m + Real(2.0)) * (m + Real(1.0)));
}

// Safeguarded 6-iteration Newton-bisection inversion of G(mu) = G_obs for mu in [0, 12]
// (mirrors p3_column.hpp without pulling full microphysics header into radiation).
ECHO_INLINE Real rad_invert_mu_from_G(Real G_obs) {
    constexpr Real G_min = Real(4896.0 / 2730.0);  // G(12)
    constexpr Real G_max = Real(20.0);             // G(0)
    if (G_obs >= G_max) return Real(0.0);
    if (G_obs <= G_min) return Real(12.0);
    const Real gm1 = Kokkos::max(Real(1.0e-4), G_obs - Real(1.0));
    const Real y0  = (Real(9.0) + Kokkos::sqrt(Real(81.0) + Real(108.0) * gm1)) / (Real(2.0) * gm1);
    Real mu = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), y0 - Real(1.5)));
    Real lo = Real(0.0);
    Real hi = Real(12.0);
    for (int it = 0; it < 6; ++it) {
        const Real a = (mu + Real(6.0)) * (mu + Real(5.0)) * (mu + Real(4.0));
        const Real b = (mu + Real(3.0)) * (mu + Real(2.0)) * (mu + Real(1.0));
        const Real p = a - G_obs * b;
        if (Kokkos::abs(p) <= Real(1.0e-7) * a) break;
        if (p > Real(0.0)) lo = mu;
        else               hi = mu;
        const Real da = Real(3.0) * mu * mu + Real(30.0) * mu + Real(74.0);
        const Real db = Real(3.0) * mu * mu + Real(12.0) * mu + Real(11.0);
        const Real dp = da - G_obs * db;
        Real mu_next = Real(0.5) * (lo + hi);
        if (dp < Real(-1.0e-12)) {
            const Real cand = mu - p / dp;
            if (cand > lo && cand < hi) mu_next = cand;
        }
        mu = mu_next;
    }
    return Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), mu));
}

// Invert 3M P3 Gamma shape parameter mu_i in [0, 12] from (qi, ni, rho_eff, zi)
ECHO_INLINE Real rad_invert_mu_from_zi(Real qi, Real ni, Real rho_eff, Real zi, Real mu_fallback) {
    if (!(zi > Real(0.0)) || qi <= Real(1.0e-12)) return mu_fallback;
    const Real ni_safe  = Kokkos::max(Real(1.0e-12), ni);
    const Real rho_s    = Kokkos::max(Real(50.0), rho_eff);
    const Real d_mm_raw = Kokkos::cbrt((Real(6.0e9) * (qi / ni_safe)) /
                                       (static_cast<Real>(phys::pi_num) * rho_s));
    const Real d_mm     = Kokkos::max(Real(0.02), Kokkos::min(Real(30.0), d_mm_raw));
    Real G_obs = Real(0.0);
    if (zi >= Real(1.0e-35) && zi <= Real(1.0e15) &&
        ni_safe >= Real(1.0e-12) && ni_safe <= Real(1.0e18)) {
        const Real d_mm3 = d_mm * d_mm * d_mm;
        const Real denom = ni_safe * (d_mm3 * d_mm3);
        if (denom > Real(0.0)) G_obs = (zi * Real(1.0e18)) / denom;
    } else {
        const double d_m  = static_cast<double>(d_mm) * 1.0e-3;
        const double d_m3 = d_m * d_m * d_m;
        const double n_d6 = static_cast<double>(ni_safe) * d_m3 * d_m3;
        if (n_d6 > 0.0) G_obs = static_cast<Real>(static_cast<double>(zi) / n_d6);
    }
    return (G_obs > Real(0.0)) ? rad_invert_mu_from_G(G_obs) : mu_fallback;
}

// Gamma PSD effective-to-mass-mean diameter ratio D_e / D_m = [(mu+3)^2 / ((mu+2)(mu+1))]^(1/3)
ECHO_INLINE Real rad_ice_psd_de_over_dm(Real mu) {
    const Real m = Kokkos::max(Real(0.0), Kokkos::min(Real(12.0), mu));
    return Kokkos::cbrt(((m + Real(3.0)) * (m + Real(3.0))) /
                        ((m + Real(2.0)) * (m + Real(1.0))));
}

// Clough et al. (1992) LW linear-in-tau Planck weighting factor psi(tau, tr) in [0, 1]:
// B_eff_out = psi * B_mid + (1 - psi) * B_out (exact thin limit 1 - tau/6, exact opaque limit B_out).
ECHO_INLINE Real lw_lin_tau_psi(Real tau, Real tr) {
    if (tau <= Real(0.05)) return Real(1.0) - tau * Real(1.0 / 6.0);
    const Real raw = Real(2.0) * (Real(1.0) / tau - tr / Kokkos::max(Real(1.0e-7), Real(1.0) - tr));
    return Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), raw));
}

// Warp-strided shared-memory (0 B local-memory spill, 0 bank conflicts when stride % 32 == 0)
// or thread-local scratch buffer for Correlated-k Broadband Radiation (SW 4x2 + LW 5x2).
// Layout: 13 arrays of length nz + 3 arrays (f_tot_net, tmp0, tmp2) of length (nz + 1) = (16*nz + 3) floats/thread.
ECHO_INLINE constexpr int rad_smem_floats_per_thread(int nz) {
    return 16 * nz + 3;
}

inline size_t rad_smem_team_bytes(int nz, int team_size) {
    return static_cast<size_t>(rad_smem_floats_per_thread(nz)) *
           static_cast<size_t>(team_size) * sizeof(Real);
}

inline int rad_smem_recommended_team_size(int nz) {
    if (nz <= 0 || nz > RAD_MAX_NZ) return 0;
    const size_t max_smem = static_cast<size_t>(Kokkos::TeamPolicy<ExecSpace>::scratch_size_max(0));
    if (rad_smem_team_bytes(nz, 32) + 256u <= max_smem) return 32;
    if (rad_smem_team_bytes(nz, 16) + 256u <= max_smem) return 16;
    if (rad_smem_team_bytes(nz, 8)  + 256u <= max_smem) return 8;
    return 0;
}

inline Kokkos::TeamPolicy<ExecSpace> make_rad_smem_team_policy(int n_teams, int nz, int team_size) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, team_size);
#else
    Kokkos::TeamPolicy<ExecSpace> policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(rad_smem_team_bytes(nz, team_size) + 256u));
    return policy;
}

template <int MAX_K>
struct LocalRadScratch {
    Real T_col_b[MAX_K];
    Real sqrt_pf_b[MAX_K];
    Real u_h2o_b[MAX_K];
    Real u_air_b[MAX_K];
    Real c_frac_b[MAX_K];
    Real tr_cld_lw_b[MAX_K];
    Real sw_a_b[MAX_K];
    Real sw_b_b[MAX_K];
    Real sw_c_b[MAX_K];
    Real u_o3_b[MAX_K];
    Real tmp1_b[MAX_K];
    Real tmp3_b[MAX_K];
    Real tmp4_b[MAX_K];
    Real f_tot_net_b[MAX_K + 1];
    Real tmp0_b[MAX_K + 1];
    Real tmp2_b[MAX_K + 1];

    ECHO_INLINE Real& T_col(int k)     { return T_col_b[k]; }
    ECHO_INLINE Real& sqrt_pf(int k)   { return sqrt_pf_b[k]; }
    ECHO_INLINE Real& u_h2o(int k)     { return u_h2o_b[k]; }
    ECHO_INLINE Real& u_air(int k)     { return u_air_b[k]; }
    ECHO_INLINE Real& c_frac(int k)    { return c_frac_b[k]; }
    ECHO_INLINE Real& tr_cld_lw(int k) { return tr_cld_lw_b[k]; }
    ECHO_INLINE Real& sw_a(int k)      { return sw_a_b[k]; }
    ECHO_INLINE Real& sw_b(int k)      { return sw_b_b[k]; }
    ECHO_INLINE Real& sw_c(int k)      { return sw_c_b[k]; }
    ECHO_INLINE Real& u_o3(int k)      { return u_o3_b[k]; }
    ECHO_INLINE Real& tmp1(int k)      { return tmp1_b[k]; }
    ECHO_INLINE Real& tmp3(int k)      { return tmp3_b[k]; }
    ECHO_INLINE Real& tmp4(int k)      { return tmp4_b[k]; }
    ECHO_INLINE Real& f_tot_net(int k) { return f_tot_net_b[k]; }
    ECHO_INLINE Real& tmp0(int k)      { return tmp0_b[k]; }
    ECHO_INLINE Real& tmp2(int k)      { return tmp2_b[k]; }
};

struct SmemRadScratch {
    Real* base;
    int tid;
    int stride;
    int nz;

    ECHO_INLINE Real& slot(int s, int k) { return base[(s * nz + k) * stride + tid]; }
    ECHO_INLINE Real& T_col(int k)       { return slot(0, k); }
    ECHO_INLINE Real& sqrt_pf(int k)     { return slot(1, k); }
    ECHO_INLINE Real& u_h2o(int k)       { return slot(2, k); }
    ECHO_INLINE Real& u_air(int k)       { return slot(3, k); }
    ECHO_INLINE Real& c_frac(int k)      { return slot(4, k); }
    ECHO_INLINE Real& tr_cld_lw(int k)   { return slot(5, k); }
    ECHO_INLINE Real& sw_a(int k)        { return slot(6, k); }
    ECHO_INLINE Real& sw_b(int k)        { return slot(7, k); }
    ECHO_INLINE Real& sw_c(int k)        { return slot(8, k); }
    ECHO_INLINE Real& u_o3(int k)        { return slot(9, k); }
    ECHO_INLINE Real& tmp1(int k)        { return slot(10, k); }
    ECHO_INLINE Real& tmp3(int k)        { return slot(11, k); }
    ECHO_INLINE Real& tmp4(int k)        { return slot(12, k); }
    ECHO_INLINE Real& f_tot_net(int k)   { return base[(13 * nz + k) * stride + tid]; }
    ECHO_INLINE Real& tmp0(int k)        { return base[(14 * nz + 1 + k) * stride + tid]; }
    ECHO_INLINE Real& tmp2(int k)        { return base[(15 * nz + 2 + k) * stride + tid]; }
};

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
// Layer-1 0-ms compile-time C++20 seam contract for production radiation driver accessors
template <typename T>
concept ProductionRadColumnAccessor = requires(T& c, const T& cc) {
    { cc.pblh() } -> std::convertible_to<Real>;
    { cc.land_mask() } -> std::convertible_to<Real>;
    { cc.ice_frac() } -> std::convertible_to<Real>;
    { cc.albedo_land() } -> std::convertible_to<Real>;
    { cc.emiss_land() } -> std::convertible_to<Real>;
    { cc.snow_swe() } -> std::convertible_to<Real>;
    { cc.snow_age_days() } -> std::convertible_to<Real>;
    { cc.t_skin() } -> std::convertible_to<Real>;
    c.set_sfc_fluxes(Real(0), Real(0), Real(0), Real(0));
    c.set_rad_tend(0, Real(0));
};

template <typename RadColumnAccessor, typename RadScratch>
ECHO_INLINE void compute_radiation_column_impl(RadColumnAccessor& col, RadScratch& scr, int nz,
                                               int doy, double utc_now,
                                               bool has_moist, bool has_ice,
                                               bool enable_smoke_rad = false) {
    if (nz <= 0) return;
    constexpr Real cp_r  = static_cast<Real>(phys::cp);
    constexpr Real lv_r  = static_cast<Real>(phys::Lv);
    constexpr Real g_r   = static_cast<Real>(phys::g);
    constexpr Real rv_m1 = static_cast<Real>(phys::rv_rd_m1);
    constexpr Real p0_r  = static_cast<Real>(phys::p0);
    constexpr bool has_tke_acc        = requires(const RadColumnAccessor& c) { c.tke(0); };
    constexpr bool has_qi2_acc        = requires(const RadColumnAccessor& c) { c.qi2(0); };
    constexpr bool has_ice2_props_acc = requires(const RadColumnAccessor& c) { c.qir2(0); c.bir2(0); c.ni2(0); };
    constexpr bool has_zi1_acc        = requires(const RadColumnAccessor& c) { c.zi1(0); };
    constexpr bool has_zi2_acc        = requires(const RadColumnAccessor& c) { c.zi2(0); };
    constexpr bool has_qr_acc         = requires(const RadColumnAccessor& c) { c.qr(0); };
    constexpr bool has_nr_acc         = requires(const RadColumnAccessor& c) { c.nr(0); };
    constexpr bool has_smoke_acc      = requires(const RadColumnAccessor& c) { c.q_smoke(0); };
    constexpr bool has_topo_rad       = requires(const RadColumnAccessor& c) {
        c.slope_x(); c.slope_y(); c.sky_view();
    };
    constexpr bool has_snow_age       = requires(const RadColumnAccessor& c) { c.snow_age_days(); };
    Real h_pbl_col = Real(1000.0);
    if constexpr (requires(const RadColumnAccessor& c) { c.pblh(); }) {
        const Real raw_hp = static_cast<Real>(col.pblh());
        if (Kokkos::isfinite(raw_hp) && raw_hp > Real(10.0)) h_pbl_col = Kokkos::max(Real(100.0), raw_hp);
    } else if constexpr (requires(RadColumnAccessor& c) { c.pblh(); }) {
        const Real raw_hp = static_cast<Real>(col.pblh());
        if (Kokkos::isfinite(raw_hp) && raw_hp > Real(10.0)) h_pbl_col = Kokkos::max(Real(100.0), raw_hp);
    }
    (void)enable_smoke_rad;

    // Optional W3.3B wildfire smoke column AOD pre-pass with exact proportional cap (AOD_550 <= 4.0).
    // Fast-skips completely with 0-ULP bit-exact parity when enable_smoke_rad == false or q_smoke == 0!
    Real smoke_cap_scale = Real(1.0);
    bool col_has_smoke   = false;
    if constexpr (has_smoke_acc) {
        if (enable_smoke_rad) {
            Real aod_550_raw = Real(0.0);
            for (int k = 0; k < nz; ++k) {
                const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(col.q_smoke(k)));
                if (qs_k > Real(1.0e-12)) {
                    aod_550_raw += SMOKE_EXT_550 * qs_k * (col.rho_bar(k) * col.dz_s(k));
                }
            }
            if (aod_550_raw > Real(1.0e-9)) {
                col_has_smoke = true;
                if (aod_550_raw > SMOKE_AOD_CAP) {
                    smoke_cap_scale = SMOKE_AOD_CAP / aod_550_raw;
                }
            }
        }
    }

    Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.land_mask()));
    Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), col.ice_frac()));
    Real f_wat  = Kokkos::max(Real(0.0), Real(1.0) - f_land - f_ice);
    Real snow_age_v = Real(-1.0);
    if constexpr (has_snow_age) snow_age_v = col.snow_age_days();
    Real forest_v = Real(0.0);
    if constexpr (requires(const RadColumnAccessor& c) { c.forest_frac(); }) forest_v = col.forest_frac();
    Real urban_v = Real(0.0);
    if constexpr (requires(const RadColumnAccessor& c) { c.urban_frac(); }) urban_v = col.urban_frac();
    Real gvf_v = Real(-1.0);
    if constexpr (requires(const RadColumnAccessor& c) { c.gvf(); }) gvf_v = col.gvf();
    Real rho_sn_v = Real(240.0);
    if constexpr (requires(const RadColumnAccessor& c) { c.rho_snow(); }) rho_sn_v = col.rho_snow();
    Real s_e = Real(0.0), s_n = Real(0.0), mu0 = Real(0.0);
    solar_unit_vector_enu(col.lat_deg(), col.lon_deg(), doy, utc_now, s_e, s_n, mu0);

    Real alb_sfc = echo::surface::compute_surface_albedo(
        f_land, f_ice, f_wat, col.albedo_land(), col.snow_swe(),
        snow_age_v, forest_v, urban_v, gvf_v, rho_sn_v);
    Real alb_dif = alb_sfc;
    Real alb_dir = alb_sfc;
    if (f_wat > Real(1.0e-5) && mu0 > Real(0.01)) {
        const Real mu_alb = Kokkos::max(Real(0.08), mu0);
        alb_dif = Kokkos::max(Real(0.01), Kokkos::min(Real(0.95), alb_sfc + f_wat * (Real(0.06) - Real(0.07))));
        alb_dir = Kokkos::max(Real(0.01), Kokkos::min(
                      Real(0.95), alb_sfc + f_wat * (echo::surface::ocean_albedo_direct(mu_alb) - Real(0.07))));
    }
    Real em_sfc = echo::surface::compute_surface_emissivity(
        f_land, f_ice, f_wat, col.emiss_land(), col.snow_swe(), urban_v);

    // Lean scratch layout (16 arrays, 0 B stack spills when backed by SmemRadScratch, <= 48 KB at ts=8):
    //   T_col    : layer temperature [K]
    //   sqrt_pf  : sqrt(p_frac) (eliminates 960 sqrt/col across SW+LW)
    //   u_h2o    : qv * air_m during SW -> u_h2o * p_broad during LW
    //   u_air    : air_m      during SW -> air_m * p_broad during LW
    //   tr_cld_lw: 1.66 * tau_lw_in (for 3-stream Tripleclouds + cloud-only linear-in-tau LW)
    //   sw_a     : tau_sw_in  during SW -> u_cont         during LW
    //   sw_b     : g_base     during SW -> u_o3 * sqrt_pf during LW (read only on b==2!)
    //   sw_c     : coalb_nir2 during SW -> alpha_cf       during LW
    //   u_o3     : hoisted ozone_mmr_profile(pf_k) * air_m (reused in SW b=0..2 & LW b=2)
    //   tmp0     : R_dif_up   during SW -> T_half(0..nz)  during cloudy LW
    //   tmp1     : c_ff       during SW -> tr_clr_up      during LW
    //   tmp2     : R_dir_up   during SW -> D_up*tau_g_up  during cloudy LW
    //   tmp3     : a_dd       during SW -> tr_cld_c1      during cloudy LW
    //   tmp4     : b_df       during SW -> tr_cld_c2      during cloudy LW

    Real t_sw_tot_col = Real(0.0);
    Real t_sw_ice_col = Real(0.0);

    // Sliding 3-register vertical window (z_agl, theta_l, q_t, theta_v) for W3.2 unified
    // turbulence-driven subgrid variance sigma_s (0 extra SMEM arrays, 100% register-resident!).
    Real z_accum = Real(0.0);
    Real z_c     = Real(0.5) * col.dz_s(0);
    Real pi_c    = Kokkos::max(Real(0.05), col.pi_bar(0) + col.pip(0));
    Real th_c    = col.th_bar(0) + col.thp(0);
    Real qv_c    = has_moist ? Kokkos::max(Real(0.0), col.qv(0)) : Real(0.0);
    Real qc_c    = has_moist ? Kokkos::max(Real(0.0), col.qc(0)) : Real(0.0);
    Real thl_c   = (has_moist && qc_c > Real(1.0e-12)) ? (th_c - (lv_r / (cp_r * pi_c)) * qc_c) : th_c;
    Real qt_c    = qv_c + qc_c;
    Real thv_c   = th_c * (Real(1.0) + rv_m1 * qv_c - qc_c);
    Real z_m = z_c, thl_m = thl_c, qt_m = qt_c, thv_m = thv_c;

    for (int k = 0; k < nz; ++k) {
        Real pi_k  = pi_c;
        Real pf_k  = pi_k * pi_k * pi_k * Kokkos::sqrt(pi_k);
        Real p_k   = p0_r * pf_k;
        Real T_k   = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), th_c * pi_k));
        Real rho_k = col.rho_bar(k);
        Real dz_k  = col.dz_s(k);
        Real air_m = rho_k * dz_k;
        Real qv_k  = qv_c;
        Real qc_k  = qc_c;
        z_accum += dz_k;

        // Preload k + 1 into sliding window for exact centered vertical gradients
        Real z_p = z_c, pi_p = pi_c, th_p = th_c, qv_p = qv_c, qc_p = qc_c;
        Real thl_p = thl_c, qt_p = qt_c, thv_p = thv_c;
        if (k + 1 < nz) {
            const Real dz_n = col.dz_s(k + 1);
            z_p   = z_accum + Real(0.5) * dz_n;
            pi_p  = Kokkos::max(Real(0.05), col.pi_bar(k + 1) + col.pip(k + 1));
            th_p  = col.th_bar(k + 1) + col.thp(k + 1);
            qv_p  = has_moist ? Kokkos::max(Real(0.0), col.qv(k + 1)) : Real(0.0);
            qc_p  = has_moist ? Kokkos::max(Real(0.0), col.qc(k + 1)) : Real(0.0);
            thl_p = (has_moist && qc_p > Real(1.0e-12)) ? (th_p - (lv_r / (cp_r * pi_p)) * qc_p) : th_p;
            qt_p  = qv_p + qc_p;
            thv_p = th_p * (Real(1.0) + rv_m1 * qv_p - qc_p);
        }

        scr.T_col(k)   = T_k;
        scr.sqrt_pf(k) = Kokkos::sqrt(pf_k);
        scr.u_air(k)   = air_m;
        scr.u_h2o(k)   = qv_k * air_m;
        scr.u_o3(k)    = ozone_mmr_profile(pf_k) * air_m;

        Real lwp  = qc_k * air_m;
        Real t_sw_liq = Real(0.0);
        Real t_lw_liq = Real(0.0);
        Real g_liq    = Real(0.840);
        Real ca_liq   = Real(0.045);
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
            const Real r_um = r_eff_c * Real(1.0e6);
            g_liq  = Real(0.820) + Real(0.0020) * r_um;
            ca_liq = Real(0.020) + Real(0.0025) * r_um;
        }

        Real t_sw_i1 = Real(0.0), t_lw_i1 = Real(0.0), g_i1 = Real(0.781), ca_i1 = Real(0.096);
        Real t_sw_i2 = Real(0.0), t_lw_i2 = Real(0.0), g_i2 = Real(0.880), ca_i2 = Real(0.283);

        Real qi_k  = Real(0.0);
        Real qi2_k = Real(0.0);
        if (has_ice) {
            qi_k = Kokkos::max(Real(0.0), col.qi(k));
            if (qi_k > Real(1.0e-10)) {
                const Real qir_k = Kokkos::min(qi_k, Kokkos::max(Real(0.0), col.qir(k)));
                const Real bir_k = Kokkos::max(Real(0.0), col.bir(k));
                const Real ni_raw = col.ni(k);
                const Real ni_k  = Kokkos::max(Real(1.0), ni_raw);
                const Real fr    = qir_k / qi_k;
                const Real rho_r = (bir_k > Real(1.0e-15) && qir_k > Real(1.0e-10))
                                       ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir_k / bir_k))
                                       : Real(300.0);
                const Real rho_eff = Kokkos::max(Real(50.0), Kokkos::min(
                                         Real(917.0), (Real(1.0) - fr) * Real(100.0) + fr * rho_r));
                Real mu_i = Real(2.0) * (Real(1.0) - fr);
                if constexpr (has_zi1_acc) {
                    const Real zi1_k = Kokkos::max(Real(0.0), static_cast<Real>(col.zi1(k)));
                    if (zi1_k > Real(0.0)) {
                        mu_i = rad_invert_mu_from_zi(qi_k, ni_raw, rho_eff, zi1_k, mu_i);
                    }
                }
                const Real iwp      = qi_k * air_m;
                const Real d_solid  = Kokkos::cbrt(Real(6.0) * (qi_k / ni_k) /
                                                   (static_cast<Real>(phys::pi_num) * Real(917.0)));
                const Real d_ge_max = (Real(1.0) - fr) * Real(140.0e-6) + fr * Real(450.0e-6);
                const Real d_ge_raw = Real(0.603) * rad_ice_psd_de_over_dm(mu_i) * d_solid;
                const Real d_ge     = Kokkos::max(Real(30.0e-6), Kokkos::min(d_ge_max, d_ge_raw));
                t_sw_i1 = iwp * (Real(2.52e-3) / d_ge);
                t_lw_i1 = iwp * (Real(1.5) * Real(1.05) *
                                 (Real(1.0) - rad_fast_exp(-d_ge / Real(10.0e-6)))) /
                          (Real(917.0) * d_ge);
                const Real d_um1 = d_ge * Real(1.0e6);
                g_i1  = Real(0.745) + Real(0.00045) * Kokkos::min(Real(300.0), d_um1);
                ca_i1 = Kokkos::min(Real(0.35), Real(0.028) + Real(0.00085) * d_um1);
            }
            if constexpr (has_qi2_acc) {
                qi2_k = Kokkos::max(Real(0.0), col.qi2(k));
                if (qi2_k > Real(1.0e-10)) {
                    Real d_ge2 = Real(300.0e-6);
                    if constexpr (has_ice2_props_acc) {
                        const Real ni2_raw = static_cast<Real>(col.ni2(k));
                        if (ni2_raw > Real(1.0)) {
                            const Real qir2_k = Kokkos::min(qi2_k, Kokkos::max(Real(0.0), static_cast<Real>(col.qir2(k))));
                            const Real bir2_k = Kokkos::max(Real(0.0), static_cast<Real>(col.bir2(k)));
                            const Real fr2    = qir2_k / qi2_k;
                            const Real rho_r2 = (bir2_k > Real(1.0e-15) && qir2_k > Real(1.0e-10))
                                                    ? Kokkos::max(Real(50.0), Kokkos::min(Real(900.0), qir2_k / bir2_k))
                                                    : Real(300.0);
                            const Real rho_eff2 = Kokkos::max(Real(50.0), Kokkos::min(
                                                      Real(917.0), (Real(1.0) - fr2) * Real(100.0) + fr2 * rho_r2));
                            Real mu_i2 = Real(2.0) * (Real(1.0) - fr2);
                            if constexpr (has_zi2_acc) {
                                const Real zi2_k = Kokkos::max(Real(0.0), static_cast<Real>(col.zi2(k)));
                                if (zi2_k > Real(0.0)) {
                                    mu_i2 = rad_invert_mu_from_zi(qi2_k, ni2_raw, rho_eff2, zi2_k, mu_i2);
                                }
                            }
                            const Real d_solid2  = Kokkos::cbrt(Real(6.0) * (qi2_k / ni2_raw) /
                                                                (static_cast<Real>(phys::pi_num) * Real(917.0)));
                            const Real d_ge_max2 = (Real(1.0) - fr2) * Real(140.0e-6) + fr2 * Real(600.0e-6);
                            const Real d_ge_raw2 = Real(0.603) * rad_ice_psd_de_over_dm(mu_i2) * d_solid2;
                            d_ge2 = Kokkos::max(Real(50.0e-6), Kokkos::min(d_ge_max2, d_ge_raw2));
                        }
                    }
                    const Real iwp2 = qi2_k * air_m;
                    t_sw_i2 = iwp2 * (Real(2.52e-3) / d_ge2);
                    t_lw_i2 = iwp2 * (Real(1.5) * Real(1.05) *
                                      (Real(1.0) - rad_fast_exp(-d_ge2 / Real(10.0e-6)))) /
                              (Real(917.0) * d_ge2);
                    const Real d_um2 = d_ge2 * Real(1.0e6);
                    g_i2  = Real(0.745) + Real(0.00045) * Kokkos::min(Real(300.0), d_um2);
                    ca_i2 = Kokkos::min(Real(0.35), Real(0.028) + Real(0.00085) * d_um2);
                }
            }
        }

        Real qr_k      = Real(0.0);
        Real t_sw_rain = Real(0.0);
        Real t_lw_rain = Real(0.0);
        if constexpr (has_qr_acc) {
            if (has_moist) {
                qr_k = Kokkos::max(Real(0.0), static_cast<Real>(col.qr(k)));
                if (qr_k > Real(1.0e-10)) {
                    Real r_eff_r = Real(250.0e-6);
                    if constexpr (has_nr_acc) {
                        const Real nr_k = static_cast<Real>(col.nr(k));
                        if (nr_k > Real(1.0)) {
                            const Real r_v_r = Kokkos::cbrt(
                                Real(3.0) * qr_k /
                                (Real(4.0) * static_cast<Real>(phys::pi_num) * Real(1000.0) * nr_k));
                            r_eff_r = Kokkos::max(Real(80.0e-6), Kokkos::min(Real(1500.0e-6), Real(1.25) * r_v_r));
                        }
                    }
                    const Real rwp        = qr_k * air_m;
                    const Real inv_rho_rr = Real(1.0) / (Real(1000.0) * r_eff_r);
                    t_sw_rain = Real(1.5) * rwp * inv_rho_rr;
                    t_lw_rain = Real(1.2) * rwp * inv_rho_rr;
                }
            }
        }

        Real t_sw_ice = t_sw_i1 + t_sw_i2;
        Real t_sw     = t_sw_liq + t_sw_ice + t_sw_rain;
        Real t_lw     = t_lw_liq + t_lw_i1 + t_lw_i2 + t_lw_rain;
        Real g_num    = t_sw_liq * g_liq + t_sw_i1 * g_i1 + t_sw_i2 * g_i2 + t_sw_rain * Real(0.87);
        Real ca_num   = t_sw_liq * ca_liq + t_sw_i1 * ca_i1 + t_sw_i2 * ca_i2 + t_sw_rain * Real(0.35);

        // Soft resolved cloud fraction (qr does not alter q_cond in sub_wt)
        const Real q_cond = qc_k + qi_k + qi2_k;
        const Real cf_res = (q_cond > Real(1.0e-7))
                                ? Kokkos::min(Real(1.0), q_cond / Real(4.0e-5))
                                : Real(0.0);
        const Real cf_r   = (qr_k > Real(1.0e-6))
                                ? Kokkos::min(Real(0.50), qr_k / Real(5.0e-4))
                                : Real(0.0);
        Real cf = Kokkos::max(cf_res, cf_r);
        // Wave 3.2 + v5.3.4 P0-R2: Universal turbulence-driven subgrid scalar variance closure
        // (MYNN-EDMF v4 / SHOC-lite) shared identically with pbl_column.hpp, feeding exact
        // saturation-deficit variance sigma_s into the C^0-continuous Chaboureau-Bechtold (2002)
        // cloud PDF. Align sub_wt denominator to 4e-5 (matching cf_res = min(1, q_cond / 4e-5))
        // to eliminate the +156 W/m^2 discontinuity cliff at q_cond = 2e-5 while keeping zero
        // double-counting for fully resolved clouds (q_cond >= 4e-5).
        const Real sub_wt = Kokkos::max(Real(0.0), Real(1.0) - q_cond / Real(4.0e-5));
        if (has_moist && qv_k > Real(1.0e-6) && sub_wt > Real(0.01)) {
            const Real dz_span = Kokkos::max(Real(1.0), z_p - z_m);
            const Real inv_dz  = Real(1.0) / dz_span;
            const Real dthl_dz = (thl_p - thl_m) * inv_dz;
            const Real dqt_dz  = (qt_p - qt_m) * inv_dz;
            const Real n2_loc  = (g_r / Kokkos::max(Real(140.0), thv_c)) * (thv_p - thv_m) * inv_dz;

            Real e_k = Real(0.01);
            if constexpr (has_tke_acc) {
                e_k = Kokkos::max(Real(1.0e-4), col.tke(k));
            }

            // Compute stability-weighted mixed-phase saturation mixing ratio (zero pf < 0.965 or e < 0.25 hacks):
            //   - In active/well-mixed cold BL layers (f_stab high, T < 269.15 K): WBF mixed-phase glaciation
            //   - In strong calm surface inversions (f_stab << 1): stays liquid-saturated (suppresses fake ice-fog!)
            //   - In cold upper troposphere (T < 248.15 K): homogeneous/deposition ice nucleation
            // v5.4.3 F5: Bounded elevated low-stratus retention strictly within 180 m <= z_c <= 2500 m:
            // restores RAD-1 (h_pbl_floor -> 450 m, overcast cf lift, chi_ovc) inside the low-stratus
            // band while keeping 0-ULP dawn-fog guard (z_c <= 180 m) AND 0-ULP clear-sky/cirrus guard (z_c >= 2500 m).
            const bool has_res_cond = (q_cond > Real(1.0e-6));
            const Real qs_l = qsat_liquid(T_k, p_k);
            const Real tz_lo = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (z_c - Real(180.0)) / Real(60.0)));
            const Real tz_hi = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(2500.0) - z_c) / Real(400.0)));
            const Real s_lo  = tz_lo * tz_lo * (Real(3.0) - Real(2.0) * tz_lo);
            const Real s_hi  = tz_hi * tz_hi * (Real(3.0) - Real(2.0) * tz_hi);
            const Real z_elev_rad1     = s_lo * s_hi;
            const Real h_pbl_floor_sub = Real(100.0) + z_elev_rad1 * Real(350.0);
            const Real h_pbl_floor     = has_res_cond ? Real(600.0) : h_pbl_floor_sub;
            const Real h_pbl_eff = (z_c <= Real(1.35) * h_pbl_col && e_k > Real(0.05))
                                       ? Kokkos::max(h_pbl_floor, Kokkos::min(Real(1000.0), h_pbl_col))
                                       : Real(1000.0);
            const auto sv_l = echo::turbulence::pbl_subgrid_sigma_s(
                T_k, pi_k, qs_l, z_c, e_k, dthl_dz, dqt_dz, n2_loc, h_pbl_eff);

            Real qs      = qs_l;
            Real ext_sub = Real(150.0);
            Real fi_sub  = Real(0.0);
            Real sigma_s = sv_l.sigma_s;
            Real a_l_eff = sv_l.a_l;
            if (T_k < Real(269.15)) {
                const Real tc   = T_k - Real(273.15);
                const Real es_i = Real(611.2) * rad_fast_exp(Real(21.875) * tc / Kokkos::max(Real(30.0), T_k - Real(7.66)));
                const Real qs_i = static_cast<Real>(phys::eps_v) * es_i / Kokkos::max(Real(100.0), p_k - es_i);
                // Smooth Korolev (2007) turbulent WBF glaciation factor: strong turbulence (e >> 0.12)
                // sustains supercooled liquid droplets; quiescent well-mixed cold BL layers glaciate smoothly.
                const Real f_wbf = Real(1.0) / (Real(1.0) + e_k / Real(0.12));
                const Real fi_bl = sv_l.f_stab * f_wbf *
                                   Kokkos::max(Real(0.0), Kokkos::min(Real(0.75), (Real(269.15) - T_k) / Real(15.0)));
                const Real fi_cold = (T_k < Real(248.15))
                                         ? Kokkos::min(Real(1.0), (Real(248.15) - T_k) * Real(0.05))
                                         : Real(0.0);
                const Real fi = Kokkos::max(fi_bl, fi_cold);
                fi_sub = fi;
                if (fi > Real(1.0e-4)) {
                    const Real w_cir   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (Real(253.15) - T_k) / Real(20.0)));
                    const Real ext_ice = Real(60.0) - Real(35.0) * w_cir;
                    qs      = (Real(1.0) - fi) * qs_l + fi * qs_i;
                    ext_sub = (Real(1.0) - fi) * Real(150.0) + fi * ext_ice;
                    const auto sv_m = echo::turbulence::pbl_subgrid_sigma_s(
                        T_k, pi_k, qs, z_c, e_k, dthl_dz, dqt_dz, n2_loc, h_pbl_eff);
                    sigma_s = sv_m.sigma_s;
                    a_l_eff = sv_m.a_l;
                }
            }

            const Real q1 = a_l_eff * (qt_c - qs) / Kokkos::max(Real(1.0e-7), sigma_s);
            Real cf_sub = Real(0.0), ql_norm = Real(0.0);
            const bool allow_ovc_eff = has_res_cond || (z_elev_rad1 > Real(0.5));
            echo::turbulence::cb2002_cloud_pdf(q1, cf_sub, ql_norm, allow_ovc_eff);
            // Smooth C^1 height taper (0 for z_c <= 80 m -> 1 at z_c >= 180 m) strictly
            // for q_cond <= 1e-7 to suppress qc==0 phantom dawn fog while leaving elevated subgrid
            // stratus (z_c >= 180 m) and resolved clouds (q_cond > 1e-6) 0-ULP untouched.
            Real z_taper = Real(1.0);
            if (q_cond <= Real(1.0e-7)) {
                const Real tz = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), (z_c - Real(80.0)) / Real(100.0)));
                z_taper = tz * tz * (Real(3.0) - Real(2.0) * tz);
            }
            if (cf_sub > Real(0.0) && z_taper > Real(0.0)) {
                const Real cf_eff = cf_sub * z_taper;
                if (cf_eff > cf) cf = cf_eff;
                const Real lwp_sub = z_taper * sub_wt * ql_norm * sigma_s * air_m;
                const Real tau_sub = Kokkos::min(Real(8.0), ext_sub * lwp_sub);
                // Horizontal optical heterogeneity is handled natively by Tripleclouds; preserve
                // mixed-phase / cold-cirrus ice fraction fi_sub so subgrid cirrus uses ice optics.
                t_sw     += tau_sub;
                t_sw_ice += fi_sub * tau_sub;
                t_lw     += Real(0.75) * tau_sub;
                const Real g_sub  = (Real(1.0) - fi_sub) * Real(0.840) + fi_sub * Real(0.772);
                const Real ca_sub = (Real(1.0) - fi_sub) * Real(0.045) + fi_sub * Real(0.079);
                g_num  += tau_sub * g_sub;
                ca_num += tau_sub * ca_sub;
            }
        }

        scr.c_frac(k) = cf;
        // Exact C^0 in-cloud optical-depth scaling (eliminates 20x jump at cf == 0.05!)
        const Real inv_cf = Real(1.0) / Kokkos::max(Real(0.05), cf);
        scr.sw_a(k) = Kokkos::min(Real(120.0), t_sw * inv_cf);   // tau_sw_in
        if (cf > Real(1.0e-4)) {
            const Real tau_lw_k = Kokkos::min(Real(60.0), t_lw * inv_cf);
            scr.tr_cld_lw(k) = Real(1.66) * tau_lw_k;
        } else {
            scr.tr_cld_lw(k) = Real(0.0);
        }
        if (t_sw > Real(1.0e-6)) {
            const Real inv_tsw = Real(1.0) / t_sw;
            scr.sw_b(k) = Kokkos::max(Real(0.50), Kokkos::min(Real(0.95), g_num * inv_tsw));
            scr.sw_c(k) = Kokkos::max(Real(0.005), Kokkos::min(Real(0.50), ca_num * inv_tsw));
        } else {
            scr.sw_b(k) = Real(0.840);
            scr.sw_c(k) = Real(0.045);
        }
        t_sw_tot_col += t_sw;
        t_sw_ice_col += t_sw_ice;

        // Advance sliding 3-register window
        z_m = z_c; thl_m = thl_c; qt_m = qt_c; thv_m = thv_c;
        z_c = z_p; pi_c = pi_p; th_c = th_p; qv_c = qv_p; qc_c = qc_p;
        thl_c = thl_p; qt_c = qt_p; thv_c = thv_p;
    }

    // Exponential-Random (CRM L_cf = 5500 m) total column cloud fraction C_tot
    Real clear_tot = Real(1.0);
    Real c_above = Real(0.0);
    for (int k = nz - 1; k >= 0; --k) {
        const Real ck = scr.c_frac(k);
        if (c_above < Real(1.0) - Real(1.0e-5)) {
            Real c_comb = ck;
            if (k + 1 < nz && c_above > Real(0.0)) {
                const Real dz_mid = Real(0.5) * (col.dz_s(k) + col.dz_s(k + 1));
                const Real alpha  = cloud_overlap_alpha(dz_mid);
                const Real c_max  = Kokkos::max(c_above, ck);
                const Real c_rnd  = c_above + ck - c_above * ck;
                c_comb = alpha * c_max + (Real(1.0) - alpha) * c_rnd;
            }
            clear_tot *= (Real(1.0) - c_comb) / (Real(1.0) - c_above);
        }
        c_above = ck;
    }
    const Real c_tot = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), Real(1.0) - clear_tot));

    // 2-km Tripleclouds 2-point Gauss-Laguerre Gamma quadrature (Boutle 2014 / Hill 2015 FSD):
    // exact 0th-3rd moments (w1 + w2 = 1, w1*x1 + w2*x2 = 1, x1 > 0 for all f >= 0).
    const Real f_ice_col = (t_sw_tot_col > Real(1.0e-6))
                               ? Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), t_sw_ice_col / t_sw_tot_col))
                               : Real(0.0);
    const Real fsd_col   = (Real(1.0) - f_ice_col) * Real(0.50) + f_ice_col * Real(0.65);
    const Real fsd2      = fsd_col * fsd_col;
    const Real fsd_s     = Kokkos::sqrt(Real(1.0) + fsd2);
    const Real tc_x1     = Real(1.0) + fsd2 - fsd_col * fsd_s;
    const Real tc_x2     = Real(1.0) + fsd2 + fsd_col * fsd_s;
    const Real tc_w1     = Real(0.5) * (Real(1.0) + fsd_col / fsd_s);
    const Real tc_w2     = Real(1.0) - tc_w1;

    // 1. Shortwave (SW) 4-Band x 2-Term Correlated-k Conservative Delta-Eddington Adding Solver
    for (int k = 0; k <= nz; ++k) scr.f_tot_net(k) = Real(0.0);

    Real sw_dn_sfc  = Real(0.0);
    Real sw_dir_sfc = Real(0.0);
    Real sw_net_raw = Real(0.0);

    if (mu0 > Real(0.01)) {
        // Calibrated 4-band x 2-term correlated-k SW clear-sky gas optics matching ICRCCM / RRTMG
        // clear-sky surface SW_dn transmittance (~0.62-0.65 at mu0=0.20, ~0.69-0.71 at mu0=0.35,
        // ~0.73-0.76 at mu0=0.474, ~0.77-0.80 at mu0=0.80 for PWAT=27 mm, O3=316 DU, alb=0.16):
        //   Band 0 (UV,   7%, 0.20-0.40 um): g=0 UV-A (68%, weak O3) vs g=1 UV-B/C (32%, strong O3)
        //   Band 1 (Vis, 41%, 0.40-0.70 um): 1-term Chappuis O3 + weak H2O + Rayleigh
        //   Band 2 (NIR1, 33%, 0.70-1.30 um): g=0 window (76%) vs g=1 H2O absorption band (24%)
        //   Band 3 (NIR2, 19%, 1.30-4.00 um): g=0 1.6/2.2 um windows (54%) vs g=1 opaque H2O/CO2 bands (46%)
        constexpr Real sw_frac[4]    = {Real(0.07), Real(0.41), Real(0.33), Real(0.19)};
        constexpr Real sw_gw[4][2]   = {
            {Real(0.68), Real(0.32)},
            {Real(1.00), Real(0.00)},
            {Real(0.76), Real(0.24)},
            {Real(0.54), Real(0.46)}
        };
        constexpr Real sw_kh2o[4][2] = {
            {Real(0.0),     Real(0.0)},
            {Real(0.00015), Real(0.0)},
            {Real(0.00035), Real(0.032)},
            {Real(0.0018),  Real(0.45)}
        };
        constexpr Real sw_ko3[4][2]  = {
            {Real(1.2),  Real(420.0)},
            {Real(2.0),  Real(0.0)},
            {Real(0.1),  Real(0.1)},
            {Real(0.0),  Real(0.0)}
        };
        constexpr Real sw_kco2[4][2] = {
            {Real(0.0),    Real(0.0)},
            {Real(0.0),    Real(0.0)},
            {Real(1.0e-6), Real(1.0e-6)},
            {Real(3.0e-6), Real(4.5e-5)}
        };
        constexpr Real sw_kray[4]   = {Real(3.6e-5), Real(9.2e-6), Real(1.5e-6), Real(2.5e-7)};
        // Climatological background tropospheric SW aerosol (Angstrom alpha=1.3,
        // SSA=0.91, g=0.66; AOD_550 = 0.08 land / 0.03 ocean; pressure-weighted 3*pf^2*dp/p0).
        constexpr Real sw_bg_ang[4] = {Real(1.80), Real(1.00), Real(0.46), Real(0.21)};
        constexpr Real bg_ssa       = Real(0.91);
        constexpr Real bg_g         = Real(0.66);
        const Real aod_bg           = f_land * Real(0.08) + (Real(1.0) - f_land) * Real(0.03);
        const Real bg_col_fac       = aod_bg * Real(3.0) * (g_r / p0_r);
        const Real mu_eff      = Kokkos::max(Real(0.08), mu0);
        // C^1-smooth 3D broken-cloud grazing-sun side-illumination effective zenith angle
        // strictly inside cloudy subcolumns at low sun (mu_eff < 0.42).
        const Real dmu_low     = Kokkos::max(Real(0.0), Real(0.42) - mu_eff);
        const Real mu_cld_eff  = mu_eff + (Real(0.85) / Real(0.42)) * dmu_low * dmu_low;
        const bool do_clr_sub  = (c_tot < Real(1.0) - Real(1.0e-4));
        const bool do_cld_sub  = (c_tot > Real(1.0e-4));
        const Real inv_ctot    = do_cld_sub ? (Real(1.0) / c_tot) : Real(0.0);

        const Real s0_eff      = SOLAR_S0 * earth_sun_eccentricity(doy, utc_now);

        for (int b = 0; b < 4; ++b) {
            const Real bg_band_fac = bg_col_fac * sw_bg_ang[b];
            const int n_g = (b != 1) ? 2 : 1;
            for (int g = 0; g < n_g; ++g) {
                const Real w_bg  = sw_frac[b] * sw_gw[b][g];
                const Real f_toa = s0_eff * mu0 * w_bg;

                // Exact Briegleb (1992) / RRTMG 2-stream Direct+Diffuse SW adding across 3 sequential
                // Tripleclouds subcolumns (0: Clear, 1: Thin x1*tau, 2: Thick x2*tau; 0 extra arrays).
                const bool sw_has_o3  = (b < 3);
                const bool sw_has_co2 = (b >= 2);
                const bool sw_has_h2o = (b > 0);
                for (int sub = 0; sub < 3; ++sub) {
                    if (sub == 0 && !do_clr_sub) continue;
                    if (sub > 0  && !do_cld_sub) continue;
                    const Real weight = (sub == 0) ? (Real(1.0) - c_tot)
                                      : (sub == 1) ? (tc_w1 * c_tot)
                                                   : (tc_w2 * c_tot);
                    const Real x_tc   = (sub == 1) ? tc_x1 : tc_x2;
                    scr.tmp0(0) = alb_dif;
                    scr.tmp2(0) = alb_dir;
                    for (int k = 0; k < nz; ++k) {
                        const Real s_pf  = scr.sqrt_pf(k);
                        const Real pf_k  = s_pf * s_pf;
                        const Real air_m = scr.u_air(k);
                        Real tau_gas = Real(0.0);
                        if (sw_has_h2o) tau_gas += sw_kh2o[b][g] * scr.u_h2o(k) * s_pf;
                        if (sw_has_o3)  tau_gas += sw_ko3[b][g] * scr.u_o3(k);
                        if (sw_has_co2) tau_gas += sw_kco2[b][g] * air_m * pf_k;
                        const Real tau_ray = sw_kray[b] * air_m;
                        const Real tau_c0  = tau_gas + tau_ray;
                        const Real tau_bg  = bg_band_fac * pf_k * pf_k * air_m;
                        Real tau_smk = Real(0.0), ssa_smk = Real(0.0), g_smk = Real(0.0);
                        if constexpr (has_smoke_acc) {
                            if (col_has_smoke) {
                                const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(col.q_smoke(k)));
                                if (qs_k > Real(1.0e-12)) {
                                    const Real dtau_550 = smoke_cap_scale * SMOKE_EXT_550 * qs_k * air_m;
                                    smoke_sw_band_optics(b, dtau_550, tau_smk, ssa_smk, g_smk);
                                }
                            }
                        }
                        const Real tau_aer   = tau_bg + tau_smk;
                        const Real sca_aer   = bg_ssa * tau_bg + ssa_smk * tau_smk;
                        const Real g_sca_aer = bg_ssa * bg_g * tau_bg + ssa_smk * g_smk * tau_smk;
                        Real rl_dir = Real(0.0), tl_beam = Real(1.0), tl_dd = Real(0.0);
                        Real rl_dif = Real(0.0), tl_dif  = Real(1.0);
                        const Real cf_k = scr.c_frac(k);
                        const bool has_cld_k = (sub > 0 && cf_k > Real(1.0e-4));
                        const Real wk = has_cld_k ? Kokkos::min(Real(1.0), cf_k * inv_ctot) : Real(0.0);
                        if (!has_cld_k || wk < Real(0.9999)) {
                            const Real tau_clr = tau_c0 + tau_aer;
                            const Real sca_clr = tau_ray + sca_aer;
                            const Real w0_clr  = (tau_clr > Real(1.0e-12)) ? (sca_clr / tau_clr) : Real(0.0);
                            const Real g_clr   = (sca_clr > Real(1.0e-12)) ? (g_sca_aer / sca_clr) : Real(0.0);
                            delta_eddington_rt_split(tau_clr, w0_clr, g_clr, mu_eff,
                                                     rl_dir, tl_beam, tl_dd, rl_dif, tl_dif);
                        }
                        if (has_cld_k) {
                            const Real g_base  = scr.sw_b(k);
                            const Real ca_nir2 = scr.sw_c(k);
                            Real ssa     = Real(0.9999);
                            Real g_cld_k = g_base;
                            if (b == 2) {
                                ssa     = Real(1.0) - Real(0.13) * ca_nir2;
                                g_cld_k = Kokkos::min(Real(0.95), g_base + Real(0.008));
                            } else if (b == 3) {
                                ssa     = Real(1.0) - ca_nir2;
                                g_cld_k = Kokkos::min(Real(0.95), g_base + Real(0.025));
                            }
                            const Real tc      = x_tc * scr.sw_a(k);
                            const Real tau_tot = tau_c0 + tau_aer + tc;
                            const Real sca_tot = tau_ray + sca_aer + ssa * tc;
                            const Real w0_tot  = (tau_tot > Real(1.0e-12)) ? (sca_tot / tau_tot) : Real(0.0);
                            const Real g_tot   = (sca_tot > Real(1.0e-12))
                                                     ? ((g_sca_aer + ssa * tc * g_cld_k) / sca_tot)
                                                     : Real(0.0);
                            Real rc_dir, tc_beam, tc_dd, rc_dif, tc_dif;
                            delta_eddington_rt_split(tau_tot, w0_tot, g_tot, mu_cld_eff,
                                                     rc_dir, tc_beam, tc_dd, rc_dif, tc_dif);
                            if (wk >= Real(0.9999)) {
                                rl_dir = rc_dir; tl_beam = tc_beam; tl_dd = tc_dd;
                                rl_dif = rc_dif; tl_dif  = tc_dif;
                            } else {
                                const Real om_wk = Real(1.0) - wk;
                                rl_dir  = om_wk * rl_dir  + wk * rc_dir;
                                tl_beam = om_wk * tl_beam + wk * tc_beam;
                                tl_dd   = om_wk * tl_dd   + wk * tc_dd;
                                rl_dif  = om_wk * rl_dif  + wk * rc_dif;
                                tl_dif  = om_wk * tl_dif  + wk * tc_dif;
                            }
                        }
                        const Real r_dif_bot = scr.tmp0(k);
                        const Real r_dir_bot = scr.tmp2(k);
                        const Real inv_d     = Real(1.0) / Kokkos::max(Real(1.0e-6), Real(1.0) - rl_dif * r_dif_bot);
                        const Real b_df_k    = (tl_dd + rl_dif * r_dir_bot * tl_beam) * inv_d;
                        const Real c_ff_k    = tl_dif * inv_d;
                        scr.tmp3(k)     = tl_beam;
                        scr.tmp4(k)     = b_df_k;
                        scr.tmp1(k)     = c_ff_k;
                        scr.tmp2(k + 1) = Kokkos::min(Real(1.0), rl_dir + tl_dif * (r_dir_bot * tl_beam + r_dif_bot * b_df_k));
                        scr.tmp0(k + 1) = Kokkos::min(Real(1.0), rl_dif + tl_dif * r_dif_bot * c_ff_k);
                    }
                    Real f_dir_k = f_toa * weight;
                    Real f_dif_k = Real(0.0);
                    Real f_up_k  = scr.tmp2(nz) * f_dir_k;
                    scr.f_tot_net(nz) += (f_dir_k - f_up_k);
                    for (int k = nz - 1; k >= 0; --k) {
                        f_dif_k = scr.tmp4(k) * f_dir_k + scr.tmp1(k) * f_dif_k;
                        f_dir_k = scr.tmp3(k) * f_dir_k;
                        f_up_k  = scr.tmp2(k) * f_dir_k + scr.tmp0(k) * f_dif_k;
                        scr.f_tot_net(k) += (f_dir_k + f_dif_k - f_up_k);
                    }
                    sw_dn_sfc  += (f_dir_k + f_dif_k);
                    sw_dir_sfc += f_dir_k;
                    sw_net_raw += (f_dir_k + f_dif_k - f_up_k);
                }
            }
        }
    }
    // 3D topographic solar slope-aspect & horizon sky-view adjustment (exact direct/diffuse partition)
    Real topo_scale = Real(1.0);
    Real svf_sfc = Real(1.0);
    if constexpr (has_topo_rad) {
        const Real slx = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), col.slope_x()));
        const Real sly = Kokkos::max(Real(-0.8), Kokkos::min(Real(0.8), col.slope_y()));
        svf_sfc        = Kokkos::max(Real(0.55), Kokkos::min(Real(1.0), col.sky_view()));
        if (sw_dn_sfc > Real(0.0) && (slx != Real(0.0) || sly != Real(0.0) || svf_sfc < Real(0.999))) {
            const Real inv_n   = Real(1.0) / Kokkos::sqrt(Real(1.0) + slx * slx + sly * sly);
            const Real mu_slp  = Kokkos::max(Real(0.0), (mu0 - slx * s_e - sly * s_n) * inv_n);
            const Real dir_fac = Kokkos::max(Real(0.0), Kokkos::min(Real(2.5), mu_slp / Kokkos::max(Real(0.08), mu0)));
            const Real f_dir   = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), sw_dir_sfc / Kokkos::max(Real(1.0e-6), sw_dn_sfc)));
            const Real f_dif   = Real(1.0) - f_dir;
            topo_scale = f_dir * dir_fac + f_dif * svf_sfc;
            sw_dn_sfc *= topo_scale;
        }
    }
    Real sw_net_val = sw_net_raw * topo_scale;

    // 2. Longwave (LW) 5-Band x 2-Term Correlated-k Solver:
    //    - Clear-sky fast path (c_tot <= 1e-6): 0-ULP preserved
    //    - Cloudy path: 3-stream Tripleclouds with Exp-Random overlap (L_cf=5500m, L_i=2750m)
    //      and Cloud-Only Linear-in-tau Planck weighting (ck > 1e-4 only).
    const bool col_is_clear = (c_tot <= Real(1.0e-6));
    for (int k = 0; k < nz; ++k) {
        Real s_pf  = scr.sqrt_pf(k);
        Real pf_k  = s_pf * s_pf;
        Real T_k   = scr.T_col(k);
        Real air_m = scr.u_air(k);
        Real h2o_m = scr.u_h2o(k);
        Real qv_k  = (air_m > Real(1.0e-12)) ? (h2o_m / air_m) : Real(0.0);
        Real p_broad = s_pf * Kokkos::sqrt(s_pf) * Kokkos::sqrt(Real(260.0) / T_k);
        Real e_h2o_atm = (qv_k / (static_cast<Real>(phys::eps_v) + qv_k)) * pf_k;
        Real t_cont = rad_fast_exp(Kokkos::max(Real(-3.0), Kokkos::min(Real(3.0),
                                   Real(1800.0) * (Real(1.0) / T_k - Real(1.0 / 296.0)))));
        scr.sw_a(k)  = h2o_m * e_h2o_atm * t_cont;   // u_cont
        scr.sw_b(k)  = scr.u_o3(k) * s_pf;           // u_o3 * sqrt(pf) (used only on b == 2)
        scr.u_h2o(k) = h2o_m * p_broad;              // u_h2o * p_broad
        scr.u_air(k) = air_m * p_broad;              // u_air * p_broad
    }
    if (!col_is_clear) {
        // Precompute Exp-Random overlap decorrelation alpha_cf(k) in sw_c,
        // 2-region cloud transmittances in tmp3/tmp4, and half-level temperatures T_half(0..nz) in tmp0.
        for (int k = 0; k < nz; ++k) {
            if (k + 1 < nz) {
                const Real dz_mid = Real(0.5) * (col.dz_s(k) + col.dz_s(k + 1));
                scr.sw_c(k) = cloud_overlap_alpha(dz_mid);
            } else {
                scr.sw_c(k) = Real(0.0);
            }
            if (scr.c_frac(k) > Real(1.0e-4)) {
                const Real tau_lw_d = scr.tr_cld_lw(k);
                scr.tmp3(k) = rad_fast_exp(-Kokkos::min(Real(25.0), tc_x1 * tau_lw_d));
                scr.tmp4(k) = rad_fast_exp(-Kokkos::min(Real(25.0), tc_x2 * tau_lw_d));
            } else {
                scr.tmp3(k) = Real(1.0);
                scr.tmp4(k) = Real(1.0);
            }
        }
        for (int k = 1; k < nz; ++k) {
            const Real dz_m = col.dz_s(k - 1);
            const Real dz_p = col.dz_s(k);
            const Real t_if = (dz_p * scr.T_col(k - 1) + dz_m * scr.T_col(k)) /
                              Kokkos::max(Real(1.0e-3), dz_m + dz_p);
            scr.tmp0(k) = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), t_if));
        }
        if (nz > 1) {
            scr.tmp0(0)  = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), Real(2.0) * scr.T_col(0) - scr.tmp0(1)));
            scr.tmp0(nz) = Kokkos::max(Real(170.0), Kokkos::min(Real(350.0), Real(2.0) * scr.T_col(nz - 1) - scr.tmp0(nz - 1)));
        } else {
            scr.tmp0(0) = scr.T_col(0);
            scr.tmp0(1) = scr.T_col(0);
        }
    }

    // Calibrated 5-band x 2-term correlated-k LW gas optics matching McClatchey (1972) LBLRTM/ICRCCM
    // clear-sky surface LW_down and TOA OLR within ~±0.3..3 W/m^2 across SAW, MLW, and MLS.
    constexpr Real lw_gw[2]       = {Real(0.60), Real(0.40)};
    // v5.4.4 P1-LW: Band-0 (0-540 cm^-1 rotational H2O) downward stream uses physical Elsasser
    // diffusivity D_dn_b0 = lw_d_up (1.66, keeping lw_d_dn = 1.95 on Bands 1-4) with downward
    // quadrature weights {0.42, 0.58} to recover ultra-dry (PWAT < 3.5 mm) clear-sky DLWRF
    // while keeping upward weights {0.60, 0.40} (0-ULP TOA OLR parity) and exact Kirchhoff closure.
    constexpr Real lw_gw_dn_b0[2] = {Real(0.42), Real(0.58)};
    constexpr Real lw_kh2o[5][2] = {
        {Real(0.235),  Real(6.00)},
        {Real(0.026),  Real(0.85)},
        {Real(0.0012), Real(0.014)},
        {Real(0.38),   Real(7.00)},
        {Real(0.02),   Real(0.30)}
    };
    constexpr Real lw_kco2[5][2] = {
        {Real(1.5e-6), Real(8.0e-6)},
        {Real(8.9e-5), Real(1.2e-3)},
        {Real(1.0e-6), Real(6.0e-6)},
        {Real(1.0e-6), Real(5.0e-6)},
        {Real(2.5e-5), Real(2.5e-4)}
    };
    constexpr Real lw_kcont[5]    = {Real(0.25), Real(0.12), Real(0.76), Real(0.04), Real(0.0)};
    // v5.3.4 P0-R3: Mild downward-stream clear-sky LW_dn calibration (D_dn = 1.95, kct2_dn = 0.58)
    // improves high-elevation dry clear-sky LW_dn (+7..+8 W/m^2) while keeping the upward LW sweep
    // (D_up = 1.66, lw_kcont[2] = 0.76) 100% exact baseline -> 0.000 W/m^2 TOA OLR shift and
    // machine-exact column energy conservation with zero extra SMEM arrays!
    constexpr Real lw_kcont_dn[5] = {Real(0.25), Real(0.12), Real(0.58), Real(0.04), Real(0.0)};
    constexpr Real lw_d_up        = Real(1.66);
    constexpr Real lw_d_dn        = Real(1.95);
    constexpr Real lw_ko3[5]      = {Real(0.0),  Real(0.0),  Real(132.0), Real(0.0), Real(0.0)};

    Real lw_dn_tot = Real(0.0);
    Real lw_up_sfc_tot = Real(0.0);
    Real ts_k = Kokkos::max(Real(180.0), Kokkos::min(Real(350.0), col.t_skin()));
    Real ts2 = ts_k * ts_k;
    Real b_sfc = SIGMA_SB * ts2 * ts2;
    Real w_sfc[5];
    planck_band_weights(ts_k, w_sfc);

    const Real exp_m25      = rad_fast_exp(Real(-25.0));

    for (int b = 0; b < 5; ++b) {
        const Real b_sfc_b  = w_sfc[b] * b_sfc;
        const bool has_cont = (b < 4);
        const bool has_o3   = (b == 2);

        for (int g = 0; g < 2; ++g) {
            const Real wg      = lw_gw[g];
            const Real wg_dn   = (b == 0) ? lw_gw_dn_b0[g] : wg;
            const Real d_dn_b  = (b == 0) ? lw_d_up : lw_d_dn;
            const Real kh2o    = lw_kh2o[b][g];
            const Real kco2    = lw_kco2[b][g];
            const Real kcnt_up = lw_kcont[b];
            const Real kcnt_dn = lw_kcont_dn[b];
            const Real ko3     = lw_ko3[b];

            if (col_is_clear) {
                // Fast clear-sky path (c_frac == 0 everywhere): fused opt-depth + downward pass,
                // inline 1-cycle constant-cache Planck LUT + warp-strided SMEM scratch on GPU
                Real f_dn = Real(0.0);
                for (int k = nz - 1; k >= 0; --k) {
                    Real tau_g_up = kh2o * scr.u_h2o(k) + kco2 * scr.u_air(k);
                    Real tau_g_dn = tau_g_up;
                    if (has_cont) {
                        const Real u_cnt = scr.sw_a(k);
                        tau_g_up += kcnt_up * u_cnt;
                        tau_g_dn += kcnt_dn * u_cnt;
                    }
                    if (has_o3) {
                        const Real tau_o3 = ko3 * scr.sw_b(k);
                        tau_g_up += tau_o3;
                        tau_g_dn += tau_o3;
                    }
                    if constexpr (has_smoke_acc) {
                        if (col_has_smoke) {
                            const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(col.q_smoke(k)));
                            if (qs_k > Real(1.0e-12)) {
                                const Real dtau_550 = smoke_cap_scale * SMOKE_EXT_550 * qs_k * (col.rho_bar(k) * col.dz_s(k));
                                const Real tau_smk  = smoke_lw_tau(dtau_550);
                                tau_g_up += tau_smk;
                                tau_g_dn += tau_smk;
                            }
                        }
                    }
                    Real tr_clr_up = rad_fast_exp(-Kokkos::min(Real(25.0), lw_d_up * tau_g_up));
                    Real tr_clr_dn = rad_fast_exp(-Kokkos::min(Real(25.0), d_dn_b * tau_g_dn));
                    scr.tmp1(k) = tr_clr_up;
                    Real b_k = wg_dn * planck_band_emission(scr.T_col(k), b);
                    f_dn = tr_clr_dn * f_dn + (Real(1.0) - tr_clr_dn) * b_k;
                    scr.f_tot_net(k) += f_dn;
                }

                Real f_up = em_sfc * (wg * b_sfc_b) + (Real(1.0) - em_sfc) * f_dn;
                lw_dn_tot     += f_dn;
                lw_up_sfc_tot += f_up;
                scr.f_tot_net(0)  -= f_up;

                for (int k = 0; k < nz; ++k) {
                    Real tr_clr = scr.tmp1(k);
                    Real b_k = wg * planck_band_emission(scr.T_col(k), b);
                    f_up = tr_clr * f_up + (Real(1.0) - tr_clr) * b_k;
                    scr.f_tot_net(k + 1) -= f_up;
                }
            } else {
                // Cloudy column: 3-stream Tripleclouds (Clear, Thin c1, Thick c2) with conservative
                // Exp-Random overlap (L_cf = 5500 m, L_i = 2750 m) & cloud-only linear-in-tau (ck > 1e-4).
                Real f_dn_clr = Real(0.0);
                Real f_dn_c1  = Real(0.0);
                Real f_dn_c2  = Real(0.0);
                Real c_prev   = Real(0.0);
                for (int k = nz - 1; k >= 0; --k) {
                    Real tau_g_up = kh2o * scr.u_h2o(k) + kco2 * scr.u_air(k);
                    Real tau_g_dn = tau_g_up;
                    if (has_cont) {
                        const Real u_cnt = scr.sw_a(k);
                        tau_g_up += kcnt_up * u_cnt;
                        tau_g_dn += kcnt_dn * u_cnt;
                    }
                    if (has_o3) {
                        const Real tau_o3 = ko3 * scr.sw_b(k);
                        tau_g_up += tau_o3;
                        tau_g_dn += tau_o3;
                    }
                    if constexpr (has_smoke_acc) {
                        if (col_has_smoke) {
                            const Real qs_k = Kokkos::max(Real(0.0), static_cast<Real>(col.q_smoke(k)));
                            if (qs_k > Real(1.0e-12)) {
                                const Real dtau_550 = smoke_cap_scale * SMOKE_EXT_550 * qs_k * (col.rho_bar(k) * col.dz_s(k));
                                const Real tau_smk  = smoke_lw_tau(dtau_550);
                                tau_g_up += tau_smk;
                                tau_g_dn += tau_smk;
                            }
                        }
                    }
                    const Real tau_up_d  = lw_d_up * tau_g_up;
                    const Real tau_dn_d  = d_dn_b * tau_g_dn;
                    const Real tr_clr_up = rad_fast_exp(-Kokkos::min(Real(25.0), tau_up_d));
                    const Real tr_clr_dn = rad_fast_exp(-Kokkos::min(Real(25.0), tau_dn_d));
                    scr.tmp1(k) = tr_clr_up;
                    scr.tmp2(k) = tau_up_d;

                    const Real ck = scr.c_frac(k);
                    Real in_clr = Real(0.0);
                    Real in_c1  = Real(0.0);
                    Real in_c2  = Real(0.0);
                    if (k + 1 < nz) {
                        const Real alpha   = scr.sw_c(k);
                        const Real alpha_i = alpha * alpha;
                        const Real p_cc = (c_prev > Real(1.0e-6))
                                              ? (alpha * (Kokkos::min(c_prev, ck) / c_prev) + (Real(1.0) - alpha) * ck)
                                              : Real(0.0);
                        const Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                              ? (alpha * (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev)) +
                                                 (Real(1.0) - alpha) * ck)
                                              : Real(0.0);
                        const Real f_c_prev = f_dn_c1 + f_dn_c2;
                        in_clr = (Real(1.0) - p_0c) * f_dn_clr + (Real(1.0) - p_cc) * f_c_prev;
                        const Real cld_mix = p_0c * f_dn_clr + p_cc * (Real(1.0) - alpha_i) * f_c_prev;
                        const Real p_cc_ai = p_cc * alpha_i;
                        in_c1 = tc_w1 * cld_mix + p_cc_ai * f_dn_c1;
                        in_c2 = tc_w2 * cld_mix + p_cc_ai * f_dn_c2;
                    }

                    const Real b_k = wg_dn * planck_band_emission(scr.T_col(k), b);
                    f_dn_clr = tr_clr_dn * in_clr + (Real(1.0) - tr_clr_dn) * (Real(1.0) - ck) * b_k;
                    if (ck > Real(1.0e-4)) {
                        const Real tr_c1_dn   = Kokkos::max(exp_m25, tr_clr_dn * scr.tmp3(k));
                        const Real tr_c2_dn   = Kokkos::max(exp_m25, tr_clr_dn * scr.tmp4(k));
                        const Real tau_lw_d   = scr.tr_cld_lw(k);
                        const Real b_bot      = wg_dn * planck_band_emission(scr.tmp0(k), b);
                        const Real psi_c1_dn  = lw_lin_tau_psi(tau_dn_d + tc_x1 * tau_lw_d, tr_c1_dn);
                        const Real psi_c2_dn  = lw_lin_tau_psi(tau_dn_d + tc_x2 * tau_lw_d, tr_c2_dn);
                        const Real b_eff_c1   = psi_c1_dn * b_k + (Real(1.0) - psi_c1_dn) * b_bot;
                        const Real b_eff_c2   = psi_c2_dn * b_k + (Real(1.0) - psi_c2_dn) * b_bot;
                        f_dn_c1 = tr_c1_dn * in_c1 + (Real(1.0) - tr_c1_dn) * (tc_w1 * ck) * b_eff_c1;
                        f_dn_c2 = tr_c2_dn * in_c2 + (Real(1.0) - tr_c2_dn) * (tc_w2 * ck) * b_eff_c2;
                    } else {
                        f_dn_c1 = tr_clr_dn * in_c1 + (Real(1.0) - tr_clr_dn) * (tc_w1 * ck) * b_k;
                        f_dn_c2 = tr_clr_dn * in_c2 + (Real(1.0) - tr_clr_dn) * (tc_w2 * ck) * b_k;
                    }
                    scr.f_tot_net(k) += (f_dn_clr + f_dn_c1 + f_dn_c2);
                    c_prev = ck;
                }

                // Surface emission + reflection partitioned into layer-0 Clear / Thin / Thick regions
                const Real c0       = scr.c_frac(0);
                const Real f_dn_0   = f_dn_clr + f_dn_c1 + f_dn_c2;
                const Real b_sfc_bg = wg * b_sfc_b;
                Real f_up_clr = em_sfc * (Real(1.0) - c0) * b_sfc_bg + (Real(1.0) - em_sfc) * f_dn_clr;
                Real f_up_c1  = em_sfc * (tc_w1 * c0) * b_sfc_bg     + (Real(1.0) - em_sfc) * f_dn_c1;
                Real f_up_c2  = em_sfc * (tc_w2 * c0) * b_sfc_bg     + (Real(1.0) - em_sfc) * f_dn_c2;
                const Real f_up_0 = f_up_clr + f_up_c1 + f_up_c2;

                lw_dn_tot     += f_dn_0;
                lw_up_sfc_tot += f_up_0;
                scr.f_tot_net(0)  -= f_up_0;

                // Upward pass with exact conservative 3-stream Exp-Random overlap & cloud-only linear-in-tau
                c_prev = c0;
                for (int k = 0; k < nz; ++k) {
                    const Real ck = scr.c_frac(k);
                    Real in_clr = f_up_clr;
                    Real in_c1  = f_up_c1;
                    Real in_c2  = f_up_c2;
                    if (k > 0) {
                        const Real alpha   = scr.sw_c(k - 1);
                        const Real alpha_i = alpha * alpha;
                        const Real p_cc = (c_prev > Real(1.0e-6))
                                              ? (alpha * (Kokkos::min(c_prev, ck) / c_prev) + (Real(1.0) - alpha) * ck)
                                              : Real(0.0);
                        const Real p_0c = (c_prev < Real(1.0) - Real(1.0e-6))
                                              ? (alpha * (Kokkos::max(Real(0.0), ck - c_prev) / (Real(1.0) - c_prev)) +
                                                 (Real(1.0) - alpha) * ck)
                                              : Real(0.0);
                        const Real f_c_prev = f_up_c1 + f_up_c2;
                        in_clr = (Real(1.0) - p_0c) * f_up_clr + (Real(1.0) - p_cc) * f_c_prev;
                        const Real cld_mix = p_0c * f_up_clr + p_cc * (Real(1.0) - alpha_i) * f_c_prev;
                        const Real p_cc_ai = p_cc * alpha_i;
                        in_c1 = tc_w1 * cld_mix + p_cc_ai * f_up_c1;
                        in_c2 = tc_w2 * cld_mix + p_cc_ai * f_up_c2;
                    }

                    const Real tr_clr = scr.tmp1(k);
                    const Real b_k    = wg * planck_band_emission(scr.T_col(k), b);
                    f_up_clr = tr_clr * in_clr + (Real(1.0) - tr_clr) * (Real(1.0) - ck) * b_k;
                    if (ck > Real(1.0e-4)) {
                        const Real tr_c1_up   = Kokkos::max(exp_m25, tr_clr * scr.tmp3(k));
                        const Real tr_c2_up   = Kokkos::max(exp_m25, tr_clr * scr.tmp4(k));
                        const Real tau_up_d   = scr.tmp2(k);
                        const Real tau_lw_d   = scr.tr_cld_lw(k);
                        const Real b_top      = wg * planck_band_emission(scr.tmp0(k + 1), b);
                        const Real psi_c1_up  = lw_lin_tau_psi(tau_up_d + tc_x1 * tau_lw_d, tr_c1_up);
                        const Real psi_c2_up  = lw_lin_tau_psi(tau_up_d + tc_x2 * tau_lw_d, tr_c2_up);
                        const Real b_eff_c1   = psi_c1_up * b_k + (Real(1.0) - psi_c1_up) * b_top;
                        const Real b_eff_c2   = psi_c2_up * b_k + (Real(1.0) - psi_c2_up) * b_top;
                        f_up_c1 = tr_c1_up * in_c1 + (Real(1.0) - tr_c1_up) * (tc_w1 * ck) * b_eff_c1;
                        f_up_c2 = tr_c2_up * in_c2 + (Real(1.0) - tr_c2_up) * (tc_w2 * ck) * b_eff_c2;
                    } else {
                        f_up_c1 = tr_clr * in_c1 + (Real(1.0) - tr_clr) * (tc_w1 * ck) * b_k;
                        f_up_c2 = tr_clr * in_c2 + (Real(1.0) - tr_clr) * (tc_w2 * ck) * b_k;
                    }
                    scr.f_tot_net(k + 1) -= (f_up_clr + f_up_c1 + f_up_c2);
                    c_prev = ck;
                }
            }
        }
    }
    // Terrain valley sky-view LW trapping with exact Kirchhoff surface balance matching surface_column.hpp.
    Real lw_dn_sfc_eff = lw_dn_tot;
    Real lw_net_sfc_eff = lw_dn_tot - lw_up_sfc_tot;
    if constexpr (has_topo_rad) {
        if (svf_sfc < Real(0.999)) {
            const Real lw_wall = em_sfc * b_sfc;
            lw_dn_sfc_eff  = svf_sfc * lw_dn_tot + (Real(1.0) - svf_sfc) * lw_wall;
            lw_net_sfc_eff = em_sfc * (lw_dn_sfc_eff - b_sfc);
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
        Real df_net = scr.f_tot_net(k + 1) - scr.f_tot_net(k);
        Real dth_dt = df_net / Kokkos::max(Real(1.0e-3), air_m * cp_r * pi_k);
        Real dth_c  = Kokkos::isfinite(dth_dt)
                          ? Kokkos::max(Real(-4.2e-3), Kokkos::min(Real(4.2e-3), dth_dt))
                          : Real(0.0);
        col.set_rad_tend(k, dth_c);
    }
}

// Backward-compatible default entry point (thread-local stack scratch, ideal for CPU OpenMP & unit tests)
template <int MAX_K = RAD_MAX_NZ, typename RadColumnAccessor>
ECHO_INLINE void compute_radiation_column(RadColumnAccessor& col, int nz,
                                          int doy, double utc_now,
                                          bool has_moist, bool has_ice,
                                          bool enable_smoke_rad = false) {
    if (nz <= 0 || nz > MAX_K) return;
    LocalRadScratch<MAX_K> scr;
    compute_radiation_column_impl(col, scr, nz, doy, utc_now, has_moist, has_ice, enable_smoke_rad);
}

// TeamPolicy / GPU shared-memory entry point (RAD-1: 0 B thread-local spill, 0 bank conflicts when stride % 32 == 0;
// caller provides stride * rad_smem_floats_per_thread(nz) floats of warp-strided shared memory).
template <typename RadColumnAccessor>
ECHO_INLINE void compute_radiation_column_smem(RadColumnAccessor& col, Real* smem_base, int tid, int stride,
                                               int nz, int doy, double utc_now,
                                               bool has_moist, bool has_ice,
                                               bool enable_smoke_rad = false) {
    if (nz <= 0 || nz > RAD_MAX_NZ) return;
    SmemRadScratch scr{smem_base, tid, stride, nz};
    compute_radiation_column_impl(col, scr, nz, doy, utc_now, has_moist, has_ice, enable_smoke_rad);
}

// Deprecated no-op kept briefly for cross-bucket link safety while Ffsl3D switches to rescale_sw_zenith.
inline void set_last_rad_sw_utc(double) {}

}  // namespace echo::radiation
