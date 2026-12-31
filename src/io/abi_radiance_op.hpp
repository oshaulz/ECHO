#pragma once

#include "core/types.hpp"

#include <Kokkos_Core.hpp>

namespace echo::abi {

// =============================================================================
// Native GPU Correlated-k GOES-16/18 ABI All-Sky Radiance Forward + TLM/Adjoint
//   Zero RTTOV / CRTM dependencies; shares ECHO's correlated-k LW gas optics
//   (pressure-broadened H2O absorption + H2O self-continuum + dry-air CO2/CH4)
//   upgraded with continuous partial-to-full cloud hydrometeor (qc, qi, qr)
//   effective-extinction weighting & cloud-top LW scattering (Chou et al. 1999
//   / delta-scaled two-stream emissivity + cold-sky backscatter).
//
// Supported GOES-16/18 ABI Channels:
//   0: Band 8  (WV 6.19 um, nu = 1615.51 cm^-1) - upper-tropospheric water vapor
//   1: Band 9  (WV 6.95 um, nu = 1438.85 cm^-1) - mid-tropospheric water vapor
//   2: Band 10 (WV 7.34 um, nu = 1362.40 cm^-1) - lower-mid tropospheric water vapor
//   3: Band 13 (IR 10.35 um, nu = 966.18 cm^-1) - clean IR window / cloud top / T_skin
//
// CUDA/SM90 Stack Hygiene:
//   All `*_stream` forward and Jacobian/adjoint functions use ZERO per-level
//   stack arrays (`0 B` local-memory spill!), streaming layers via lightweight
//   `ECHO_INLINE` functors and caller-supplied 1D scratch views.
// =============================================================================

constexpr int kNumChannels = 4;
constexpr int kMaxLevels   = 128;

// Radiative constants for monochromatic Planck function B_nu(T) [mW m^-2 sr^-1 cm]
//   B_nu(T) = (c1 * nu^3) / (exp(c2 * nu / T) - 1)
//   c1 = 2 h c^2 * 1e11 [mW m^-2 sr^-1 cm^4],  c2 = h c / k_B * 100 [cm K]
constexpr double kPlanckC1 = 1.191042972e-5;
constexpr double kPlanckC2 = 1.438776877;

// Minimum sub-grid cloud-inhomogeneity weighting factor for optically thin partial clouds
// (smoothly approaches 1.0 as layer cloud optical depth increases past tau_c_scale)
constexpr double kCloudInhomMin = 0.70;

struct ChannelSpec {
    double nu_cm1;       // Central wavenumber [cm^-1]
    double gw[2];        // Correlated-k quadrature weights (sum = 1.0)
    double k_h2o[2];     // H2O line absorption coeffs [m^2 kg^-1]
    double k_air[2];     // Well-mixed gas (CO2/CH4/N2O) absorption coeffs [m^2 kg^-1]
    double k_cont;       // H2O self-continuum absorption coeff [m^2 kg^-1]
    double k_liq;        // Liquid cloud LW mass extinction coeff [m^2 kg^-1]
    double k_ice;        // Ice cloud LW mass extinction coeff [m^2 kg^-1]
    double k_rain;       // Rain LW mass extinction coeff [m^2 kg^-1]
    double ssa_liq;      // Liquid cloud backscattering LW single-scattering albedo
    double ssa_ice;      // Ice cloud backscattering LW single-scattering albedo
    double ssa_rain;     // Rain backscattering LW single-scattering albedo
    double tau_c_scale;  // Smooth partial-to-full cloud effective-extinction scale
    double fk1;          // NOAA GOES-18/19 L1b polychromatic Planck constant fk1 [mW m^-2 sr^-1 cm]
    double fk2;          // NOAA GOES-18/19 L1b polychromatic Planck constant fk2 [K]
    double bc1;          // NOAA GOES-18/19 L1b bandpass correction offset bc1 [K]
    double bc2;          // NOAA GOES-18/19 L1b bandpass correction slope bc2 [dimensionless]
};

ECHO_INLINE ChannelSpec get_channel_spec(int ch) {
    // Channel parameters aligned with ECHO radiation_column.hpp LW correlated-k optics
    // and GOES-18/19 ABI Band 8, 9, 10, 13 operational L1b spectral response constants.
    if (ch == 0) {
        // ABI Band 8: 6.19 um upper-tropospheric WV (peaks ~300-400 hPa)
        return ChannelSpec{
            1615.51,
            {0.60, 0.40},
            {5.50, 55.0},
            {1.0e-6, 5.0e-6},
            0.04,
            135.0,
            58.0,
            22.0,
            0.02,
            0.09,
            0.05,
            0.50,
            50397.5,
            2327.13,
            1.70287,
            0.996335};
    }
    if (ch == 1) {
        // ABI Band 9: 6.95 um mid-tropospheric WV (peaks ~450-550 hPa)
        return ChannelSpec{
            1438.85,
            {0.60, 0.40},
            {1.90, 19.0},
            {1.0e-6, 5.0e-6},
            0.08,
            132.0,
            56.0,
            21.0,
            0.02,
            0.08,
            0.05,
            0.50,
            35643.5,
            2073.37,
            0.30429,
            0.999275};
    }
    if (ch == 2) {
        // ABI Band 10: 7.34 um lower-mid tropospheric WV (peaks ~600-750 hPa)
        return ChannelSpec{
            1362.40,
            {0.60, 0.40},
            {0.65, 6.50},
            {1.2e-6, 6.0e-6},
            0.14,
            130.0,
            55.0,
            20.0,
            0.02,
            0.07,
            0.04,
            0.50,
            30152.6,
            1960.92,
            0.05544,
            0.999860};
    }
    // ABI Band 13: 10.35 um clean IR window (surface + all-sky cloud top)
    return ChannelSpec{
        966.18,
        {0.60, 0.40},
        {0.0012, 0.012},
        {1.0e-6, 6.0e-6},
        0.76,
        125.0,
        52.0,
        18.0,
        0.02,
        0.11,
        0.05,
        0.50,
        10839.4,
        1394.29,
        0.07603,
        0.999745};
}

// Monochromatic Planck radiance B_nu(T) and exact derivative dB_nu/dT (legacy helper)
ECHO_INLINE double planck_radiance(double nu, double T, double& dB_dT) {
    const double nu3  = nu * nu * nu;
    const double c1n3 = kPlanckC1 * nu3;
    const double c2n  = kPlanckC2 * nu;
    const double x    = c2n / T;
    const double ex   = Kokkos::exp(x);
    const double den  = ex - 1.0;
    const double B    = c1n3 / den;
    dB_dT = B * (x / T) * (ex / den);
    return B;
}

// Exact inverse monochromatic Planck brightness temperature T_B(I) and derivative dT_B/dI (legacy helper)
ECHO_INLINE double inv_planck_bt(double nu, double rad, double& dTB_dI) {
    const double nu3  = nu * nu * nu;
    const double c1n3 = kPlanckC1 * nu3;
    const double c2n  = kPlanckC2 * nu;
    const double I    = Kokkos::max(1.0e-12, rad);
    const double lg   = Kokkos::log(1.0 + c1n3 / I);
    const double tb   = c2n / lg;
    dTB_dI = (tb * tb / c2n) * (c1n3 / (I * (I + c1n3)));
    return tb;
}

// NOAA GOES-18/19 polychromatic Planck radiance B_ch(T) and exact analytical derivative dB_ch/dT
ECHO_INLINE double planck_radiance_poly(const ChannelSpec& sp, double T, double& dB_dT) {
    const double teff = Kokkos::max(1.0, sp.bc1 + sp.bc2 * T);
    const double x    = sp.fk2 / teff;
    const double ex   = Kokkos::exp(x);
    const double den  = ex - 1.0;
    const double B    = sp.fk1 / den;
    dB_dT = sp.bc2 * B * (x / teff) * (ex / den);
    return B;
}

// Exact inverse NOAA GOES-18/19 polychromatic brightness temperature T_B(I) and derivative dT_B/dI
ECHO_INLINE double inv_planck_bt_poly(const ChannelSpec& sp, double rad, double& dTB_dI) {
    const double I    = Kokkos::max(1.0e-12, rad);
    const double lg   = Kokkos::log(1.0 + sp.fk1 / I);
    const double teff = sp.fk2 / lg;
    const double tb   = (teff - sp.bc1) / sp.bc2;
    dTB_dI = (teff * teff / (sp.bc2 * sp.fk2)) * (sp.fk1 / (I * (I + sp.fk1)));
    return tb;
}

// Convert zenith angle [deg] to slant-path secant factor sec(theta) in [1.0, 2.9238]
ECHO_INLINE double zenith_deg_to_secant(double zenith_deg) {
    const double deg_clamped = Kokkos::max(0.0, Kokkos::min(70.0, zenith_deg));
    const double rad = deg_clamped * (3.14159265358979323846 / 180.0);
    return 1.0 / Kokkos::max(0.342, Kokkos::cos(rad));
}

// Exact unpolarized complex Fresnel 10.35 um seawater emissivity (Masuda et al. 1988, smooth ocean;
// refractive index N = n - i*k with n = 1.195, k = 0.051 at 10.35 um).
ECHO_INLINE double ocean_ir103_emissivity(double zenith_deg) {
    const double deg = Kokkos::max(0.0, Kokkos::min(70.0, zenith_deg));
    const double rad = deg * (3.14159265358979323846 / 180.0);
    const double ct  = Kokkos::cos(rad);
    const double st  = Kokkos::sin(rad);
    const double st2 = st * st;

    const double n_sw  = 1.195;
    const double k_sw  = 0.051;
    const double eps_r = n_sw * n_sw - k_sw * k_sw;
    const double eps_i = 2.0 * n_sw * k_sw;

    // Complex sqrt((eps_r - sin^2(theta)) - i*eps_i) = a - i*b
    const double u = eps_r - st2;
    const double v = eps_i;
    const double r = Kokkos::sqrt(u * u + v * v);
    const double a = Kokkos::sqrt(Kokkos::max(1.0e-15, 0.5 * (r + u)));
    const double b = Kokkos::sqrt(Kokkos::max(0.0, 0.5 * (r - u)));

    const double rs_num = (ct - a) * (ct - a) + b * b;
    const double rs_den = (ct + a) * (ct + a) + b * b;
    const double rs     = rs_num / Kokkos::max(1.0e-15, rs_den);

    const double ec_r   = eps_r * ct;
    const double ec_i   = eps_i * ct;
    const double rp_num = (ec_r - a) * (ec_r - a) + (ec_i - b) * (ec_i - b);
    const double rp_den = (ec_r + a) * (ec_r + a) + (ec_i + b) * (ec_i + b);
    const double rp     = rp_num / Kokkos::max(1.0e-15, rp_den);

    const double em = 1.0 - 0.5 * (rs + rp);
    return Kokkos::max(0.5, Kokkos::min(1.0, em));
}

// Geer & Bauer (2011) symmetric all-sky ABI observation error inflation [K]
ECHO_INLINE double geer_bauer_abi_obs_error(double sig0,
                                            double bt_obs,
                                            double bt_bg,
                                            double bt_clr) {
    const double s0    = Kokkos::max(1.0e-5, sig0);
    const double c_obs = Kokkos::max(0.0, bt_clr - bt_obs);
    const double c_bg  = Kokkos::max(0.0, bt_clr - bt_bg);
    const double c_sym = 0.5 * (c_obs + c_bg);
    return Kokkos::sqrt(s0 * s0 + c_sym * c_sym);
}

// Register-only single-layer all-sky optics (forward only, 0 array storage).
// Outputs:
//   B_out  : layer Planck radiance B_nu(T)
//   tr_out : layer effective transmittance exp(-tau_eff)
//   em_out : layer effective thermal emissivity (1 - omega_eff) * (1 - tr_out)
// Note: when qc = qi = qr = 0 (clear sky), omega_eff = 0 and em_out = 1 - tr_out,
//       preserving bit-for-bit identity with the clear-sky gas operator.
ECHO_INLINE void eval_layer_optics_allsky(const ChannelSpec& sp, int g, double sec_th,
                                          double T_raw, double qv_raw,
                                          double qc_raw, double qi_raw, double qr_raw,
                                          double pf_raw, double am_raw,
                                          double& B_out, double& tr_out, double& em_out) {
    const double eps_v = double(phys::eps_v);
    const double Tk    = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
    const double qvk   = Kokkos::max(0.0, qv_raw);
    const double qck   = Kokkos::max(0.0, qc_raw);
    const double qik   = Kokkos::max(0.0, qi_raw);
    const double qrk   = Kokkos::max(0.0, qr_raw);
    const double pfk   = Kokkos::max(1.0e-5, pf_raw);
    const double am    = Kokkos::max(0.0, am_raw);

    double dB_unused = 0.0;
    B_out = planck_radiance_poly(sp, Tk, dB_unused);

    const double p_broad = pfk * Kokkos::sqrt(260.0 / Tk);
    const double u_h2o   = qvk * am;
    const double e_v     = (qvk / (eps_v + qvk)) * pfk;
    const double xc      = Kokkos::max(-3.0, Kokkos::min(3.0, 1800.0 * (1.0 / Tk - 1.0 / 296.0)));
    const double u_cont  = u_h2o * e_v * Kokkos::exp(xc);
    const double tau_gas = sp.k_h2o[g] * u_h2o * p_broad +
                           sp.k_cont * u_cont +
                           sp.k_air[g] * am * p_broad;

    const double tau_liq = sp.k_liq * qck * am;
    const double tau_ice = sp.k_ice * qik * am;
    const double tau_rn  = sp.k_rain * qrk * am;
    const double tau_lin = tau_liq + tau_ice + tau_rn;

    // Continuous partial-to-full cloud effective-extinction weighting
    const double chi     = kCloudInhomMin +
                           (1.0 - kCloudInhomMin) * (tau_lin / (tau_lin + sp.tau_c_scale));
    const double tau_cld = chi * tau_lin;
    const double sca_raw = chi * (sp.ssa_liq * tau_liq +
                                  sp.ssa_ice * tau_ice +
                                  sp.ssa_rain * tau_rn);

    const double tau_raw = sec_th * (tau_gas + tau_cld);
    const double tau     = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
    const double omega   = (sec_th * sca_raw) / (tau_raw + 1.0e-12);

    tr_out = Kokkos::exp(-tau);
    em_out = (1.0 - omega) * (1.0 - tr_out);
}

// Backward-compatible 4-field layer optics helper (qr = 0)
ECHO_INLINE void eval_layer_optics(const ChannelSpec& sp, int g, double sec_th,
                                   double T_raw, double qv_raw, double qc_raw, double qi_raw,
                                   double pf_raw, double am_raw,
                                   double& B_out, double& tr_out) {
    double em_unused = 0.0;
    eval_layer_optics_allsky(sp, g, sec_th, T_raw, qv_raw, qc_raw, qi_raw, 0.0,
                             pf_raw, am_raw, B_out, tr_out, em_unused);
}

// Register-only single-layer all-sky optics + exact analytical scalar derivatives (0 array storage)
struct LayerOpticsDeriv {
    double B;
    double dB_dT;
    double tr;
    double em;
    double omega;
    double dtau_dT;
    double dtau_dqv;
    double dtau_dqc;
    double dtau_dqi;
    double dtau_dqr;
    double domega_dT;
    double domega_dqv;
    double domega_dqc;
    double domega_dqi;
    double domega_dqr;
};

ECHO_INLINE void eval_layer_optics_allsky_deriv(const ChannelSpec& sp, int g, double sec_th,
                                                double T_raw, double qv_raw,
                                                double qc_raw, double qi_raw, double qr_raw,
                                                double pf_raw, double am_raw,
                                                LayerOpticsDeriv& out) {
    const double eps_v  = double(phys::eps_v);
    const double Tk     = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
    const double dTe_dT = (T_raw > 160.0 && T_raw < 350.0) ? 1.0 : 0.0;
    const double qvk    = Kokkos::max(0.0, qv_raw);
    const double qck    = Kokkos::max(0.0, qc_raw);
    const double qik    = Kokkos::max(0.0, qi_raw);
    const double qrk    = Kokkos::max(0.0, qr_raw);
    const double dqv_a  = (qv_raw > 0.0) ? 1.0 : 0.0;
    const double dqc_a  = (qc_raw > 0.0) ? 1.0 : 0.0;
    const double dqi_a  = (qi_raw > 0.0) ? 1.0 : 0.0;
    const double dqr_a  = (qr_raw > 0.0) ? 1.0 : 0.0;
    const double pfk    = Kokkos::max(1.0e-5, pf_raw);
    const double am     = Kokkos::max(0.0, am_raw);

    double dB = 0.0;
    out.B     = planck_radiance_poly(sp, Tk, dB);
    out.dB_dT = dB * dTe_dT;

    const double pb     = pfk * Kokkos::sqrt(260.0 / Tk);
    const double dpb_dT = -0.5 * pb / Tk;
    const double u_h2o  = qvk * am;

    const double den_e  = eps_v + qvk;
    const double e_v    = (qvk / den_e) * pfk;
    const double dev_dq = (eps_v / (den_e * den_e)) * pfk;
    const double xc_raw = 1800.0 * (1.0 / Tk - 1.0 / 296.0);
    const double xc     = Kokkos::max(-3.0, Kokkos::min(3.0, xc_raw));
    const double tc     = Kokkos::exp(xc);
    const double dtc_dT = (xc_raw > -3.0 && xc_raw < 3.0) ? (-1800.0 / (Tk * Tk) * tc) : 0.0;

    const double u_cont  = u_h2o * e_v * tc;
    const double duc_dT  = u_h2o * e_v * dtc_dT;
    const double duc_dqv = am * tc * (e_v + qvk * dev_dq);

    const double kh = sp.k_h2o[g];
    const double ka = sp.k_air[g];
    const double kc = sp.k_cont;

    const double tau_gas     = kh * u_h2o * pb + kc * u_cont + ka * am * pb;
    const double dtaug_dT    = ((kh * u_h2o + ka * am) * dpb_dT + kc * duc_dT) * dTe_dT;
    const double dtaug_dqv   = (kh * am * pb + kc * duc_dqv) * dqv_a;

    const double tau_liq = sp.k_liq * qck * am;
    const double tau_ice = sp.k_ice * qik * am;
    const double tau_rn  = sp.k_rain * qrk * am;
    const double tau_lin = tau_liq + tau_ice + tau_rn;

    const double den_c   = tau_lin + sp.tau_c_scale;
    const double chi     = kCloudInhomMin + (1.0 - kCloudInhomMin) * (tau_lin / den_c);
    const double dchi_dL = (1.0 - kCloudInhomMin) * (sp.tau_c_scale / (den_c * den_c));
    const double dcld_dL = chi + tau_lin * dchi_dL;

    const double s_lin   = sp.ssa_liq * tau_liq + sp.ssa_ice * tau_ice + sp.ssa_rain * tau_rn;
    const double tau_cld = chi * tau_lin;
    const double sca_raw = chi * s_lin;

    const double tau_raw = sec_th * (tau_gas + tau_cld);
    const double tau     = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
    const double act_tau = (tau_raw > 0.0 && tau_raw < 40.0) ? 1.0 : 0.0;

    const double den_w   = tau_raw + 1.0e-12;
    const double inv_dw  = 1.0 / den_w;
    const double omega   = (sec_th * sca_raw) * inv_dw;

    const double dt_raw_dT  = sec_th * dtaug_dT;
    const double dt_raw_dqv = sec_th * dtaug_dqv;
    const double dt_raw_dqc = sec_th * dcld_dL * (sp.k_liq * am) * dqc_a;
    const double dt_raw_dqi = sec_th * dcld_dL * (sp.k_ice * am) * dqi_a;
    const double dt_raw_dqr = sec_th * dcld_dL * (sp.k_rain * am) * dqr_a;

    const double ds_raw_dqc = sec_th * (dchi_dL * s_lin + chi * sp.ssa_liq) * (sp.k_liq * am) * dqc_a;
    const double ds_raw_dqi = sec_th * (dchi_dL * s_lin + chi * sp.ssa_ice) * (sp.k_ice * am) * dqi_a;
    const double ds_raw_dqr = sec_th * (dchi_dL * s_lin + chi * sp.ssa_rain) * (sp.k_rain * am) * dqr_a;

    out.tr         = Kokkos::exp(-tau);
    out.omega      = omega;
    out.em         = (1.0 - omega) * (1.0 - out.tr);

    out.dtau_dT    = act_tau * dt_raw_dT;
    out.dtau_dqv   = act_tau * dt_raw_dqv;
    out.dtau_dqc   = act_tau * dt_raw_dqc;
    out.dtau_dqi   = act_tau * dt_raw_dqi;
    out.dtau_dqr   = act_tau * dt_raw_dqr;

    out.domega_dT  = (-omega * dt_raw_dT) * inv_dw;
    out.domega_dqv = (-omega * dt_raw_dqv) * inv_dw;
    out.domega_dqc = (ds_raw_dqc - omega * dt_raw_dqc) * inv_dw;
    out.domega_dqi = (ds_raw_dqi - omega * dt_raw_dqi) * inv_dw;
    out.domega_dqr = (ds_raw_dqr - omega * dt_raw_dqr) * inv_dw;
}

// Backward-compatible 4-field derivative helper (qr = 0)
ECHO_INLINE void eval_layer_optics_deriv(const ChannelSpec& sp, int g, double sec_th,
                                         double T_raw, double qv_raw, double qc_raw, double qi_raw,
                                         double pf_raw, double am_raw,
                                         LayerOpticsDeriv& out) {
    eval_layer_optics_allsky_deriv(sp, g, sec_th, T_raw, qv_raw, qc_raw, qi_raw, 0.0,
                                   pf_raw, am_raw, out);
}

// =============================================================================
// Zero-Stack All-Sky Streaming Forward & Reverse-Mode AD (5-field: T, qv, qc, qi, qr)
// =============================================================================

template <typename FetcherAllSky>
ECHO_INLINE double eval_column_bt_allsky_stream(int ch,
                                                int nz,
                                                const FetcherAllSky& fetch,
                                                double T_skin,
                                                double em_sfc,
                                                double zenith_deg) {
    if (nz <= 0) return 250.0;
    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));
    const double ts      = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    double dBs_unused    = 0.0;
    const double B_sfc   = planck_radiance_poly(sp, ts, dBs_unused);

    double rad_toa = 0.0;
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            rad_dn = trk * rad_dn + emk * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            rad_up = trk * rad_up + emk * Bk;
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_unused = 0.0;
    return inv_planck_bt_poly(sp, rad_toa, dTB_unused);
}

template <typename FetcherAllSky, typename BufAcc, typename JacWriterAllSky>
ECHO_INLINE double eval_column_bt_and_jacobian_allsky_stream(int ch,
                                                             int nz,
                                                             const FetcherAllSky& fetch,
                                                             double T_skin,
                                                             double em_sfc,
                                                             double zenith_deg,
                                                             const BufAcc& buf,
                                                             const JacWriterAllSky& jac_out,
                                                             double& dT_skin_out) {
    dT_skin_out = 0.0;
    if (nz <= 0) return 250.0;
    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));
    const double ts      = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    const double dts_ds  = (T_skin > 170.0 && T_skin < 360.0) ? 1.0 : 0.0;
    double dBs_dTs       = 0.0;
    const double B_sfc   = planck_radiance_poly(sp, ts, dBs_dTs);

    // Pass 1: exact TOA radiance & inverse-Planck derivative (0 scratch needed)
    double rad_toa = 0.0;
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            rad_dn = trk * rad_dn + emk * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            rad_up = trk * rad_up + emk * Bk;
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_dI = 0.0;
    const double bt = inv_planck_bt_poly(sp, rad_toa, dTB_dI);

    // Pass 2: exact reverse-mode AD one g-point at a time (only 1D dn & up radiance buffers!)
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            buf.set_dn(k, rad_dn);
            rad_dn = trk * rad_dn + emk * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Bk = 0.0, trk = 0.0, emk = 0.0;
            eval_layer_optics_allsky(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Bk, trk, emk);
            buf.set_up(k, rad_up);
            rad_up = trk * rad_up + emk * Bk;
        }

        // Reverse bottom-up pass (nz-1 down to 0)
        // Forward step: rad_out = tr * rad_in + (1 - omega) * (1 - tr) * B
        double adj_up = sp.gw[g] * dTB_dI;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_allsky_deriv(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, ld);
            const double adj_B     = ld.em * adj_up;
            const double adj_tr    = (buf.get_up(k) - (1.0 - ld.omega) * ld.B) * adj_up;
            const double adj_tau   = -ld.tr * adj_tr;
            const double adj_omega = -(1.0 - ld.tr) * ld.B * adj_up;
            jac_out.add(k,
                        ld.dB_dT * adj_B + ld.dtau_dT * adj_tau + ld.domega_dT * adj_omega,
                        ld.dtau_dqv * adj_tau + ld.domega_dqv * adj_omega,
                        ld.dtau_dqc * adj_tau + ld.domega_dqc * adj_omega,
                        ld.dtau_dqi * adj_tau + ld.domega_dqi * adj_omega,
                        ld.dtau_dqr * adj_tau + ld.domega_dqr * adj_omega);
            adj_up = ld.tr * adj_up;
        }

        // Reverse surface emission + reflection
        dT_skin_out += em * dBs_dTs * dts_ds * adj_up;
        double adj_dn = (1.0 - em) * adj_up;

        // Reverse top-down pass (0 up to nz-1)
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_allsky_deriv(sp, g, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, ld);
            const double adj_B     = ld.em * adj_dn;
            const double adj_tr    = (buf.get_dn(k) - (1.0 - ld.omega) * ld.B) * adj_dn;
            const double adj_tau   = -ld.tr * adj_tr;
            const double adj_omega = -(1.0 - ld.tr) * ld.B * adj_dn;
            jac_out.add(k,
                        ld.dB_dT * adj_B + ld.dtau_dT * adj_tau + ld.domega_dT * adj_omega,
                        ld.dtau_dqv * adj_tau + ld.domega_dqv * adj_omega,
                        ld.dtau_dqc * adj_tau + ld.domega_dqc * adj_omega,
                        ld.dtau_dqi * adj_tau + ld.domega_dqi * adj_omega,
                        ld.dtau_dqr * adj_tau + ld.domega_dqr * adj_omega);
            adj_dn = ld.tr * adj_dn;
        }
    }

    return bt;
}

// =============================================================================
// Backward-Compatible 4-Field Streaming Adapters (qr = 0, 0 B stack arrays)
// =============================================================================

template <typename Fetcher4>
struct ZeroRainFetcherAdapter {
    const Fetcher4& inner;
    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        inner(k, Tk, qvk, qck, qik, pfk, amk);
        qrk = 0.0;
    }
};

template <typename JacWriter4>
struct DropRainJacAdapter {
    const JacWriter4& inner;
    ECHO_INLINE void add(int k, double dT, double dqv, double dqc, double dqi, double /*dqr*/) const {
        inner.add(k, dT, dqv, dqc, dqi);
    }
};

// Zero-array streaming forward all-sky BT H_BT(x) [K] (0 B per-level stack arrays!)
template <typename Fetcher>
ECHO_INLINE double eval_column_bt_stream(int ch,
                                         int nz,
                                         const Fetcher& fetch,
                                         double T_skin,
                                         double em_sfc,
                                         double zenith_deg) {
    const ZeroRainFetcherAdapter<Fetcher> adapter{fetch};
    return eval_column_bt_allsky_stream(ch, nz, adapter, T_skin, em_sfc, zenith_deg);
}

// Zero-array streaming forward BT + exact reverse-mode AD Jacobian (0 B per-level stack arrays!)
template <typename Fetcher, typename BufAcc, typename JacWriter>
ECHO_INLINE double eval_column_bt_and_jacobian_stream(int ch,
                                                      int nz,
                                                      const Fetcher& fetch,
                                                      double T_skin,
                                                      double em_sfc,
                                                      double zenith_deg,
                                                      const BufAcc& buf,
                                                      const JacWriter& jac_out,
                                                      double& dT_skin_out) {
    const ZeroRainFetcherAdapter<Fetcher> f_adapter{fetch};
    const DropRainJacAdapter<JacWriter> j_adapter{jac_out};
    return eval_column_bt_and_jacobian_allsky_stream(
        ch, nz, f_adapter, T_skin, em_sfc, zenith_deg, buf, j_adapter, dT_skin_out);
}

// =============================================================================
// Pointer-Backed Standalone/Host Column Wrappers (4-field & 5-field All-Sky)
// =============================================================================

// Column Jacobian outputs (dBT / d(T_k, qv_k, qc_k, qi_k, T_skin)) for standalone/host calls
struct ColumnJacobian {
    double dT[kMaxLevels];
    double dqv[kMaxLevels];
    double dqc[kMaxLevels];
    double dqi[kMaxLevels];
    double dT_skin;
};

// All-sky Column Jacobian including rain hydrometeor (dBT / d(T_k, qv_k, qc_k, qi_k, qr_k, T_skin))
struct AllSkyColumnJacobian {
    double dT[kMaxLevels];
    double dqv[kMaxLevels];
    double dqc[kMaxLevels];
    double dqi[kMaxLevels];
    double dqr[kMaxLevels];
    double dT_skin;
};

struct PtrColumnFetcher {
    const double* T_col;
    const double* qv_col;
    const double* qc_col;
    const double* qi_col;
    const double* pf_col;
    const double* air_m_col;

    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& pfk, double& amk) const {
        Tk  = T_col[k];
        qvk = qv_col[k];
        qck = qc_col[k];
        qik = qi_col[k];
        pfk = pf_col[k];
        amk = air_m_col[k];
    }
};

struct PtrAllSkyColumnFetcher {
    const double* T_col;
    const double* qv_col;
    const double* qc_col;
    const double* qi_col;
    const double* qr_col;
    const double* pf_col;
    const double* air_m_col;

    ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                double& qik, double& qrk, double& pfk, double& amk) const {
        Tk  = T_col[k];
        qvk = qv_col[k];
        qck = qc_col[k];
        qik = qi_col[k];
        qrk = (qr_col != nullptr) ? qr_col[k] : 0.0;
        pfk = pf_col[k];
        amk = air_m_col[k];
    }
};

struct PtrRadBuf {
    double* dn;
    double* up;
    ECHO_INLINE void   set_dn(int k, double v) const { dn[k] = v; }
    ECHO_INLINE void   set_up(int k, double v) const { up[k] = v; }
    ECHO_INLINE double get_dn(int k) const { return dn[k]; }
    ECHO_INLINE double get_up(int k) const { return up[k]; }
};

struct ColumnJacobianWriter {
    ColumnJacobian* jac;
    ECHO_INLINE void add(int k, double dT, double dqv, double dqc, double dqi) const {
        jac->dT[k]  += dT;
        jac->dqv[k] += dqv;
        jac->dqc[k] += dqc;
        jac->dqi[k] += dqi;
    }
};

struct AllSkyColumnJacobianWriter {
    AllSkyColumnJacobian* jac;
    ECHO_INLINE void add(int k, double dT, double dqv, double dqc, double dqi, double dqr) const {
        jac->dT[k]  += dT;
        jac->dqv[k] += dqv;
        jac->dqc[k] += dqc;
        jac->dqi[k] += dqi;
        jac->dqr[k] += dqr;
    }
};

// Forward all-sky brightness temperature H_BT(x) [K] for a pointer-backed column (0..nz-1)
ECHO_INLINE double eval_column_bt(int ch,
                                  int nz,
                                  const double* T_col,
                                  const double* qv_col,
                                  const double* qc_col,
                                  const double* qi_col,
                                  const double* pf_col,
                                  const double* air_m_col,
                                  double T_skin,
                                  double em_sfc,
                                  double zenith_deg) {
    if (nz <= 0 || nz > kMaxLevels) return 250.0;
    const PtrColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, pf_col, air_m_col};
    return eval_column_bt_stream(ch, nz, fetch, T_skin, em_sfc, zenith_deg);
}

// Forward all-sky brightness temperature including rain hydrometeor (qr_col may be nullptr)
ECHO_INLINE double eval_column_bt_allsky(int ch,
                                         int nz,
                                         const double* T_col,
                                         const double* qv_col,
                                         const double* qc_col,
                                         const double* qi_col,
                                         const double* qr_col,
                                         const double* pf_col,
                                         const double* air_m_col,
                                         double T_skin,
                                         double em_sfc,
                                         double zenith_deg) {
    if (nz <= 0 || nz > kMaxLevels) return 250.0;
    const PtrAllSkyColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, qr_col, pf_col, air_m_col};
    return eval_column_bt_allsky_stream(ch, nz, fetch, T_skin, em_sfc, zenith_deg);
}

// Forward all-sky brightness temperature H_BT(x) [K] AND exact analytical Jacobian
// dH_BT / d(T_k, qv_k, qc_k, qi_k, T_skin) via exact reverse-mode AD of eval_column_bt.
// (Host/standalone convenience wrapper; device kernels should use `eval_column_bt_and_jacobian_stream`.)
inline double eval_column_bt_and_jacobian(int ch,
                                          int nz,
                                          const double* T_col,
                                          const double* qv_col,
                                          const double* qc_col,
                                          const double* qi_col,
                                          const double* pf_col,
                                          const double* air_m_col,
                                          double T_skin,
                                          double em_sfc,
                                          double zenith_deg,
                                          ColumnJacobian& jac) {
    jac.dT_skin = 0.0;
    if (nz <= 0 || nz > kMaxLevels) return 250.0;
    for (int k = 0; k < nz; ++k) {
        jac.dT[k]  = 0.0;
        jac.dqv[k] = 0.0;
        jac.dqc[k] = 0.0;
        jac.dqi[k] = 0.0;
    }
    double buf_dn[kMaxLevels];
    double buf_up[kMaxLevels];
    const PtrColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, pf_col, air_m_col};
    const PtrRadBuf buf{buf_dn, buf_up};
    const ColumnJacobianWriter writer{&jac};
    return eval_column_bt_and_jacobian_stream(
        ch, nz, fetch, T_skin, em_sfc, zenith_deg, buf, writer, jac.dT_skin);
}

// Host/standalone convenience wrapper for full 5-hydrometeor all-sky Jacobian (incl. qr)
inline double eval_column_bt_and_jacobian_allsky(int ch,
                                                 int nz,
                                                 const double* T_col,
                                                 const double* qv_col,
                                                 const double* qc_col,
                                                 const double* qi_col,
                                                 const double* qr_col,
                                                 const double* pf_col,
                                                 const double* air_m_col,
                                                 double T_skin,
                                                 double em_sfc,
                                                 double zenith_deg,
                                                 AllSkyColumnJacobian& jac) {
    jac.dT_skin = 0.0;
    if (nz <= 0 || nz > kMaxLevels) return 250.0;
    for (int k = 0; k < nz; ++k) {
        jac.dT[k]  = 0.0;
        jac.dqv[k] = 0.0;
        jac.dqc[k] = 0.0;
        jac.dqi[k] = 0.0;
        jac.dqr[k] = 0.0;
    }
    double buf_dn[kMaxLevels];
    double buf_up[kMaxLevels];
    const PtrAllSkyColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, qr_col, pf_col, air_m_col};
    const PtrRadBuf buf{buf_dn, buf_up};
    const AllSkyColumnJacobianWriter writer{&jac};
    return eval_column_bt_and_jacobian_allsky_stream(
        ch, nz, fetch, T_skin, em_sfc, zenith_deg, buf, writer, jac.dT_skin);
}

// Tangent-linear perturbation dBT = H_BT_TLM(dT, dqv, dqc, dqi, dT_skin)
ECHO_INLINE double eval_column_tlm(int nz,
                                   const ColumnJacobian& jac,
                                   const double* dT,
                                   const double* dqv,
                                   const double* dqc,
                                   const double* dqi,
                                   double dT_skin) {
    double dbt = jac.dT_skin * dT_skin;
    for (int k = 0; k < nz; ++k) {
        dbt += jac.dT[k] * dT[k] + jac.dqv[k] * dqv[k] +
               jac.dqc[k] * dqc[k] + jac.dqi[k] * dqi[k];
    }
    return dbt;
}

// All-sky tangent-linear perturbation including rain hydrometeor dqr
ECHO_INLINE double eval_column_tlm_allsky(int nz,
                                          const AllSkyColumnJacobian& jac,
                                          const double* dT,
                                          const double* dqv,
                                          const double* dqc,
                                          const double* dqi,
                                          const double* dqr,
                                          double dT_skin) {
    double dbt = jac.dT_skin * dT_skin;
    for (int k = 0; k < nz; ++k) {
        dbt += jac.dT[k] * dT[k] + jac.dqv[k] * dqv[k] +
               jac.dqc[k] * dqc[k] + jac.dqi[k] * dqi[k] +
               ((dqr != nullptr) ? (jac.dqr[k] * dqr[k]) : 0.0);
    }
    return dbt;
}

// Exact discrete adjoint scatter: (adj_T, adj_qv, adj_qc, adj_qi, adj_T_skin) += H_BT^T * y_adj
ECHO_INLINE void eval_column_adj(int nz,
                                 const ColumnJacobian& jac,
                                 double y_adj,
                                 double* adj_T,
                                 double* adj_qv,
                                 double* adj_qc,
                                 double* adj_qi,
                                 double& adj_T_skin) {
    adj_T_skin += jac.dT_skin * y_adj;
    for (int k = 0; k < nz; ++k) {
        adj_T[k]  += jac.dT[k] * y_adj;
        adj_qv[k] += jac.dqv[k] * y_adj;
        adj_qc[k] += jac.dqc[k] * y_adj;
        adj_qi[k] += jac.dqi[k] * y_adj;
    }
}

// Exact all-sky discrete adjoint scatter including rain hydrometeor adj_qr
ECHO_INLINE void eval_column_adj_allsky(int nz,
                                        const AllSkyColumnJacobian& jac,
                                        double y_adj,
                                        double* adj_T,
                                        double* adj_qv,
                                        double* adj_qc,
                                        double* adj_qi,
                                        double* adj_qr,
                                        double& adj_T_skin) {
    adj_T_skin += jac.dT_skin * y_adj;
    for (int k = 0; k < nz; ++k) {
        adj_T[k]  += jac.dT[k] * y_adj;
        adj_qv[k] += jac.dqv[k] * y_adj;
        adj_qc[k] += jac.dqc[k] * y_adj;
        adj_qi[k] += jac.dqi[k] * y_adj;
        if (adj_qr != nullptr) adj_qr[k] += jac.dqr[k] * y_adj;
    }
}

}  // namespace echo::abi
