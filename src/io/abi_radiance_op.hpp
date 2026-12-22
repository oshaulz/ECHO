#pragma once

#include "core/types.hpp"

#include <Kokkos_Core.hpp>

namespace echo::abi {

// =============================================================================
// Native GPU Correlated-k GOES-16/18 ABI All-Sky Radiance Forward + TLM/Adjoint
//   Zero RTTOV / CRTM dependencies; shares ECHO's correlated-k LW gas optics
//   (pressure-broadened H2O absorption + H2O self-continuum + dry-air CO2/CH4
//    + liquid/ice cloud LW absorption + monochromatic Planck + 2-stream RT).
//
// Supported GOES-16/18 ABI Channels:
//   0: Band 8  (WV 6.19 um, nu = 1615.51 cm^-1) - upper-tropospheric water vapor
//   1: Band 9  (WV 6.95 um, nu = 1438.85 cm^-1) - mid-tropospheric water vapor
//   2: Band 10 (WV 7.34 um, nu = 1362.40 cm^-1) - lower-mid tropospheric water vapor
//   3: Band 13 (IR 10.35 um, nu = 966.18 cm^-1) - clean IR window / cloud top / T_skin
//
// CUDA/SM90 Stack Hygiene:
//   `eval_column_bt_stream` and `eval_column_bt_and_jacobian_stream` use ZERO
//   per-level stack arrays (`0 B` local-memory spill!), streaming layers via
//   lightweight `ECHO_INLINE` functors and caller-supplied scratch views.
// =============================================================================

constexpr int kNumChannels = 4;
constexpr int kMaxLevels   = 128;

// Radiative constants for monochromatic Planck function B_nu(T) [mW m^-2 sr^-1 cm]
//   B_nu(T) = (c1 * nu^3) / (exp(c2 * nu / T) - 1)
//   c1 = 2 h c^2 * 1e11 [mW m^-2 sr^-1 cm^4],  c2 = h c / k_B * 100 [cm K]
constexpr double kPlanckC1 = 1.191042972e-5;
constexpr double kPlanckC2 = 1.438776877;

struct ChannelSpec {
    double nu_cm1;       // Central wavenumber [cm^-1]
    double gw[2];        // Correlated-k quadrature weights (sum = 1.0)
    double k_h2o[2];     // H2O line absorption coeffs [m^2 kg^-1]
    double k_air[2];     // Well-mixed gas (CO2/CH4/N2O) absorption coeffs [m^2 kg^-1]
    double k_cont;       // H2O self-continuum absorption coeff [m^2 kg^-1]
    double k_liq;        // Liquid cloud LW mass absorption coeff [m^2 kg^-1]
    double k_ice;        // Ice cloud LW mass absorption coeff [m^2 kg^-1]
};

ECHO_INLINE ChannelSpec get_channel_spec(int ch) {
    // Channel parameters aligned with ECHO radiation_column.hpp LW correlated-k optics
    // and GOES-16/18 ABI Band 8, 9, 10, 13 spectral response weighting functions.
    if (ch == 0) {
        // ABI Band 8: 6.19 um upper-tropospheric WV (peaks ~300-400 hPa)
        return ChannelSpec{
            1615.51,
            {0.60, 0.40},
            {1.80, 18.00},
            {1.0e-6, 5.0e-6},
            0.04,
            135.0,
            58.0};
    }
    if (ch == 1) {
        // ABI Band 9: 6.95 um mid-tropospheric WV (peaks ~450-550 hPa)
        return ChannelSpec{
            1438.85,
            {0.60, 0.40},
            {0.45, 4.50},
            {1.0e-6, 5.0e-6},
            0.08,
            132.0,
            56.0};
    }
    if (ch == 2) {
        // ABI Band 10: 7.34 um lower-mid tropospheric WV (peaks ~600-750 hPa)
        return ChannelSpec{
            1362.40,
            {0.60, 0.40},
            {0.12, 1.20},
            {1.2e-6, 6.0e-6},
            0.14,
            130.0,
            55.0};
    }
    // ABI Band 13: 10.35 um clean IR window (surface + all-sky cloud top)
    return ChannelSpec{
        966.18,
        {0.60, 0.40},
        {0.0012, 0.012},
        {1.0e-6, 6.0e-6},
        0.76,
        125.0,
        52.0};
}

// Monochromatic Planck radiance B_nu(T) and exact derivative dB_nu/dT
ECHO_INLINE double planck_radiance(double nu, double T, double& dB_dT) {
    const double nu3 = nu * nu * nu;
    const double c1n3 = kPlanckC1 * nu3;
    const double c2n  = kPlanckC2 * nu;
    const double x    = c2n / T;
    const double ex   = Kokkos::exp(x);
    const double den  = ex - 1.0;
    const double B    = c1n3 / den;
    dB_dT = B * (x / T) * (ex / den);
    return B;
}

// Exact inverse Planck brightness temperature T_B(I) and derivative dT_B/dI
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

// Convert zenith angle [deg] to slant-path secant factor sec(theta) in [1.0, 2.9238]
ECHO_INLINE double zenith_deg_to_secant(double zenith_deg) {
    const double deg_clamped = Kokkos::max(0.0, Kokkos::min(70.0, zenith_deg));
    const double rad = deg_clamped * (3.14159265358979323846 / 180.0);
    return 1.0 / Kokkos::max(0.342, Kokkos::cos(rad));
}

// Register-only single-layer optics (forward only, 0 array storage)
ECHO_INLINE void eval_layer_optics(const ChannelSpec& sp, int g, double sec_th,
                                   double T_raw, double qv_raw, double qc_raw, double qi_raw,
                                   double pf_raw, double am_raw,
                                   double& B_out, double& tr_out) {
    const double eps_v = double(phys::eps_v);
    const double Tk    = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
    const double qvk   = Kokkos::max(0.0, qv_raw);
    const double qck   = Kokkos::max(0.0, qc_raw);
    const double qik   = Kokkos::max(0.0, qi_raw);
    const double pfk   = Kokkos::max(1.0e-5, pf_raw);
    const double am    = Kokkos::max(0.0, am_raw);

    double dB_unused = 0.0;
    B_out = planck_radiance(sp.nu_cm1, Tk, dB_unused);

    const double spf     = Kokkos::sqrt(pfk);
    const double p_broad = spf * Kokkos::sqrt(spf) * Kokkos::sqrt(260.0 / Tk);
    const double u_h2o   = qvk * am;
    const double e_v     = (qvk / (eps_v + qvk)) * pfk;
    const double xc      = Kokkos::max(-3.0, Kokkos::min(3.0, 1800.0 * (1.0 / Tk - 1.0 / 296.0)));
    const double u_cont  = u_h2o * e_v * Kokkos::exp(xc);
    const double tau_cld = (sp.k_liq * qck + sp.k_ice * qik) * am;

    const double tau_raw = sec_th * (sp.k_h2o[g] * u_h2o * p_broad +
                                     sp.k_cont * u_cont +
                                     sp.k_air[g] * am * p_broad +
                                     tau_cld);
    const double tau = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
    tr_out = Kokkos::exp(-tau);
}

// Register-only single-layer optics + exact analytical scalar derivatives (0 array storage)
struct LayerOpticsDeriv {
    double B;
    double dB_dT;
    double tr;
    double dtau_dT;
    double dtau_dqv;
    double dtau_dqc;
    double dtau_dqi;
};

ECHO_INLINE void eval_layer_optics_deriv(const ChannelSpec& sp, int g, double sec_th,
                                         double T_raw, double qv_raw, double qc_raw, double qi_raw,
                                         double pf_raw, double am_raw,
                                         LayerOpticsDeriv& out) {
    const double eps_v  = double(phys::eps_v);
    const double Tk     = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
    const double dTe_dT = (T_raw > 160.0 && T_raw < 350.0) ? 1.0 : 0.0;
    const double qvk    = Kokkos::max(0.0, qv_raw);
    const double qck    = Kokkos::max(0.0, qc_raw);
    const double qik    = Kokkos::max(0.0, qi_raw);
    const double dqv_a  = (qv_raw > 0.0) ? 1.0 : 0.0;
    const double dqc_a  = (qc_raw > 0.0) ? 1.0 : 0.0;
    const double dqi_a  = (qi_raw > 0.0) ? 1.0 : 0.0;
    const double pfk    = Kokkos::max(1.0e-5, pf_raw);
    const double am     = Kokkos::max(0.0, am_raw);

    double dB = 0.0;
    out.B     = planck_radiance(sp.nu_cm1, Tk, dB);
    out.dB_dT = dB * dTe_dT;

    const double spf    = Kokkos::sqrt(pfk);
    const double pb     = spf * Kokkos::sqrt(spf) * Kokkos::sqrt(260.0 / Tk);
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
    const double tau_cld = (sp.k_liq * qck + sp.k_ice * qik) * am;

    const double kh = sp.k_h2o[g];
    const double ka = sp.k_air[g];
    const double kc = sp.k_cont;

    const double tau_raw = sec_th * (kh * u_h2o * pb + kc * u_cont + ka * am * pb + tau_cld);
    const double tau     = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
    const double tau_act = (tau_raw > 0.0 && tau_raw < 40.0) ? sec_th : 0.0;

    out.tr       = Kokkos::exp(-tau);
    out.dtau_dT  = (((kh * u_h2o + ka * am) * dpb_dT + kc * duc_dT) * tau_act) * dTe_dT;
    out.dtau_dqv = ((kh * am * pb + kc * duc_dqv) * tau_act) * dqv_a;
    out.dtau_dqc = (sp.k_liq * am * tau_act) * dqc_a;
    out.dtau_dqi = (sp.k_ice * am * tau_act) * dqi_a;
}

// Zero-array streaming forward all-sky BT H_BT(x) [K] (0 B per-level stack arrays!)
template <typename Fetcher>
ECHO_INLINE double eval_column_bt_stream(int ch,
                                         int nz,
                                         const Fetcher& fetch,
                                         double T_skin,
                                         double em_sfc,
                                         double zenith_deg) {
    if (nz <= 0) return 250.0;
    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));
    const double ts      = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    double dBs_unused    = 0.0;
    const double B_sfc   = planck_radiance(sp.nu_cm1, ts, dBs_unused);

    double rad_toa = 0.0;
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            rad_dn = trk * rad_dn + (1.0 - trk) * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            rad_up = trk * rad_up + (1.0 - trk) * Bk;
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_unused = 0.0;
    return inv_planck_bt(sp.nu_cm1, rad_toa, dTB_unused);
}

// Zero-array streaming forward BT + exact reverse-mode AD Jacobian (0 B per-level stack arrays!)
// Processes g = 0, 1 sequentially using caller-provided 1D dn/up radiance scratch (`buf`)
// and accumulates exact (dT, dqv, dqc, dqi) into `jac_out` (must be zero-initialized by caller).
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
    dT_skin_out = 0.0;
    if (nz <= 0) return 250.0;
    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));
    const double ts      = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    const double dts_ds  = (T_skin > 170.0 && T_skin < 360.0) ? 1.0 : 0.0;
    double dBs_dTs       = 0.0;
    const double B_sfc   = planck_radiance(sp.nu_cm1, ts, dBs_dTs);

    // Pass 1: exact TOA radiance & inverse-Planck derivative (0 scratch needed)
    double rad_toa = 0.0;
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            rad_dn = trk * rad_dn + (1.0 - trk) * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            rad_up = trk * rad_up + (1.0 - trk) * Bk;
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_dI = 0.0;
    const double bt = inv_planck_bt(sp.nu_cm1, rad_toa, dTB_dI);

    // Pass 2: exact reverse-mode AD one g-point at a time (only 1D dn & up radiance buffers!)
    for (int g = 0; g < 2; ++g) {
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            buf.set_dn(k, rad_dn);
            rad_dn = trk * rad_dn + (1.0 - trk) * Bk;
        }
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            double Bk = 0.0, trk = 0.0;
            eval_layer_optics(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, Bk, trk);
            buf.set_up(k, rad_up);
            rad_up = trk * rad_up + (1.0 - trk) * Bk;
        }

        // Reverse bottom-up pass (nz-1 down to 0)
        double adj_up = sp.gw[g] * dTB_dI;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_deriv(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, ld);
            const double adj_B   = (1.0 - ld.tr) * adj_up;
            const double adj_tr  = (buf.get_up(k) - ld.B) * adj_up;
            const double adj_tau = -ld.tr * adj_tr;
            jac_out.add(k,
                        ld.dB_dT * adj_B + ld.dtau_dT * adj_tau,
                        ld.dtau_dqv * adj_tau,
                        ld.dtau_dqc * adj_tau,
                        ld.dtau_dqi * adj_tau);
            adj_up = ld.tr * adj_up;
        }

        // Reverse surface emission + reflection
        dT_skin_out += em * dBs_dTs * dts_ds * adj_up;
        double adj_dn = (1.0 - em) * adj_up;

        // Reverse top-down pass (0 up to nz-1)
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_deriv(sp, g, sec_th, Tk, qvk, qck, qik, pfk, amk, ld);
            const double adj_B   = (1.0 - ld.tr) * adj_dn;
            const double adj_tr  = (buf.get_dn(k) - ld.B) * adj_dn;
            const double adj_tau = -ld.tr * adj_tr;
            jac_out.add(k,
                        ld.dB_dT * adj_B + ld.dtau_dT * adj_tau,
                        ld.dtau_dqv * adj_tau,
                        ld.dtau_dqc * adj_tau,
                        ld.dtau_dqi * adj_tau);
            adj_dn = ld.tr * adj_dn;
        }
    }

    return bt;
}

// Column Jacobian outputs (dBT / d(T_k, qv_k, qc_k, qi_k, T_skin)) for standalone/host calls
struct ColumnJacobian {
    double dT[kMaxLevels];
    double dqv[kMaxLevels];
    double dqc[kMaxLevels];
    double dqi[kMaxLevels];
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

// Forward all-sky brightness temperature H_BT(x) [K] AND exact analytical Jacobian
// dH_BT / d(T_k, qv_k, qc_k, qi_k, T_skin) via exact reverse-mode AD of eval_column_bt.
ECHO_INLINE double eval_column_bt_and_jacobian(int ch,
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

}  // namespace echo::abi
