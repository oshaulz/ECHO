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

// Column Jacobian outputs (dBT / d(T_k, qv_k, qc_k, qi_k, T_skin))
struct ColumnJacobian {
    double dT[kMaxLevels];
    double dqv[kMaxLevels];
    double dqc[kMaxLevels];
    double dqi[kMaxLevels];
    double dT_skin;
};

// Forward all-sky brightness temperature H_BT(x) [K] for a single column (0..nz-1)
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
    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double eps_v   = double(phys::eps_v);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));

    double B_lay[kMaxLevels];
    double p_broad[kMaxLevels];
    double u_h2o[kMaxLevels];
    double u_cont[kMaxLevels];
    double tau_cld[kMaxLevels];

    for (int k = 0; k < nz; ++k) {
        const double Tk   = Kokkos::max(160.0, Kokkos::min(350.0, T_col[k]));
        const double qvk  = Kokkos::max(0.0, qv_col[k]);
        const double qck  = Kokkos::max(0.0, qc_col[k]);
        const double qik  = Kokkos::max(0.0, qi_col[k]);
        const double pfk  = Kokkos::max(1.0e-5, pf_col[k]);
        const double am   = Kokkos::max(0.0, air_m_col[k]);

        double dB_unused = 0.0;
        B_lay[k] = planck_radiance(sp.nu_cm1, Tk, dB_unused);

        const double spf = Kokkos::sqrt(pfk);
        p_broad[k] = spf * Kokkos::sqrt(spf) * Kokkos::sqrt(260.0 / Tk);
        u_h2o[k]   = qvk * am;

        const double e_v = (qvk / (eps_v + qvk)) * pfk;
        const double xc  = Kokkos::max(-3.0, Kokkos::min(3.0, 1800.0 * (1.0 / Tk - 1.0 / 296.0)));
        u_cont[k]        = u_h2o[k] * e_v * Kokkos::exp(xc);
        tau_cld[k]       = (sp.k_liq * qck + sp.k_ice * qik) * am;
    }

    const double ts = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    double dBs_unused = 0.0;
    const double B_sfc = planck_radiance(sp.nu_cm1, ts, dBs_unused);

    double rad_toa = 0.0;
    double tr_lay[kMaxLevels];

    for (int g = 0; g < 2; ++g) {
        const double kh = sp.k_h2o[g];
        const double ka = sp.k_air[g];
        const double kc = sp.k_cont;

        // Top-down pass for reflected downwelling radiance at surface
        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            const double am = Kokkos::max(0.0, air_m_col[k]);
            const double tau_raw = sec_th * (kh * u_h2o[k] * p_broad[k] +
                                             kc * u_cont[k] +
                                             ka * am * p_broad[k] +
                                             tau_cld[k]);
            const double tau = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
            const double tr  = Kokkos::exp(-tau);
            tr_lay[k] = tr;
            rad_dn = tr * rad_dn + (1.0 - tr) * B_lay[k];
        }

        // Surface emission + reflection, followed by bottom-up TOA pass
        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            const double tr = tr_lay[k];
            rad_up = tr * rad_up + (1.0 - tr) * B_lay[k];
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_unused = 0.0;
    return inv_planck_bt(sp.nu_cm1, rad_toa, dTB_unused);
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

    const ChannelSpec sp = get_channel_spec(ch);
    const double sec_th  = zenith_deg_to_secant(zenith_deg);
    const double eps_v   = double(phys::eps_v);
    const double em      = Kokkos::max(0.5, Kokkos::min(1.0, em_sfc));

    double T_eff[kMaxLevels], dTe_dT[kMaxLevels];
    double dqv_act[kMaxLevels], dqc_act[kMaxLevels], dqi_act[kMaxLevels];
    double B_lay[kMaxLevels], dB_dT[kMaxLevels];
    double p_broad[kMaxLevels], dpb_dT[kMaxLevels];
    double u_h2o[kMaxLevels];
    double u_cont[kMaxLevels], duc_dT[kMaxLevels], duc_dqv[kMaxLevels];
    double tau_cld[kMaxLevels];

    for (int k = 0; k < nz; ++k) {
        const double T_raw = T_col[k];
        const double Tk    = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
        T_eff[k]  = Tk;
        dTe_dT[k] = (T_raw > 160.0 && T_raw < 350.0) ? 1.0 : 0.0;

        const double qv_raw = qv_col[k];
        const double qc_raw = qc_col[k];
        const double qi_raw = qi_col[k];
        const double qvk    = Kokkos::max(0.0, qv_raw);
        const double qck    = Kokkos::max(0.0, qc_raw);
        const double qik    = Kokkos::max(0.0, qi_raw);
        dqv_act[k] = (qv_raw > 0.0) ? 1.0 : 0.0;
        dqc_act[k] = (qc_raw > 0.0) ? 1.0 : 0.0;
        dqi_act[k] = (qi_raw > 0.0) ? 1.0 : 0.0;

        const double pfk = Kokkos::max(1.0e-5, pf_col[k]);
        const double am  = Kokkos::max(0.0, air_m_col[k]);

        B_lay[k] = planck_radiance(sp.nu_cm1, Tk, dB_dT[k]);

        const double spf = Kokkos::sqrt(pfk);
        const double pb  = spf * Kokkos::sqrt(spf) * Kokkos::sqrt(260.0 / Tk);
        p_broad[k] = pb;
        dpb_dT[k]  = -0.5 * pb / Tk;
        u_h2o[k]   = qvk * am;

        const double den_e  = eps_v + qvk;
        const double e_v    = (qvk / den_e) * pfk;
        const double dev_dq = (eps_v / (den_e * den_e)) * pfk;
        const double xc_raw = 1800.0 * (1.0 / Tk - 1.0 / 296.0);
        const double xc     = Kokkos::max(-3.0, Kokkos::min(3.0, xc_raw));
        const double tc     = Kokkos::exp(xc);
        const double dtc_dT = (xc_raw > -3.0 && xc_raw < 3.0) ? (-1800.0 / (Tk * Tk) * tc) : 0.0;

        u_cont[k]  = u_h2o[k] * e_v * tc;
        duc_dT[k]  = u_h2o[k] * e_v * dtc_dT;
        duc_dqv[k] = am * tc * (e_v + qvk * dev_dq);
        tau_cld[k] = (sp.k_liq * qck + sp.k_ice * qik) * am;
    }

    const double ts     = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
    const double dts_ds = (T_skin > 170.0 && T_skin < 360.0) ? 1.0 : 0.0;
    double dBs_dTs = 0.0;
    const double B_sfc = planck_radiance(sp.nu_cm1, ts, dBs_dTs);

    double tr_g[2][kMaxLevels];
    double tau_act[2][kMaxLevels];
    double rad_dn_in[2][kMaxLevels];   // rad_dn entering top of layer k
    double rad_up_in[2][kMaxLevels];   // rad_up entering bottom of layer k

    double rad_toa = 0.0;
    for (int g = 0; g < 2; ++g) {
        const double kh = sp.k_h2o[g];
        const double ka = sp.k_air[g];
        const double kc = sp.k_cont;

        double rad_dn = 0.0;
        for (int k = nz - 1; k >= 0; --k) {
            const double am = Kokkos::max(0.0, air_m_col[k]);
            const double tau_raw = sec_th * (kh * u_h2o[k] * p_broad[k] +
                                             kc * u_cont[k] +
                                             ka * am * p_broad[k] +
                                             tau_cld[k]);
            const double tau = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
            const double tr  = Kokkos::exp(-tau);
            tr_g[g][k]      = tr;
            tau_act[g][k]   = (tau_raw > 0.0 && tau_raw < 40.0) ? 1.0 : 0.0;
            rad_dn_in[g][k] = rad_dn;
            rad_dn          = tr * rad_dn + (1.0 - tr) * B_lay[k];
        }

        double rad_up = em * B_sfc + (1.0 - em) * rad_dn;
        for (int k = 0; k < nz; ++k) {
            rad_up_in[g][k] = rad_up;
            const double tr = tr_g[g][k];
            rad_up = tr * rad_up + (1.0 - tr) * B_lay[k];
        }
        rad_toa += sp.gw[g] * rad_up;
    }

    double dTB_dI = 0.0;
    const double bt = inv_planck_bt(sp.nu_cm1, rad_toa, dTB_dI);

    // Exact reverse-mode adjoint sweep
    for (int g = 0; g < 2; ++g) {
        const double kh = sp.k_h2o[g];
        const double ka = sp.k_air[g];
        const double kc = sp.k_cont;

        double adj_B[kMaxLevels];
        double adj_tr[kMaxLevels];
        for (int k = 0; k < nz; ++k) {
            adj_B[k]  = 0.0;
            adj_tr[k] = 0.0;
        }

        // Reverse bottom-up pass (nz-1 down to 0)
        double adj_up = sp.gw[g] * dTB_dI;
        for (int k = nz - 1; k >= 0; --k) {
            const double tr = tr_g[g][k];
            adj_B[k]  += (1.0 - tr) * adj_up;
            adj_tr[k] += (rad_up_in[g][k] - B_lay[k]) * adj_up;
            adj_up     = tr * adj_up;
        }

        // Reverse surface emission + reflection
        jac.dT_skin += em * dBs_dTs * dts_ds * adj_up;
        double adj_dn = (1.0 - em) * adj_up;

        // Reverse top-down pass (0 up to nz-1)
        for (int k = 0; k < nz; ++k) {
            const double tr = tr_g[g][k];
            adj_B[k]  += (1.0 - tr) * adj_dn;
            adj_tr[k] += (rad_dn_in[g][k] - B_lay[k]) * adj_dn;
            adj_dn     = tr * adj_dn;
        }

        // Propagate adj_B and adj_tr back to layer state (T, qv, qc, qi)
        for (int k = 0; k < nz; ++k) {
            const double am = Kokkos::max(0.0, air_m_col[k]);
            const double adj_tau = -tr_g[g][k] * adj_tr[k] * tau_act[g][k];
            const double st_adj  = sec_th * adj_tau;

            const double dtau_dT  = (kh * u_h2o[k] + ka * am) * dpb_dT[k] + kc * duc_dT[k];
            const double dtau_dqv = kh * am * p_broad[k] + kc * duc_dqv[k];

            jac.dT[k]  += (dB_dT[k] * adj_B[k] + dtau_dT * st_adj) * dTe_dT[k];
            jac.dqv[k] += (dtau_dqv * st_adj) * dqv_act[k];
            jac.dqc[k] += (sp.k_liq * am * st_adj) * dqc_act[k];
            jac.dqi[k] += (sp.k_ice * am * st_adj) * dqi_act[k];
        }
    }

    return bt;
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
