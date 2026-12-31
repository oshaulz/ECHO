#pragma once

#include "core/types.hpp"

#include <Kokkos_Core.hpp>

namespace echo::sat {

// =============================================================================
// Wave 5.1 Native GPU Satellite Sounder Observation Operators (Header-Only)
//   Zero external CRTM / RTTOV / JEDI / ROPP dependencies.
//   Pure C++20 / Kokkos `ECHO_INLINE` GPU-native operators with ZERO large
//   stack arrays in device/streaming kernels (`0 B` local-memory spill!).
//
// Operators:
//   1. GPSROOperator      : Smith-Weintraub refractivity + 1D Healy-Thepaut (2006)
//                           log-linear Abel-transform bending angle forward,
//                           exact TLM, exact discrete adjoint (d_alpha -> dT, dqv, dP),
//                           and tropospheric-multipath observation error model sigma_ro(z).
//   2. MicrowaveSounderOp : Polar-orbiter all-sky microwave sounder/imager RT
//                           (ATMS / MHS / GMI 6-channel GPU table: 23.8, 31.4, 52.8,
//                            53.6, 89.0, 183.3+/-3 GHz), ocean Fresnel/FASTEM-lite
//                           wind & zenith emissivity vs land emissivity, O2 + H2O +
//                           Liebe/Rayleigh CLW + frozen hydrometeor scattering,
//                           Geer-Bauer (2011) symmetric all-sky obs error, and
//                           exact zero-stack streaming TLM + discrete adjoint
//                           (dTb -> dT, dqv, dqc, dqi, dTskin).
// =============================================================================

constexpr int kMaxLevels = 128;

// =============================================================================
// 1. GPS-RO Bending Angle & Refractivity Operator (GPSROOperator)
// =============================================================================

struct GPSROOperator {
    // Smith & Weintraub (1953) refractivity constants:
    //   N = k1 * (P_hPa / T) + k2 * (e_hPa / T^2)
    static constexpr double k1             = 77.6;          // [K hPa^-1]
    static constexpr double k2             = 3.73e5;        // [K^2 hPa^-1]
    static constexpr double kKvalMin       = 1.0e-6;        // [m^-1] min log-N decay rate
    static constexpr double kKvalMax       = 1.0e-2;        // [m^-1] max log-N decay rate
    static constexpr double kDxMin         = 1.0;           // [m] min impact-param spacing
    static constexpr double kRefractMin    = 1.0e-6;        // [N-units] floor
    static constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
    static constexpr double kInvSqrtPi     = 0.56418958354775628695;

    // Scaled complementary error function erfcx(u) = exp(u^2) * erfc(u) for u >= 0
    // Numerically overflow-free and accurate to machine precision (~1e-15).
    ECHO_INLINE static double erfcx_safe(double u) {
        if (u <= 26.0) {
            return Kokkos::exp(u * u) * Kokkos::erfc(u);
        }
        const double inv_u  = 1.0 / u;
        const double inv_u2 = inv_u * inv_u;
        return (kInvSqrtPi * inv_u) *
               (1.0 + inv_u2 * (-0.5 + inv_u2 * (0.75 - 1.875 * inv_u2)));
    }

    // Exact derivative d/du erfcx(u) = 2 * u * erfcx(u) - 2 / sqrt(pi)
    ECHO_INLINE static double erfcx_safe_deriv(double u, double& derfcx_du) {
        const double f = erfcx_safe(u);
        if (u <= 26.0) {
            derfcx_du = 2.0 * u * f - kTwoOverSqrtPi;
        } else {
            const double inv_u2 = 1.0 / (u * u);
            derfcx_du = -(kInvSqrtPi * inv_u2) *
                        (1.0 + inv_u2 * (-1.5 + inv_u2 * (3.75 - 13.125 * inv_u2)));
        }
        return f;
    }

    // Smith-Weintraub refractivity N [N-units] from T [K], qv [kg kg^-1], P [Pa]
    ECHO_INLINE static double eval_refractivity(double T_raw, double qv_raw, double P_pa_raw) {
        const double eps_v = double(phys::eps_v);
        const double Tk    = Kokkos::max(150.0, Kokkos::min(360.0, T_raw));
        const double qvk   = Kokkos::max(0.0, qv_raw);
        const double Pk    = Kokkos::max(1.0, P_pa_raw);
        const double P_hPa = 0.01 * Pk;
        const double e_hPa = (qvk / (eps_v + qvk)) * P_hPa;
        const double N_raw = k1 * (P_hPa / Tk) + k2 * (e_hPa / (Tk * Tk));
        return Kokkos::max(double(kRefractMin), N_raw);
    }

    // Smith-Weintraub refractivity N + exact derivatives w.r.t. (T [K], qv [kg/kg], P [Pa])
    ECHO_INLINE static double eval_refractivity_deriv(double T_raw,
                                                      double qv_raw,
                                                      double P_pa_raw,
                                                      double& dN_dT,
                                                      double& dN_dqv,
                                                      double& dN_dP) {
        const double eps_v  = double(phys::eps_v);
        const double Tk     = Kokkos::max(150.0, Kokkos::min(360.0, T_raw));
        const double dT_act = (T_raw > 150.0 && T_raw < 360.0) ? 1.0 : 0.0;
        const double qvk    = Kokkos::max(0.0, qv_raw);
        const double dqv_a  = (qv_raw > 0.0) ? 1.0 : 0.0;
        const double Pk     = Kokkos::max(1.0, P_pa_raw);
        const double dP_act = (P_pa_raw > 1.0) ? 1.0 : 0.0;

        const double P_hPa = 0.01 * Pk;
        const double den_q = eps_v + qvk;
        const double q_fac = qvk / den_q;
        const double e_hPa = q_fac * P_hPa;

        const double inv_T  = 1.0 / Tk;
        const double inv_T2 = inv_T * inv_T;
        const double N_raw  = k1 * P_hPa * inv_T + k2 * e_hPa * inv_T2;
        const double N      = Kokkos::max(double(kRefractMin), N_raw);
        const double n_act  = (N_raw > kRefractMin) ? 1.0 : 0.0;

        dN_dT  = n_act * dT_act * (-(k1 * P_hPa * inv_T2) - 2.0 * k2 * e_hPa * inv_T2 * inv_T);
        dN_dqv = n_act * dqv_a * (k2 * inv_T2 * P_hPa * (eps_v / (den_q * den_q)));
        dN_dP  = n_act * dP_act * (0.01 * (k1 * inv_T + k2 * q_fac * inv_T2));
        return N;
    }

    // Impact height h = a - r_curv = z_m + 1e-6 * N * (r_curv + z_m) [m]
    // Avoids catastrophic cancellation of r_curv (~6.37e6 m) when computing (x1 - x0) and (x - a).
    ECHO_INLINE static double eval_impact_height(double N,
                                                 double z_m,
                                                 double r_curv = phys::R_earth) {
        return z_m + 1.0e-6 * N * (r_curv + z_m);
    }

    // Impact parameter a = n(r) * r = r_curv + eval_impact_height(N, z_m, r_curv) [m]
    ECHO_INLINE static double eval_impact_param(double N,
                                                double z_m,
                                                double r_curv = phys::R_earth) {
        return r_curv + eval_impact_height(N, z_m, r_curv);
    }

    // Convenience helper converting GPS-RO CSV impact_height_m (z_m) to impact parameter a_target [m]
    ECHO_INLINE static double impact_height_to_param(double h_impact_m,
                                                     double r_curv = phys::R_earth) {
        return r_curv + h_impact_m;
    }

    // Fractional GPS-RO bending-angle observation error:
    //   - Tropospheric multipath / super-refraction inflation below 5 km (20% at z=0 -> 3% at 5 km)
    //   - Smooth transition from 3% at 5 km to 1% at 10 km
    //   - ~1% fractional bending-angle error in upper troposphere & stratosphere (z >= 10 km)
    ECHO_INLINE static double obs_error_frac(double z_m) {
        const double z = Kokkos::max(0.0, z_m);
        if (z <= 5000.0) {
            const double s = 1.0 - z / 5000.0;
            return 0.03 + 0.17 * s * s;
        }
        if (z < 10000.0) {
            return 0.01 + 0.02 * ((10000.0 - z) / 5000.0);
        }
        return 0.01;
    }

    // GPS-RO bending-angle observation error std sigma_ro(z) [rad]
    // Combines fractional error with ionospheric residual noise floor (3e-6 rad).
    ECHO_INLINE static double sigma_ro(double z_m, double alpha_rad) {
        constexpr double kIonoFloorRad = 3.0e-6;
        const double frac  = obs_error_frac(z_m);
        const double a_abs = Kokkos::max(0.0, alpha_rad);
        const double s_rel = frac * a_abs;
        return Kokkos::sqrt(kIonoFloorRad * kIonoFloorRad + s_rel * s_rel);
    }

    // Register-only single Abel segment integral between levels (N0, h0) and (N1, h1)
    // where h_k = x_k - r_curv and h_target = a_target - r_curv (avoids ~6.37e6 m cancellation).
    // Uses Healy & Thepaut (2006) log-linear refractivity in impact-parameter space.
    // Safely guards super-refraction ducts (h1 <= h0) and regularizes near-node distances
    // (d_reg = 0.25 m) consistently in forward/TLM/adjoint to remove the 1/sqrt(d) Jacobian singularity.
    ECHO_INLINE static double eval_abel_segment(double N0, double h0,
                                                double N1, double h1,
                                                double h_target,
                                                double a_target) {
        constexpr double kEpsNode = 1.0e-9;
        constexpr double kDReg    = 0.25;
        if (a_target <= 0.0 || h1 <= h_target + kEpsNode || h1 <= h0 + kEpsNode) return 0.0;

        const double dx_raw = h1 - h0;
        const double dx     = Kokkos::max(double(kDxMin), dx_raw);
        const double k_raw  = (Kokkos::log(N0) - Kokkos::log(N1)) / dx;
        const double kval   = Kokkos::max(double(kKvalMin), Kokkos::min(double(kKvalMax), k_raw));

        const bool above_a = (h0 > h_target + kEpsNode);
        const double d_lo  = above_a ? (h0 - h_target) : 0.0;
        const double d_hi  = h1 - h_target;

        const double u_lo  = Kokkos::sqrt(kval * (d_lo + kDReg));
        const double u_hi  = Kokkos::sqrt(kval * (d_hi + kDReg));
        const double E_lo  = above_a ? 1.0 : Kokkos::exp(kval * (h0 - h_target));
        const double E_hi  = Kokkos::exp(kval * (h0 - h1));
        const double F_lo  = erfcx_safe(u_lo);
        const double F_hi  = erfcx_safe(u_hi);

        const double C = 1.0e-6 * Kokkos::sqrt(2.0 * phys::pi_num * a_target * kval);
        return C * N0 * (E_lo * F_lo - E_hi * F_hi);
    }

    // Exact reverse-mode sensitivities of eval_abel_segment w.r.t. (N0, h0, N1, h1)
    ECHO_INLINE static double eval_abel_segment_adj(double N0, double h0,
                                                    double N1, double h1,
                                                    double h_target,
                                                    double a_target,
                                                    double adj_alpha,
                                                    double& adj_N0, double& adj_x0,
                                                    double& adj_N1, double& adj_x1) {
        adj_N0 = 0.0;
        adj_x0 = 0.0;
        adj_N1 = 0.0;
        adj_x1 = 0.0;
        constexpr double kEpsNode = 1.0e-9;
        constexpr double kDReg    = 0.25;
        if (a_target <= 0.0 || h1 <= h_target + kEpsNode || h1 <= h0 + kEpsNode) return 0.0;

        const double dx_raw = h1 - h0;
        const double dx     = Kokkos::max(double(kDxMin), dx_raw);
        const double dx_act = (dx_raw > double(kDxMin)) ? 1.0 : 0.0;
        const double k_raw  = (Kokkos::log(N0) - Kokkos::log(N1)) / dx;
        const double kval   = Kokkos::max(double(kKvalMin), Kokkos::min(double(kKvalMax), k_raw));
        const double k_act  = (k_raw > kKvalMin && k_raw < kKvalMax) ? 1.0 : 0.0;

        const bool above_a = (h0 > h_target + kEpsNode);
        const double d_lo  = above_a ? (h0 - h_target) : 0.0;
        const double d_hi  = h1 - h_target;

        const double u_lo  = Kokkos::sqrt(kval * (d_lo + kDReg));
        const double u_hi  = Kokkos::sqrt(kval * (d_hi + kDReg));
        const double E_lo  = above_a ? 1.0 : Kokkos::exp(kval * (h0 - h_target));
        const double E_hi  = Kokkos::exp(kval * (h0 - h1));

        double dFlo_du = 0.0;
        double dFhi_du = 0.0;
        const double F_lo = erfcx_safe_deriv(u_lo, dFlo_du);
        const double F_hi = erfcx_safe_deriv(u_hi, dFhi_du);

        const double S   = E_lo * F_lo - E_hi * F_hi;
        const double C   = 1.0e-6 * Kokkos::sqrt(2.0 * phys::pi_num * a_target * kval);
        const double out = C * N0 * S;

        // Reverse-mode AD
        const double adj_C  = adj_alpha * N0 * S;
        adj_N0              = adj_alpha * C * S;
        const double adj_S  = adj_alpha * C * N0;

        double adj_k        = adj_C * (0.5 * C / kval);

        const double adj_Elo = adj_S * F_lo;
        const double adj_Flo = adj_S * E_lo;
        const double adj_Ehi = -adj_S * F_hi;
        const double adj_Fhi = -adj_S * E_hi;

        const double adj_uhi = adj_Fhi * dFhi_du;
        const double adj_yhi = adj_uhi / (2.0 * u_hi);
        adj_k  += adj_yhi * (d_hi + kDReg);
        adj_x1 += adj_yhi * kval;

        const double adj_ulo = adj_Flo * dFlo_du;
        const double adj_ylo = adj_ulo / (2.0 * u_lo);
        adj_k  += adj_ylo * (d_lo + kDReg);
        if (above_a) {
            adj_x0 += adj_ylo * kval;
        } else {
            const double adj_plo = adj_Elo * E_lo;
            adj_k  += adj_plo * (h0 - h_target);
            adj_x0 += adj_plo * kval;
        }

        const double adj_phi = adj_Ehi * E_hi;
        adj_k  += adj_phi * (h0 - h1);
        adj_x0 += adj_phi * kval;
        adj_x1 -= adj_phi * kval;

        const double adj_kraw = k_act * adj_k;
        adj_N0 += adj_kraw / (dx * N0);
        adj_N1 -= adj_kraw / (dx * N1);
        const double adj_dx = -adj_kraw * (k_raw / dx);
        adj_x1 += dx_act * adj_dx;
        adj_x0 -= dx_act * adj_dx;

        return out;
    }

    // Analytical exponential top-of-model tail integral from max(h_target, h_top) to infinity,
    // using the scale height inferred from the top layer (nz-2, nz-1).
    ECHO_INLINE static double eval_abel_top_tail(double N_prev, double h_prev,
                                                 double N_top, double h_top,
                                                 double h_target,
                                                 double a_target) {
        constexpr double kEpsNode = 1.0e-9;
        constexpr double kDReg    = 0.25;
        if (a_target <= 0.0) return 0.0;
        const double dx_raw = h_top - h_prev;
        const double dx     = Kokkos::max(double(kDxMin), dx_raw);
        const double k_raw  = (Kokkos::log(N_prev) - Kokkos::log(N_top)) / dx;
        const double kval   = Kokkos::max(double(kKvalMin), Kokkos::min(double(kKvalMax), k_raw));

        const bool above_a = (h_top > h_target + kEpsNode);
        const double d_lo  = above_a ? (h_top - h_target) : 0.0;
        const double u_lo  = Kokkos::sqrt(kval * (d_lo + kDReg));
        const double E_lo  = above_a ? 1.0 : Kokkos::exp(kval * (h_top - h_target));
        const double F_lo  = erfcx_safe(u_lo);

        const double C = 1.0e-6 * Kokkos::sqrt(2.0 * phys::pi_num * a_target * kval);
        return C * N_top * E_lo * F_lo;
    }

    // Exact reverse-mode sensitivities of eval_abel_top_tail w.r.t. (N_prev, h_prev, N_top, h_top)
    ECHO_INLINE static double eval_abel_top_tail_adj(double N_prev, double h_prev,
                                                     double N_top, double h_top,
                                                     double h_target,
                                                     double a_target,
                                                     double adj_alpha,
                                                     double& adj_Np, double& adj_xp,
                                                     double& adj_Nt, double& adj_xt) {
        adj_Np = 0.0;
        adj_xp = 0.0;
        adj_Nt = 0.0;
        adj_xt = 0.0;

        constexpr double kEpsNode = 1.0e-9;
        constexpr double kDReg    = 0.25;
        if (a_target <= 0.0) return 0.0;
        const double dx_raw = h_top - h_prev;
        const double dx     = Kokkos::max(double(kDxMin), dx_raw);
        const double dx_act = (dx_raw > double(kDxMin)) ? 1.0 : 0.0;
        const double k_raw  = (Kokkos::log(N_prev) - Kokkos::log(N_top)) / dx;
        const double kval   = Kokkos::max(double(kKvalMin), Kokkos::min(double(kKvalMax), k_raw));
        const double k_act  = (k_raw > kKvalMin && k_raw < kKvalMax) ? 1.0 : 0.0;

        const bool above_a = (h_top > h_target + kEpsNode);
        const double d_lo  = above_a ? (h_top - h_target) : 0.0;
        const double u_lo  = Kokkos::sqrt(kval * (d_lo + kDReg));
        const double E_lo  = above_a ? 1.0 : Kokkos::exp(kval * (h_top - h_target));

        double dFlo_du = 0.0;
        const double F_lo = erfcx_safe_deriv(u_lo, dFlo_du);

        const double S   = E_lo * F_lo;
        const double C   = 1.0e-6 * Kokkos::sqrt(2.0 * phys::pi_num * a_target * kval);
        const double out = C * N_top * S;

        const double adj_C   = adj_alpha * N_top * S;
        adj_Nt               = adj_alpha * C * S;
        const double adj_S   = adj_alpha * C * N_top;
        double adj_k         = adj_C * (0.5 * C / kval);

        const double adj_Elo = adj_S * F_lo;
        const double adj_Flo = adj_S * E_lo;

        const double adj_ulo = adj_Flo * dFlo_du;
        const double adj_ylo = adj_ulo / (2.0 * u_lo);
        adj_k  += adj_ylo * (d_lo + kDReg);
        if (above_a) {
            adj_xt += adj_ylo * kval;
        } else {
            const double adj_plo = adj_Elo * E_lo;
            adj_k  += adj_plo * (h_top - h_target);
            adj_xt += adj_plo * kval;
        }

        const double adj_kraw = k_act * adj_k;
        adj_Np += adj_kraw / (dx * N_prev);
        adj_Nt -= adj_kraw / (dx * N_top);
        const double adj_dx = -adj_kraw * (k_raw / dx);
        adj_xt += dx_act * adj_dx;
        adj_xp -= dx_act * adj_dx;

        return out;
    }

    // Zero-stack, zero-scratch streaming forward bending angle alpha(a_target) [rad].
    // Fetcher signature: fetch(int k, double& T_k, double& qv_k, double& P_pa_k, double& z_m_k)
    template <typename Fetcher>
    ECHO_INLINE static double eval_bending_angle_stream(int nz,
                                                        const Fetcher& fetch,
                                                        double a_target,
                                                        double r_curv = phys::R_earth) {
        if (nz < 2 || a_target <= 0.0) return 0.0;
        const double h_target = a_target - r_curv;

        double T0 = 0.0, qv0 = 0.0, P0 = 0.0, z0 = 0.0;
        fetch(0, T0, qv0, P0, z0);
        double N0 = eval_refractivity(T0, qv0, P0);
        double h0 = eval_impact_height(N0, z0, r_curv);

        double alpha = 0.0;
        double N_prev = N0, h_prev = h0;
        for (int k = 0; k < nz - 1; ++k) {
            double T1 = 0.0, qv1 = 0.0, P1 = 0.0, z1 = 0.0;
            fetch(k + 1, T1, qv1, P1, z1);
            const double N1 = eval_refractivity(T1, qv1, P1);
            const double h1 = eval_impact_height(N1, z1, r_curv);

            alpha += eval_abel_segment(N0, h0, N1, h1, h_target, a_target);

            N_prev = N0;
            h_prev = h0;
            N0 = N1;
            h0 = h1;
        }

        alpha += eval_abel_top_tail(N_prev, h_prev, N0, h0, h_target, a_target);
        return alpha;
    }

    // Zero-stack, zero-scratch streaming forward + exact TLM (d_alpha_out).
    // PertFetcher signature: pert(int k, double& dT_k, double& dqv_k, double& dP_pa_k)
    template <typename Fetcher, typename PertFetcher>
    ECHO_INLINE static double eval_bending_angle_tlm_stream(int nz,
                                                            const Fetcher& fetch,
                                                            const PertFetcher& pert,
                                                            double a_target,
                                                            double& d_alpha_out,
                                                            double r_curv = phys::R_earth) {
        d_alpha_out = 0.0;
        if (nz < 2 || a_target <= 0.0) return 0.0;
        const double h_target = a_target - r_curv;

        double T0 = 0.0, qv0 = 0.0, P0 = 0.0, z0 = 0.0;
        fetch(0, T0, qv0, P0, z0);
        double dN0_dT = 0.0, dN0_dqv = 0.0, dN0_dP = 0.0;
        double N0 = eval_refractivity_deriv(T0, qv0, P0, dN0_dT, dN0_dqv, dN0_dP);
        double h0 = eval_impact_height(N0, z0, r_curv);
        double dT0 = 0.0, dqv0 = 0.0, dP0 = 0.0;
        pert(0, dT0, dqv0, dP0);
        double dN0 = dN0_dT * dT0 + dN0_dqv * dqv0 + dN0_dP * dP0;
        double dx0 = 1.0e-6 * (r_curv + z0) * dN0;

        double alpha = 0.0;
        double N_prev = N0, h_prev = h0, dN_prev = dN0, dx_prev = dx0;
        for (int k = 0; k < nz - 1; ++k) {
            double T1 = 0.0, qv1 = 0.0, P1 = 0.0, z1 = 0.0;
            fetch(k + 1, T1, qv1, P1, z1);
            double dN1_dT = 0.0, dN1_dqv = 0.0, dN1_dP = 0.0;
            const double N1 = eval_refractivity_deriv(T1, qv1, P1, dN1_dT, dN1_dqv, dN1_dP);
            const double h1 = eval_impact_height(N1, z1, r_curv);
            double dT1 = 0.0, dqv1 = 0.0, dP1 = 0.0;
            pert(k + 1, dT1, dqv1, dP1);
            const double dN1 = dN1_dT * dT1 + dN1_dqv * dqv1 + dN1_dP * dP1;
            const double dx1 = 1.0e-6 * (r_curv + z1) * dN1;

            double gN0 = 0.0, gx0 = 0.0, gN1 = 0.0, gx1 = 0.0;
            alpha += eval_abel_segment_adj(N0, h0, N1, h1, h_target, a_target, 1.0, gN0, gx0, gN1, gx1);
            d_alpha_out += gN0 * dN0 + gx0 * dx0 + gN1 * dN1 + gx1 * dx1;

            N_prev  = N0;
            h_prev  = h0;
            dN_prev = dN0;
            dx_prev = dx0;
            N0      = N1;
            h0      = h1;
            dN0     = dN1;
            dx0     = dx1;
        }

        double gNp = 0.0, gxp = 0.0, gNt = 0.0, gxt = 0.0;
        alpha += eval_abel_top_tail_adj(N_prev, h_prev, N0, h0, h_target, a_target, 1.0, gNp, gxp, gNt, gxt);
        d_alpha_out += gNp * dN_prev + gxp * dx_prev + gNt * dN0 + gxt * dx0;
        return alpha;
    }

    // Zero-stack, zero-scratch streaming forward + exact discrete adjoint (d_alpha -> dT, dqv, dP).
    // AdjWriter signature: adj_out.add(int k, double adj_T, double adj_qv, double adj_P)
    template <typename Fetcher, typename AdjWriter>
    ECHO_INLINE static double eval_bending_angle_adj_stream(int nz,
                                                            const Fetcher& fetch,
                                                            double a_target,
                                                            double adj_alpha,
                                                            const AdjWriter& adj_out,
                                                            double r_curv = phys::R_earth) {
        if (nz < 2 || a_target <= 0.0) return 0.0;
        const double h_target = a_target - r_curv;

        double T0 = 0.0, qv0 = 0.0, P0 = 0.0, z0 = 0.0;
        fetch(0, T0, qv0, P0, z0);
        double dN0_dT = 0.0, dN0_dqv = 0.0, dN0_dP = 0.0;
        double N0 = eval_refractivity_deriv(T0, qv0, P0, dN0_dT, dN0_dqv, dN0_dP);
        double h0 = eval_impact_height(N0, z0, r_curv);

        double alpha = 0.0;
        double N_prev = N0, h_prev = h0, z_prev = z0;
        double dNp_dT = dN0_dT, dNp_dqv = dN0_dqv, dNp_dP = dN0_dP;

        for (int k = 0; k < nz - 1; ++k) {
            double T1 = 0.0, qv1 = 0.0, P1 = 0.0, z1 = 0.0;
            fetch(k + 1, T1, qv1, P1, z1);
            double dN1_dT = 0.0, dN1_dqv = 0.0, dN1_dP = 0.0;
            const double N1 = eval_refractivity_deriv(T1, qv1, P1, dN1_dT, dN1_dqv, dN1_dP);
            const double h1 = eval_impact_height(N1, z1, r_curv);

            double gN0 = 0.0, gx0 = 0.0, gN1 = 0.0, gx1 = 0.0;
            alpha += eval_abel_segment_adj(N0, h0, N1, h1, h_target, a_target, adj_alpha, gN0, gx0, gN1, gx1);

            const double aN0 = gN0 + gx0 * 1.0e-6 * (r_curv + z0);
            const double aN1 = gN1 + gx1 * 1.0e-6 * (r_curv + z1);
            if (aN0 != 0.0) {
                adj_out.add(k, aN0 * dN0_dT, aN0 * dN0_dqv, aN0 * dN0_dP);
            }
            if (aN1 != 0.0) {
                adj_out.add(k + 1, aN1 * dN1_dT, aN1 * dN1_dqv, aN1 * dN1_dP);
            }

            N_prev  = N0;
            h_prev  = h0;
            z_prev  = z0;
            dNp_dT  = dN0_dT;
            dNp_dqv = dN0_dqv;
            dNp_dP  = dN0_dP;

            N0      = N1;
            h0      = h1;
            z0      = z1;
            dN0_dT  = dN1_dT;
            dN0_dqv = dN1_dqv;
            dN0_dP  = dN1_dP;
        }

        double gNp = 0.0, gxp = 0.0, gNt = 0.0, gxt = 0.0;
        alpha += eval_abel_top_tail_adj(N_prev, h_prev, N0, h0, h_target, a_target, adj_alpha, gNp, gxp, gNt, gxt);
        const double aNp = gNp + gxp * 1.0e-6 * (r_curv + z_prev);
        const double aNt = gNt + gxt * 1.0e-6 * (r_curv + z0);
        if (aNp != 0.0) {
            adj_out.add(nz - 2, aNp * dNp_dT, aNp * dNp_dqv, aNp * dNp_dP);
        }
        if (aNt != 0.0) {
            adj_out.add(nz - 1, aNt * dN0_dT, aNt * dN0_dqv, aNt * dN0_dP);
        }

        return alpha;
    }

    // Pointer-backed convenience adapters
    struct PtrFetcher {
        const double* T;
        const double* qv;
        const double* P_pa;
        const double* z_m;
        ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& Pk, double& zk) const {
            Tk  = T[k];
            qvk = qv[k];
            Pk  = P_pa[k];
            zk  = z_m[k];
        }
    };

    struct PtrPertFetcher {
        const double* dT;
        const double* dqv;
        const double* dP_pa;
        ECHO_INLINE void operator()(int k, double& dTk, double& dqvk, double& dPk) const {
            dTk  = dT[k];
            dqvk = dqv[k];
            dPk  = dP_pa[k];
        }
    };

    struct PtrAdjWriter {
        double* adj_T;
        double* adj_qv;
        double* adj_P_pa;
        ECHO_INLINE void add(int k, double dT, double dqv, double dP) const {
            adj_T[k]    += dT;
            adj_qv[k]   += dqv;
            adj_P_pa[k] += dP;
        }
    };

    ECHO_INLINE static double eval_bending_angle(int nz,
                                                 const double* T,
                                                 const double* qv,
                                                 const double* P_pa,
                                                 const double* z_m,
                                                 double a_target,
                                                 double r_curv = phys::R_earth) {
        const PtrFetcher fetch{T, qv, P_pa, z_m};
        return eval_bending_angle_stream(nz, fetch, a_target, r_curv);
    }

    ECHO_INLINE static double eval_bending_angle_tlm(int nz,
                                                     const double* T,
                                                     const double* qv,
                                                     const double* P_pa,
                                                     const double* z_m,
                                                     const double* dT,
                                                     const double* dqv,
                                                     const double* dP_pa,
                                                     double a_target,
                                                     double& d_alpha_out,
                                                     double r_curv = phys::R_earth) {
        const PtrFetcher fetch{T, qv, P_pa, z_m};
        const PtrPertFetcher pert{dT, dqv, dP_pa};
        return eval_bending_angle_tlm_stream(nz, fetch, pert, a_target, d_alpha_out, r_curv);
    }

    ECHO_INLINE static double eval_bending_angle_adj(int nz,
                                                     const double* T,
                                                     const double* qv,
                                                     const double* P_pa,
                                                     const double* z_m,
                                                     double a_target,
                                                     double adj_alpha,
                                                     double* adj_T,
                                                     double* adj_qv,
                                                     double* adj_P_pa,
                                                     double r_curv = phys::R_earth) {
        const PtrFetcher fetch{T, qv, P_pa, z_m};
        const PtrAdjWriter writer{adj_T, adj_qv, adj_P_pa};
        return eval_bending_angle_adj_stream(nz, fetch, a_target, adj_alpha, writer, r_curv);
    }
};

// =============================================================================
// 2. Polar-Orbiter All-Sky Microwave Sounder Operator (MicrowaveSounderOp)
// =============================================================================

enum class MwChannel : int {
    CH_23V   = 0,  // 23.8 GHz   WV / TPW          (ATMS-1 / GMI-3)
    CH_31V   = 1,  // 31.4 GHz   Window / CLW      (ATMS-2 / GMI-5)
    CH_52O2  = 2,  // 52.8 GHz   Lower-trop O2 T   (ATMS-5)
    CH_53O2  = 3,  // 53.6 GHz   Mid-trop O2 T     (ATMS-6)
    CH_89V   = 4,  // 89.0 GHz   Ice/precip scatt  (ATMS-16 / MHS-1 / GMI-8)
    CH_183WV = 5   // 183.3+/-3  Upper-trop WV/ice (ATMS-20 / MHS-4 / GMI-12)
};

struct MwChannelSpec {
    double freq_ghz;        // Channel center frequency [GHz]
    bool   is_qv_pol;       // true = quasi-V (cos^2 theta), false = quasi-H (sin^2 theta)
    double k_o2;            // O2 dry-air mass absorption coeff [m^2 kg^-1]
    double k_wv_line;       // H2O line mass absorption coeff [m^2 kg^-1]
    double beta_wv;         // Pressure-broadening exponent for H2O line
    double k_wv_cont;       // H2O self-continuum mass absorption coeff [m^2 kg^-1]
    double k_liq0;          // Liquid cloud Rayleigh/Liebe mass abs coeff at 300 K [m^2 kg^-1]
    double c_t_liq;         // Liquid water T-dependence coeff: exp(c_t_liq * (300/T - 1))
    double k_ice_abs;       // Frozen hydrometeor mass absorption coeff [m^2 kg^-1]
    double k_ice_sca_eff;   // Frozen hydrometeor effective backscatter coeff [m^2 kg^-1]
    double k_rain_abs;      // Rain hydrometeor mass absorption coeff [m^2 kg^-1]
    double k_rain_sca_eff;  // Rain hydrometeor effective backscatter coeff [m^2 kg^-1]
    double em_land_default; // Default land surface microwave emissivity
    double gb_sig_clr;      // Geer-Bauer (2011) clear-sky obs error std [K]
    double gb_sig_cld;      // Geer-Bauer (2011) overcast/precip obs error std [K]
    double gb_c_clr;        // Geer-Bauer (2011) lower cloud-amount threshold [K]
    double gb_c_cld;        // Geer-Bauer (2011) upper cloud-amount threshold [K]
};

struct MicrowaveSounderOp {
    static constexpr int    kNumChannels = 6;
    static constexpr double kSpaceTempK  = 2.725;  // Cosmic microwave background [K]

    ECHO_INLINE static MwChannelSpec get_channel_spec(int ch) {
        if (ch == 0) {
            // Ch 0: 23.8 GHz WV/TPW (ATMS-1 / GMI-3)
            return MwChannelSpec{
                23.8, true,
                2.9e-6, 7.5e-3, 1.0, 0.04,
                0.11, 3.5, 0.002, 0.008, 0.14, 0.004,
                0.93, 1.5, 12.0, 2.0, 35.0};
        }
        if (ch == 1) {
            // Ch 1: 31.4 GHz window/CLW (ATMS-2 / GMI-5)
            return MwChannelSpec{
                31.4, true,
                4.9e-6, 2.2e-3, 1.0, 0.08,
                0.19, 3.5, 0.004, 0.018, 0.28, 0.015,
                0.94, 1.8, 18.0, 2.0, 45.0};
        }
        if (ch == 2) {
            // Ch 2: 52.8 GHz lower-tropospheric O2 temperature sounding (ATMS-5)
            return MwChannelSpec{
                52.8, false,
                2.14e-4, 3.0e-3, 1.0, 0.22,
                0.48, 3.2, 0.012, 0.075, 0.62, 0.070,
                0.94, 0.5, 4.0, 1.0, 15.0};
        }
        if (ch == 3) {
            // Ch 3: 53.6 GHz mid-tropospheric O2 temperature sounding (ATMS-6)
            return MwChannelSpec{
                53.6, false,
                7.38e-4, 3.0e-3, 1.0, 0.23,
                0.50, 3.2, 0.013, 0.085, 0.64, 0.075,
                0.94, 0.35, 2.5, 0.5, 10.0};
        }
        if (ch == 4) {
            // Ch 4: 89.0 GHz ice/precipitation scattering window (ATMS-16 / MHS-1 / GMI-8)
            return MwChannelSpec{
                89.0, true,
                1.07e-5, 9.5e-3, 1.0, 0.70,
                1.15, 2.8, 0.035, 0.38, 1.10, 0.300,
                0.94, 2.0, 25.0, 2.5, 50.0};
        }
        // Ch 5: 183.31 +/- 3 GHz upper-tropospheric WV & deep convective ice (ATMS-20 / MHS-4 / GMI-12)
        return MwChannelSpec{
            183.31, false,
            4.9e-6, 0.55, 0.5, 2.80,
            2.60, 2.0, 0.080, 0.95, 1.40, 0.550,
            0.95, 1.8, 22.0, 2.0, 45.0};
    }

    // Slant-path secant factor sec(theta) in [1.0, 2.9238]
    ECHO_INLINE static double zenith_deg_to_secant(double zenith_deg) {
        const double deg_clamped = Kokkos::max(0.0, Kokkos::min(70.0, zenith_deg));
        const double rad = deg_clamped * (phys::pi_num / 180.0);
        return 1.0 / Kokkos::max(0.342, Kokkos::cos(rad));
    }

    // Geer & Bauer (2011) symmetric all-sky microwave observation error model [K]
    ECHO_INLINE static double geer_bauer_obs_error(int ch,
                                                   double tb_obs,
                                                   double tb_bg,
                                                   double tb_clr) {
        const MwChannelSpec sp = get_channel_spec(ch);
        const double c_obs = Kokkos::abs(tb_clr - tb_obs);
        const double c_bg  = Kokkos::abs(tb_clr - tb_bg);
        const double c_sym = 0.5 * (c_obs + c_bg);
        if (c_sym <= sp.gb_c_clr) return sp.gb_sig_clr;
        if (c_sym >= sp.gb_c_cld) return sp.gb_sig_cld;
        const double w = (c_sym - sp.gb_c_clr) / (sp.gb_c_cld - sp.gb_c_clr);
        return sp.gb_sig_clr + w * (sp.gb_sig_cld - sp.gb_sig_clr);
    }

    // Physically grounded ocean Fresnel / FASTEM-lite wind & zenith emissivity blended with land.
    // Also computes exact analytical derivative d(em_sfc)/d(T_skin) via seawater Debye permittivity.
    // P10-DA2: Cross-track scanners (ATMS/MHS) mix ocean V/H polarization by mechanical scan angle
    // theta_s = arcsin((R_e / (R_e + H_orb)) * sin(theta_e)), not Earth zenith theta_e.
    // P9-DA1: Conical scanners (GPM GMI) use pure vertical polarization (pv = 1.0) when is_conical_v == true.
    ECHO_INLINE static double eval_surface_emissivity_deriv(int ch,
                                                            double T_skin,
                                                            double zenith_deg,
                                                            double wind10_ms,
                                                            double land_mask,
                                                            double em_land_override,
                                                            double& dem_dTskin,
                                                            bool is_conical_v = false) {
        const MwChannelSpec sp = get_channel_spec(ch);
        const double fl = Kokkos::max(0.0, Kokkos::min(1.0, land_mask));
        const double em_l = (em_land_override > 0.0)
                                ? Kokkos::max(0.5, Kokkos::min(1.0, em_land_override))
                                : sp.em_land_default;

        const double deg = Kokkos::max(0.0, Kokkos::min(70.0, zenith_deg));
        const double rad = deg * (phys::pi_num / 180.0);
        const double ct  = Kokkos::cos(rad);
        const double st  = Kokkos::sin(rad);
        const double st2 = st * st;

        // Single-Debye seawater permittivity (35 psu)
        const double Tc_raw  = T_skin - 273.15;
        const double Tc      = Kokkos::max(-2.0, Kokkos::min(35.0, Tc_raw));
        const double dTc_dTs = (Tc_raw > -2.0 && Tc_raw < 35.0) ? 1.0 : 0.0;

        constexpr double eps_inf = 4.9;
        const double eps_s      = 87.134 - 0.1949 * Tc - 0.01276 * Tc * Tc + 0.0002491 * Tc * Tc * Tc;
        const double deps_s_dTc = -0.1949 - 2.0 * 0.01276 * Tc + 3.0 * 0.0002491 * Tc * Tc;
        const double fr         = 9.0 + 0.42 * Tc + 0.006 * Tc * Tc;
        const double dfr_dTc    = 0.42 + 0.012 * Tc;

        const double f       = sp.freq_ghz;
        const double x       = f / fr;
        const double dx_dTc  = -(x / fr) * dfr_dTc;
        const double den     = 1.0 + x * x;
        const double dden_dT = 2.0 * x * dx_dTc;
        const double de      = eps_s - eps_inf;

        const double eps_r      = eps_inf + de / den;
        const double deps_r_dTc = (deps_s_dTc * den - de * dden_dT) / (den * den);
        const double eps_i      = (de * x) / den + 72.0 / f;
        const double deps_i_dTc = ((deps_s_dTc * x + de * dx_dTc) * den - de * x * dden_dT) / (den * den);

        // Complex sqrt: z = a - i*b = sqrt((eps_r - sin^2(theta)) - i*eps_i)
        const double u = eps_r - st2;
        const double v = eps_i;
        const double r = Kokkos::sqrt(u * u + v * v);
        const double a = Kokkos::sqrt(Kokkos::max(1.0e-12, 0.5 * (r + u)));
        const double b = Kokkos::sqrt(Kokkos::max(1.0e-12, 0.5 * (r - u)));

        const double inv_2r = 0.5 / r;
        const double da_dTc = (a * deps_r_dTc + b * deps_i_dTc) * inv_2r;
        const double db_dTc = (a * deps_i_dTc - b * deps_r_dTc) * inv_2r;

        // Horizontal polarization Fresnel reflectivity & emissivity
        const double Nh    = (ct - a) * (ct - a) + b * b;
        const double Dh    = (ct + a) * (ct + a) + b * b;
        const double dNh   = -2.0 * (ct - a) * da_dTc + 2.0 * b * db_dTc;
        const double dDh   =  2.0 * (ct + a) * da_dTc + 2.0 * b * db_dTc;
        const double eh    = 1.0 - Nh / Dh;
        const double deh   = -(dNh * Dh - Nh * dDh) / (Dh * Dh);

        // Vertical polarization Fresnel reflectivity & emissivity
        const double p     = eps_r * ct;
        const double q     = eps_i * ct;
        const double dp    = deps_r_dTc * ct;
        const double dq    = deps_i_dTc * ct;
        const double Nv    = (p - a) * (p - a) + (q - b) * (q - b);
        const double Dv    = (p + a) * (p + a) + (q + b) * (q + b);
        const double dNv   = 2.0 * (p - a) * (dp - da_dTc) + 2.0 * (q - b) * (dq - db_dTc);
        const double dDv   = 2.0 * (p + a) * (dp + da_dTc) + 2.0 * (q + b) * (dq + db_dTc);
        const double ev    = 1.0 - Nv / Dv;
        const double dev   = -(dNv * Dv - Nv * dDv) / (Dv * Dv);

        // FASTEM-lite wind roughness & whitecap foam
        const double w10       = Kokkos::max(0.0, Kokkos::min(40.0, wind10_ms));
        const double f_foam    = Kokkos::min(0.35, 1.95e-5 * Kokkos::pow(w10 + 1.0e-12, 2.55));
        const double de_rgh_h  = 0.0025 * w10 * (1.0 + 0.005 * f) * ct;
        const double de_rgh_v  = 0.0008 * w10 * (1.0 - 0.5 * st2);

        // Polarization mixing: conical pure-V (GMI, P9-DA1) vs cross-track mechanical scan angle theta_s (ATMS/MHS, P10-DA2)
        constexpr double kOrbAltM = 824000.0;  // Nominal JPSS/NOAA-20/Suomi-NPP orbital altitude [m]
        constexpr double kReRatio = phys::R_earth / (phys::R_earth + kOrbAltM);
        const double sin_s     = Kokkos::min(1.0, kReRatio * st);
        const double sin2_s    = sin_s * sin_s;
        const double cos2_s    = 1.0 - sin2_s;
        const double pv        = is_conical_v ? 1.0 : (sp.is_qv_pol ? cos2_s : sin2_s);
        const double emix_raw  = pv * (ev + de_rgh_v) + (1.0 - pv) * (eh + de_rgh_h);
        const double emix      = Kokkos::max(0.25, Kokkos::min(0.98, emix_raw));
        const double mix_act   = (emix_raw > 0.25 && emix_raw < 0.98) ? 1.0 : 0.0;

        const double e_oc      = (1.0 - f_foam) * emix + f_foam * 0.90;
        const double de_oc_dTs = (1.0 - f_foam) * mix_act * (pv * dev + (1.0 - pv) * deh) * dTc_dTs;

        dem_dTskin = (1.0 - fl) * de_oc_dTs;
        return fl * em_l + (1.0 - fl) * e_oc;
    }

    ECHO_INLINE static double eval_surface_emissivity(int ch,
                                                      double T_skin,
                                                      double zenith_deg,
                                                      double wind10_ms,
                                                      double land_mask,
                                                      double em_land_override = -1.0,
                                                      bool is_conical_v = false) {
        double dem_unused = 0.0;
        return eval_surface_emissivity_deriv(
            ch, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, dem_unused, is_conical_v);
    }

    // Register-only single-layer 5-field all-sky microwave optics incl. rain (forward only, 0 array storage)
    ECHO_INLINE static void eval_layer_optics_allsky(const MwChannelSpec& sp, double sec_th,
                                                     double T_raw, double qv_raw,
                                                     double qc_raw, double qi_raw, double qr_raw,
                                                     double pf_raw, double am_raw,
                                                     double& Tk_out, double& tr_out,
                                                     double& em_out, double& re_out) {
        const double eps_v = double(phys::eps_v);
        const double Tk    = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
        const double qvk   = Kokkos::max(0.0, qv_raw);
        const double qck   = Kokkos::max(0.0, qc_raw);
        const double qik   = Kokkos::max(0.0, qi_raw);
        const double qrk   = Kokkos::max(0.0, qr_raw);
        const double pfk   = Kokkos::max(1.0e-5, pf_raw);
        const double am    = Kokkos::max(0.0, am_raw);

        const double rt    = 300.0 / Tk;
        const double rt2   = rt * rt;
        const double rt25  = rt2 * Kokkos::sqrt(rt);
        const double rt45  = rt2 * rt25;

        const double tau_o2   = sp.k_o2 * am * pfk * rt2;
        const double u_h2o    = qvk * am;
        const double pf_wv    = (sp.beta_wv == 0.5) ? Kokkos::sqrt(pfk) : pfk;
        const double e_v      = (qvk / (eps_v + qvk)) * pfk;
        const double tau_wv   = u_h2o * (sp.k_wv_line * pf_wv * rt25 + sp.k_wv_cont * e_v * rt45);

        const double xl       = Kokkos::max(-2.5, Kokkos::min(2.5, sp.c_t_liq * (rt - 1.0)));
        const double tau_liq  = sp.k_liq0 * Kokkos::exp(xl) * qck * am;
        const double tau_iabs = sp.k_ice_abs * qik * am;
        const double tau_isca = sp.k_ice_sca_eff * qik * am;
        const double tau_rabs = sp.k_rain_abs * qrk * am;
        const double tau_rsca = sp.k_rain_sca_eff * qrk * am;
        const double tau_sca  = tau_isca + tau_rsca;

        const double tau_raw  = sec_th * (tau_o2 + tau_wv + tau_liq + tau_iabs + tau_rabs + tau_sca);
        const double tau      = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
        const double omega    = (sec_th * tau_sca) / (tau_raw + 1.0e-12);

        const double tr = Kokkos::exp(-tau);
        Tk_out = Tk;
        tr_out = tr;
        em_out = (1.0 - omega) * (1.0 - tr);
        re_out = omega * (1.0 - tr);
    }

    // Backward-compatible 4-field single-layer microwave optics (qr = 0, exact 0-ULP identity)
    ECHO_INLINE static void eval_layer_optics(const MwChannelSpec& sp, double sec_th,
                                              double T_raw, double qv_raw,
                                              double qc_raw, double qi_raw,
                                              double pf_raw, double am_raw,
                                              double& Tk_out, double& tr_out,
                                              double& em_out, double& re_out) {
        eval_layer_optics_allsky(sp, sec_th, T_raw, qv_raw, qc_raw, qi_raw, 0.0,
                                 pf_raw, am_raw, Tk_out, tr_out, em_out, re_out);
    }

    // Register-only single-layer microwave optics + exact analytical scalar derivatives (incl. qr)
    struct LayerOpticsDeriv {
        double Tk;
        double dTk_dT;
        double tr;
        double omega;
        double em;
        double re;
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

    ECHO_INLINE static void eval_layer_optics_allsky_deriv(const MwChannelSpec& sp, double sec_th,
                                                           double T_raw, double qv_raw,
                                                           double qc_raw, double qi_raw, double qr_raw,
                                                           double pf_raw, double am_raw,
                                                           LayerOpticsDeriv& out) {
        const double eps_v  = double(phys::eps_v);
        const double Tk     = Kokkos::max(160.0, Kokkos::min(350.0, T_raw));
        const double dT_act = (T_raw > 160.0 && T_raw < 350.0) ? 1.0 : 0.0;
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

        const double inv_T  = 1.0 / Tk;
        const double rt     = 300.0 * inv_T;
        const double rt2    = rt * rt;
        const double rt25   = rt2 * Kokkos::sqrt(rt);
        const double rt45   = rt2 * rt25;

        const double tau_o2    = sp.k_o2 * am * pfk * rt2;
        const double dtauo2_dT = -2.0 * tau_o2 * inv_T;

        const double u_h2o     = qvk * am;
        const double pf_wv     = (sp.beta_wv == 0.5) ? Kokkos::sqrt(pfk) : pfk;
        const double den_e     = eps_v + qvk;
        const double e_v       = (qvk / den_e) * pfk;
        const double dev_dqv   = (eps_v / (den_e * den_e)) * pfk;

        const double t_wvl     = u_h2o * sp.k_wv_line * pf_wv * rt25;
        const double t_wvc     = u_h2o * sp.k_wv_cont * e_v * rt45;
        const double tau_wv    = t_wvl + t_wvc;
        const double dtauwv_dT = (-2.5 * t_wvl - 4.5 * t_wvc) * inv_T;
        const double dtauwv_dq = am * (sp.k_wv_line * pf_wv * rt25 +
                                       sp.k_wv_cont * rt45 * (e_v + qvk * dev_dqv));

        const double xl_raw    = sp.c_t_liq * (rt - 1.0);
        const double xl        = Kokkos::max(-2.5, Kokkos::min(2.5, xl_raw));
        const double xl_act    = (xl_raw > -2.5 && xl_raw < 2.5) ? 1.0 : 0.0;
        const double k_liq     = sp.k_liq0 * Kokkos::exp(xl);
        const double tau_liq   = k_liq * qck * am;
        const double dtaul_dT  = xl_act * (-sp.c_t_liq * rt * inv_T) * tau_liq;
        const double dtaul_dqc = k_liq * am;

        const double tau_iabs  = sp.k_ice_abs * qik * am;
        const double tau_isca  = sp.k_ice_sca_eff * qik * am;
        const double tau_rabs  = sp.k_rain_abs * qrk * am;
        const double tau_rsca  = sp.k_rain_sca_eff * qrk * am;
        const double tau_sca   = tau_isca + tau_rsca;

        const double tau_raw   = sec_th * (tau_o2 + tau_wv + tau_liq + tau_iabs + tau_rabs + tau_sca);
        const double tau       = Kokkos::min(40.0, Kokkos::max(0.0, tau_raw));
        const double tau_act   = (tau_raw > 0.0 && tau_raw < 40.0) ? 1.0 : 0.0;

        const double den_w     = tau_raw + 1.0e-12;
        const double inv_dw    = 1.0 / den_w;
        const double omega     = (sec_th * tau_sca) * inv_dw;

        const double dt_raw_dT  = sec_th * (dtauo2_dT + dtauwv_dT + dtaul_dT) * dT_act;
        const double dt_raw_dqv = sec_th * dtauwv_dq * dqv_a;
        const double dt_raw_dqc = sec_th * dtaul_dqc * dqc_a;
        const double dt_raw_dqi = sec_th * ((sp.k_ice_abs + sp.k_ice_sca_eff) * am) * dqi_a;
        const double dt_raw_dqr = sec_th * ((sp.k_rain_abs + sp.k_rain_sca_eff) * am) * dqr_a;
        const double ds_raw_dqi = sec_th * (sp.k_ice_sca_eff * am) * dqi_a;
        const double ds_raw_dqr = sec_th * (sp.k_rain_sca_eff * am) * dqr_a;

        const double tr = Kokkos::exp(-tau);
        out.Tk         = Tk;
        out.dTk_dT     = dT_act;
        out.tr         = tr;
        out.omega      = omega;
        out.em         = (1.0 - omega) * (1.0 - tr);
        out.re         = omega * (1.0 - tr);

        out.dtau_dT    = tau_act * dt_raw_dT;
        out.dtau_dqv   = tau_act * dt_raw_dqv;
        out.dtau_dqc   = tau_act * dt_raw_dqc;
        out.dtau_dqi   = tau_act * dt_raw_dqi;
        out.dtau_dqr   = tau_act * dt_raw_dqr;

        out.domega_dT  = (-omega * dt_raw_dT) * inv_dw;
        out.domega_dqv = (-omega * dt_raw_dqv) * inv_dw;
        out.domega_dqc = (-omega * dt_raw_dqc) * inv_dw;
        out.domega_dqi = (ds_raw_dqi - omega * dt_raw_dqi) * inv_dw;
        out.domega_dqr = (ds_raw_dqr - omega * dt_raw_dqr) * inv_dw;
    }

    // Backward-compatible 4-field derivative helper (qr = 0)
    ECHO_INLINE static void eval_layer_optics_deriv(const MwChannelSpec& sp, double sec_th,
                                                    double T_raw, double qv_raw,
                                                    double qc_raw, double qi_raw,
                                                    double pf_raw, double am_raw,
                                                    LayerOpticsDeriv& out) {
        eval_layer_optics_allsky_deriv(sp, sec_th, T_raw, qv_raw, qc_raw, qi_raw, 0.0,
                                       pf_raw, am_raw, out);
    }

    // Zero-stack streaming 5-field all-sky forward microwave Tb [K] (incl. qr, 0 B stack arrays!)
    // Fetcher signature: fetch(int k, double& Tk, double& qvk, double& qck, double& qik, double& qrk, double& pfk, double& amk)
    template <typename FetcherAllSky>
    ECHO_INLINE static double eval_column_tb_allsky_stream(int ch,
                                                           int nz,
                                                           const FetcherAllSky& fetch,
                                                           double T_skin,
                                                           double zenith_deg,
                                                           double wind10_ms,
                                                           double land_mask,
                                                           double em_land_override = -1.0,
                                                           bool is_conical_v = false) {
        if (nz <= 0) return 250.0;
        const MwChannelSpec sp = get_channel_spec(ch);
        const double sec_th    = zenith_deg_to_secant(zenith_deg);
        const double ts        = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
        const double em_sfc    = eval_surface_emissivity(
            ch, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, is_conical_v);

        double tb_dn = kSpaceTempK;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Te = 0.0, trk = 0.0, emk = 0.0, rek = 0.0;
            eval_layer_optics_allsky(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Te, trk, emk, rek);
            tb_dn = trk * tb_dn + emk * Te + rek * kSpaceTempK;
        }

        double tb_up = em_sfc * ts + (1.0 - em_sfc) * tb_dn;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Te = 0.0, trk = 0.0, emk = 0.0, rek = 0.0;
            eval_layer_optics_allsky(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Te, trk, emk, rek);
            tb_up = trk * tb_up + emk * Te + rek * kSpaceTempK;
        }
        return tb_up;
    }

    // Zero-stack streaming 5-field all-sky forward Tb + exact reverse-mode AD Jacobian (incl. qr!)
    template <typename FetcherAllSky, typename BufAcc, typename JacWriterAllSky>
    ECHO_INLINE static double eval_column_tb_and_jacobian_allsky_stream(int ch,
                                                                        int nz,
                                                                        const FetcherAllSky& fetch,
                                                                        double T_skin,
                                                                        double zenith_deg,
                                                                        double wind10_ms,
                                                                        double land_mask,
                                                                        const BufAcc& buf,
                                                                        const JacWriterAllSky& jac_out,
                                                                        double& dT_skin_out,
                                                                        double em_land_override = -1.0,
                                                                        bool is_conical_v = false) {
        dT_skin_out = 0.0;
        if (nz <= 0) return 250.0;
        const MwChannelSpec sp = get_channel_spec(ch);
        const double sec_th    = zenith_deg_to_secant(zenith_deg);
        const double ts        = Kokkos::max(170.0, Kokkos::min(360.0, T_skin));
        const double dts_ds    = (T_skin > 170.0 && T_skin < 360.0) ? 1.0 : 0.0;
        double dem_dTs         = 0.0;
        const double em_sfc    = eval_surface_emissivity_deriv(
            ch, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, dem_dTs, is_conical_v);

        // Forward downwelling pass (storing input tb_dn per layer)
        double tb_dn = kSpaceTempK;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Te = 0.0, trk = 0.0, emk = 0.0, rek = 0.0;
            eval_layer_optics_allsky(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Te, trk, emk, rek);
            buf.set_dn(k, tb_dn);
            tb_dn = trk * tb_dn + emk * Te + rek * kSpaceTempK;
        }
        const double tb_dn_sfc = tb_dn;

        // Forward upwelling pass (storing input tb_up per layer)
        double tb_up = em_sfc * ts + (1.0 - em_sfc) * tb_dn_sfc;
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            double Te = 0.0, trk = 0.0, emk = 0.0, rek = 0.0;
            eval_layer_optics_allsky(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, Te, trk, emk, rek);
            buf.set_up(k, tb_up);
            tb_up = trk * tb_up + emk * Te + rek * kSpaceTempK;
        }
        const double tb_toa = tb_up;

        // Reverse upwelling pass (nz-1 down to 0)
        double adj_up = 1.0;
        for (int k = nz - 1; k >= 0; --k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_allsky_deriv(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, ld);
            const double src_k     = (1.0 - ld.omega) * ld.Tk + ld.omega * kSpaceTempK;
            const double adj_Te    = ld.em * adj_up;
            const double adj_tr    = (buf.get_up(k) - src_k) * adj_up;
            const double adj_tau   = -ld.tr * adj_tr;
            const double adj_omega = (1.0 - ld.tr) * (kSpaceTempK - ld.Tk) * adj_up;
            jac_out.add(k,
                        ld.dTk_dT * adj_Te + ld.dtau_dT * adj_tau + ld.domega_dT * adj_omega,
                        ld.dtau_dqv * adj_tau + ld.domega_dqv * adj_omega,
                        ld.dtau_dqc * adj_tau + ld.domega_dqc * adj_omega,
                        ld.dtau_dqi * adj_tau + ld.domega_dqi * adj_omega,
                        ld.dtau_dqr * adj_tau + ld.domega_dqr * adj_omega);
            adj_up = ld.tr * adj_up;
        }

        // Reverse surface emission + reflection (including exact d(em_sfc)/dT_skin!)
        dT_skin_out += (em_sfc * dts_ds + dem_dTs * (ts - tb_dn_sfc)) * adj_up;
        double adj_dn = (1.0 - em_sfc) * adj_up;

        // Reverse downwelling pass (0 up to nz-1)
        for (int k = 0; k < nz; ++k) {
            double Tk = 0.0, qvk = 0.0, qck = 0.0, qik = 0.0, qrk = 0.0, pfk = 0.0, amk = 0.0;
            fetch(k, Tk, qvk, qck, qik, qrk, pfk, amk);
            LayerOpticsDeriv ld{};
            eval_layer_optics_allsky_deriv(sp, sec_th, Tk, qvk, qck, qik, qrk, pfk, amk, ld);
            const double src_k     = (1.0 - ld.omega) * ld.Tk + ld.omega * kSpaceTempK;
            const double adj_Te    = ld.em * adj_dn;
            const double adj_tr    = (buf.get_dn(k) - src_k) * adj_dn;
            const double adj_tau   = -ld.tr * adj_tr;
            const double adj_omega = (1.0 - ld.tr) * (kSpaceTempK - ld.Tk) * adj_dn;
            jac_out.add(k,
                        ld.dTk_dT * adj_Te + ld.dtau_dT * adj_tau + ld.domega_dT * adj_omega,
                        ld.dtau_dqv * adj_tau + ld.domega_dqv * adj_omega,
                        ld.dtau_dqc * adj_tau + ld.domega_dqc * adj_omega,
                        ld.dtau_dqi * adj_tau + ld.domega_dqi * adj_omega,
                        ld.dtau_dqr * adj_tau + ld.domega_dqr * adj_omega);
            adj_dn = ld.tr * adj_dn;
        }

        return tb_toa;
    }

    // Backward-compatible 4-field streaming adapters (qr = 0, 0 B stack arrays)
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

    // Zero-stack streaming forward all-sky microwave brightness temperature Tb [K] (4-field wrapper, qr = 0)
    template <typename Fetcher>
    ECHO_INLINE static double eval_column_tb_stream(int ch,
                                                    int nz,
                                                    const Fetcher& fetch,
                                                    double T_skin,
                                                    double zenith_deg,
                                                    double wind10_ms,
                                                    double land_mask,
                                                    double em_land_override = -1.0,
                                                    bool is_conical_v = false) {
        const ZeroRainFetcherAdapter<Fetcher> adapter{fetch};
        return eval_column_tb_allsky_stream(
            ch, nz, adapter, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, is_conical_v);
    }

    // Zero-stack streaming forward Tb + exact reverse-mode AD Jacobian (4-field wrapper, qr = 0)
    template <typename Fetcher, typename BufAcc, typename JacWriter>
    ECHO_INLINE static double eval_column_tb_and_jacobian_stream(int ch,
                                                                 int nz,
                                                                 const Fetcher& fetch,
                                                                 double T_skin,
                                                                 double zenith_deg,
                                                                 double wind10_ms,
                                                                 double land_mask,
                                                                 const BufAcc& buf,
                                                                 const JacWriter& jac_out,
                                                                 double& dT_skin_out,
                                                                 double em_land_override = -1.0,
                                                                 bool is_conical_v = false) {
        const ZeroRainFetcherAdapter<Fetcher> f_adapter{fetch};
        const DropRainJacAdapter<JacWriter> j_adapter{jac_out};
        return eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, f_adapter, T_skin, zenith_deg, wind10_ms, land_mask,
            buf, j_adapter, dT_skin_out, em_land_override, is_conical_v);
    }

    // Standalone/host Jacobian containers and pointer-backed wrappers (4-field & 5-field all-sky)
    struct ColumnJacobian {
        double dT[kMaxLevels];
        double dqv[kMaxLevels];
        double dqc[kMaxLevels];
        double dqi[kMaxLevels];
        double dT_skin;
    };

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

    ECHO_INLINE static double eval_column_tb(int ch,
                                             int nz,
                                             const double* T_col,
                                             const double* qv_col,
                                             const double* qc_col,
                                             const double* qi_col,
                                             const double* pf_col,
                                             const double* air_m_col,
                                             double T_skin,
                                             double zenith_deg,
                                             double wind10_ms,
                                             double land_mask,
                                             double em_land_override = -1.0,
                                             bool is_conical_v = false) {
        if (nz <= 0 || nz > kMaxLevels) return 250.0;
        const PtrColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, pf_col, air_m_col};
        return eval_column_tb_stream(
            ch, nz, fetch, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, is_conical_v);
    }

    ECHO_INLINE static double eval_column_tb_allsky(int ch,
                                                    int nz,
                                                    const double* T_col,
                                                    const double* qv_col,
                                                    const double* qc_col,
                                                    const double* qi_col,
                                                    const double* qr_col,
                                                    const double* pf_col,
                                                    const double* air_m_col,
                                                    double T_skin,
                                                    double zenith_deg,
                                                    double wind10_ms,
                                                    double land_mask,
                                                    double em_land_override = -1.0,
                                                    bool is_conical_v = false) {
        if (nz <= 0 || nz > kMaxLevels) return 250.0;
        const PtrAllSkyColumnFetcher fetch{T_col, qv_col, qc_col, qi_col, qr_col, pf_col, air_m_col};
        return eval_column_tb_allsky_stream(
            ch, nz, fetch, T_skin, zenith_deg, wind10_ms, land_mask, em_land_override, is_conical_v);
    }

    // Host/standalone convenience wrapper (device kernels should use `eval_column_tb_and_jacobian_stream`)
    inline static double eval_column_tb_and_jacobian(int ch,
                                                     int nz,
                                                     const double* T_col,
                                                     const double* qv_col,
                                                     const double* qc_col,
                                                     const double* qi_col,
                                                     const double* pf_col,
                                                     const double* air_m_col,
                                                     double T_skin,
                                                     double zenith_deg,
                                                     double wind10_ms,
                                                     double land_mask,
                                                     ColumnJacobian& jac,
                                                     double em_land_override = -1.0,
                                                     bool is_conical_v = false) {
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
        return eval_column_tb_and_jacobian_stream(
            ch, nz, fetch, T_skin, zenith_deg, wind10_ms, land_mask,
            buf, writer, jac.dT_skin, em_land_override, is_conical_v);
    }

    // Host/standalone 5-field all-sky convenience wrapper (incl. qr)
    inline static double eval_column_tb_and_jacobian_allsky(int ch,
                                                            int nz,
                                                            const double* T_col,
                                                            const double* qv_col,
                                                            const double* qc_col,
                                                            const double* qi_col,
                                                            const double* qr_col,
                                                            const double* pf_col,
                                                            const double* air_m_col,
                                                            double T_skin,
                                                            double zenith_deg,
                                                            double wind10_ms,
                                                            double land_mask,
                                                            AllSkyColumnJacobian& jac,
                                                            double em_land_override = -1.0,
                                                            bool is_conical_v = false) {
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
        return eval_column_tb_and_jacobian_allsky_stream(
            ch, nz, fetch, T_skin, zenith_deg, wind10_ms, land_mask,
            buf, writer, jac.dT_skin, em_land_override, is_conical_v);
    }

    ECHO_INLINE static double eval_column_tlm(int nz,
                                              const ColumnJacobian& jac,
                                              const double* dT,
                                              const double* dqv,
                                              const double* dqc,
                                              const double* dqi,
                                              double dT_skin) {
        double dtb = jac.dT_skin * dT_skin;
        for (int k = 0; k < nz; ++k) {
            dtb += jac.dT[k] * dT[k] + jac.dqv[k] * dqv[k] +
                   jac.dqc[k] * dqc[k] + jac.dqi[k] * dqi[k];
        }
        return dtb;
    }

    ECHO_INLINE static double eval_column_tlm_allsky(int nz,
                                                     const AllSkyColumnJacobian& jac,
                                                     const double* dT,
                                                     const double* dqv,
                                                     const double* dqc,
                                                     const double* dqi,
                                                     const double* dqr,
                                                     double dT_skin) {
        double dtb = jac.dT_skin * dT_skin;
        for (int k = 0; k < nz; ++k) {
            dtb += jac.dT[k] * dT[k] + jac.dqv[k] * dqv[k] +
                   jac.dqc[k] * dqc[k] + jac.dqi[k] * dqi[k] +
                   ((dqr != nullptr) ? (jac.dqr[k] * dqr[k]) : 0.0);
        }
        return dtb;
    }

    ECHO_INLINE static void eval_column_adj(int nz,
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

    ECHO_INLINE static void eval_column_adj_allsky(int nz,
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
};

}  // namespace echo::sat
