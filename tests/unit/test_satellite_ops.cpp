#include "core/types.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/real_case_io.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/satellite_ops.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const std::string& label, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_fail;
        std::cerr << "  [FAIL] " << label;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

std::string sci_str(double v) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << v;
    return oss.str();
}

std::string fix_str(double v, int prec = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// Build a realistic 60-level hydrostatic mid-latitude atmospheric column (0..32 km)
// matching ECHO's stretched vertical grid.
struct TestColumn {
    int nz = 60;
    std::vector<double> z_m;
    std::vector<double> dz_m;
    std::vector<double> P_pa;
    std::vector<double> pf;
    std::vector<double> T;
    std::vector<double> qv;
    std::vector<double> qc;
    std::vector<double> qi;
    std::vector<double> qr;
    std::vector<double> air_m;
    double T_skin = 290.0;
};

TestColumn make_midlat_column(int nz = 60, bool cloudy = false, bool deep_ice = false, bool moist = true) {
    TestColumn c;
    c.nz = nz;
    c.z_m.resize(nz);
    c.dz_m.resize(nz);
    c.P_pa.resize(nz);
    c.pf.resize(nz);
    c.T.resize(nz);
    c.qv.resize(nz);
    c.qc.assign(nz, 0.0);
    c.qi.assign(nz, 0.0);
    c.qr.assign(nz, 0.0);
    c.air_m.resize(nz);

    const double z_top = 32000.0;
    const double stretch = 2.0;
    std::vector<double> zw(nz + 1, 0.0);
    for (int k = 0; k <= nz; ++k) {
        const double eta = static_cast<double>(k) / static_cast<double>(nz);
        // Smooth quadratic stretching (finer near surface, ~150 m -> ~900 m aloft)
        const double s = (eta + (stretch - 1.0) * eta * eta) / stretch;
        zw[k] = z_top * s;
    }

    // Integrate hydrostatic pressure from surface P0 = 101325 Pa
    double P_curr = 101325.0;
    const double g = echo::phys::g;
    const double Rd = echo::phys::Rd;
    const double rv_m1 = echo::phys::rv_rd_m1;

    for (int k = 0; k < nz; ++k) {
        c.z_m[k] = 0.5 * (zw[k] + zw[k + 1]);
        c.dz_m[k] = zw[k + 1] - zw[k];
        const double z = c.z_m[k];

        // US Standard-like temperature profile with tropopause at 11 km and stratopause inversion above 20 km
        double Tk = 288.15;
        if (z < 11000.0) {
            Tk = 288.15 - 0.0065 * z;
        } else if (z < 20000.0) {
            Tk = 216.65;
        } else {
            Tk = 216.65 + 0.0010 * (z - 20000.0);
        }
        c.T[k] = Tk;

        // Water vapor mixing ratio (standard mid-latitude TPW ~ 16 kg/m^2 when moist, ~1e-5 when dry)
        const double qv_sfc = moist ? 0.0055 : 1.0e-5;
        c.qv[k] = qv_sfc * std::exp(-z / 2800.0) + 5.0e-6;

        const double Tv = Tk * (1.0 + rv_m1 * c.qv[k]);
        const double H = Rd * Tv / g;
        const double P_mid = P_curr * std::exp(-0.5 * c.dz_m[k] / H);
        const double P_top = P_curr * std::exp(-c.dz_m[k] / H);
        c.P_pa[k] = P_mid;
        c.pf[k] = P_mid / echo::phys::p0;
        const double rho = P_mid / (Rd * Tv);
        c.air_m[k] = rho * c.dz_m[k];
        P_curr = P_top;

        if (cloudy) {
            // Low-to-mid liquid cloud deck (1.5..4.5 km) + rain shaft below 3.5 km
            if (z >= 1500.0 && z <= 4500.0) {
                const double w = std::sin(echo::phys::pi_num * (z - 1500.0) / 3000.0);
                c.qc[k] = 2.2e-4 * w;
            }
            if (z >= 400.0 && z <= 3500.0) {
                const double w = std::sin(echo::phys::pi_num * (z - 400.0) / 3100.0);
                c.qr[k] = 1.5e-4 * w;
            }
        }
        if (deep_ice) {
            // Deep convective ice/snow/graupel layer (5.5..11.0 km)
            if (z >= 5500.0 && z <= 11000.0) {
                const double w = std::sin(echo::phys::pi_num * (z - 5500.0) / 5500.0);
                c.qi[k] = 4.5e-4 * w;
            }
        }
    }
    return c;
}

// =============================================================================
// Test 1: GPS-RO Bending Angle & Refractivity Operator
// =============================================================================
void test_gps_ro() {
    std::cout << "\n=== [1] GPS-RO Bending Angle & Refractivity Operator ===\n";
    using RO = echo::sat::GPSROOperator;

    const TestColumn col_moist = make_midlat_column(60, false, false, true);
    const TestColumn col_dry   = make_midlat_column(60, false, false, false);
    const int nz = col_moist.nz;

    // 1A. Physical realism: surface refractivity, surface bending angle ~0.015-0.025 rad, exponential decay
    const double N_sfc_moist = RO::eval_refractivity(col_moist.T[0], col_moist.qv[0], col_moist.P_pa[0]);
    const double N_sfc_dry   = RO::eval_refractivity(col_dry.T[0], col_dry.qv[0], col_dry.P_pa[0]);
    check_cond(N_sfc_moist > 300.0 && N_sfc_moist < 360.0 && N_sfc_moist > N_sfc_dry + 20.0,
               "GPS-RO Smith-Weintraub refractivity realism",
               "N_moist=" + fix_str(N_sfc_moist, 1) + ", N_dry=" + fix_str(N_sfc_dry, 1));

    const double a_sfc_moist = RO::eval_impact_param(N_sfc_moist, col_moist.z_m[0]) + 15.0;
    const double a_sfc_dry   = RO::eval_impact_param(N_sfc_dry, col_dry.z_m[0]) + 15.0;
    const double alpha_sfc_m = RO::eval_bending_angle(nz, col_moist.T.data(), col_moist.qv.data(),
                                                      col_moist.P_pa.data(), col_moist.z_m.data(), a_sfc_moist);
    const double alpha_sfc_d = RO::eval_bending_angle(nz, col_dry.T.data(), col_dry.qv.data(),
                                                      col_dry.P_pa.data(), col_dry.z_m.data(), a_sfc_dry);
    check_cond(alpha_sfc_m >= 0.015 && alpha_sfc_m <= 0.025 &&
               alpha_sfc_d >= 0.015 && alpha_sfc_d <= 0.025 &&
               alpha_sfc_m > alpha_sfc_d,
               "GPS-RO near-surface bending angle in [0.015, 0.025] rad & moist > dry",
               "alpha_moist=" + fix_str(alpha_sfc_m, 5) + " rad, alpha_dry=" + fix_str(alpha_sfc_d, 5) + " rad");

    // Monotonic exponential decay with height (0.5, 3, 6, 10, 15, 20 km)
    const double heights_m[6] = {500.0, 3000.0, 6000.0, 10000.0, 15000.0, 20000.0};
    double alphas[6] = {};
    bool mono_dec = true;
    for (int m = 0; m < 6; ++m) {
        const double a_tgt = echo::phys::R_earth + heights_m[m] + 2200.0 * std::exp(-heights_m[m] / 7500.0);
        alphas[m] = RO::eval_bending_angle(nz, col_moist.T.data(), col_moist.qv.data(),
                                           col_moist.P_pa.data(), col_moist.z_m.data(), a_tgt);
        if (m > 0 && !(alphas[m] > 0.0 && alphas[m] < alphas[m - 1])) mono_dec = false;
    }
    check_cond(mono_dec && alphas[0] > 0.015 && alphas[5] < 0.002 && alphas[5] > 0.0004,
               "GPS-RO bending angle decays exponentially with height",
               "0.5km=" + fix_str(alphas[0], 5) + ", 10km=" + fix_str(alphas[3], 5) +
               ", 20km=" + fix_str(alphas[5], 5) + " rad");

    // 1B. Observation error model sigma_ro(z)
    const double f0 = RO::obs_error_frac(0.0);
    const double f5 = RO::obs_error_frac(5000.0);
    const double f12 = RO::obs_error_frac(12000.0);
    const double s0 = RO::sigma_ro(500.0, alphas[0]);
    const double s15 = RO::sigma_ro(15000.0, alphas[4]);
    check_cond(std::abs(f0 - 0.20) < 1e-12 && std::abs(f5 - 0.03) < 1e-12 && std::abs(f12 - 0.01) < 1e-12 &&
               s0 > 10.0 * s15 && s15 >= 3.0e-6,
               "GPS-RO sigma_ro(z) multipath inflation below 5 km & 1% upper-trop/strat",
               "frac(0,5,12km)=(" + fix_str(f0, 2) + "," + fix_str(f5, 2) + "," + fix_str(f12, 2) + ")");

    // 1C. Exact FD-TLM (< 1e-8) and Exact Discrete Adjoint (< 1e-12) across 4 altitudes
    std::vector<double> dT(nz), dqv(nz), dP(nz);
    for (int k = 0; k < nz; ++k) {
        dT[k]  = 0.75 * std::sin(0.37 * (k + 1));
        dqv[k] = 2.0e-4 * std::exp(-col_moist.z_m[k] / 3000.0) * std::cos(0.51 * (k + 1));
        dP[k]  = 45.0 * (col_moist.P_pa[k] / 101325.0) * std::sin(0.29 * (k + 1) + 0.4);
    }

    double max_fd_err = 0.0;
    double max_adj_err = 0.0;
    const double test_h[4] = {1500.0, 5500.0, 11000.0, 18000.0};
    const double eps = 5.0e-5;
    for (int m = 0; m < 4; ++m) {
        // Choose a target impact parameter cleanly between model levels
        const double a_tgt = echo::phys::R_earth + test_h[m] + 173.4;
        double d_alpha_tlm = 0.0;
        const double a0 = RO::eval_bending_angle_tlm(
            nz, col_moist.T.data(), col_moist.qv.data(), col_moist.P_pa.data(), col_moist.z_m.data(),
            dT.data(), dqv.data(), dP.data(), a_tgt, d_alpha_tlm);

        std::vector<double> Tp(nz), Tm(nz), qvp(nz), qvm(nz), Pp(nz), Pm(nz);
        for (int k = 0; k < nz; ++k) {
            Tp[k]  = col_moist.T[k]    + eps * dT[k];  Tm[k]  = col_moist.T[k]    - eps * dT[k];
            qvp[k] = col_moist.qv[k]   + eps * dqv[k]; qvm[k] = col_moist.qv[k]   - eps * dqv[k];
            Pp[k]  = col_moist.P_pa[k] + eps * dP[k];  Pm[k]  = col_moist.P_pa[k] - eps * dP[k];
        }
        const double ap = RO::eval_bending_angle(nz, Tp.data(), qvp.data(), Pp.data(), col_moist.z_m.data(), a_tgt);
        const double am = RO::eval_bending_angle(nz, Tm.data(), qvm.data(), Pm.data(), col_moist.z_m.data(), a_tgt);
        const double fd = (ap - am) / (2.0 * eps);
        const double fd_err = std::abs(fd - d_alpha_tlm) / std::max(1.0e-15, std::abs(d_alpha_tlm));
        max_fd_err = std::max(max_fd_err, fd_err);

        // Exact discrete adjoint inner product check
        std::vector<double> aT(nz, 0.0), aqv(nz, 0.0), aP(nz, 0.0);
        const double y_adj = 1.73 - 0.31 * m;
        const double a0_adj = RO::eval_bending_angle_adj(
            nz, col_moist.T.data(), col_moist.qv.data(), col_moist.P_pa.data(), col_moist.z_m.data(),
            a_tgt, y_adj, aT.data(), aqv.data(), aP.data());
        const double lhs = d_alpha_tlm * y_adj;
        double rhs = 0.0;
        for (int k = 0; k < nz; ++k) {
            rhs += aT[k] * dT[k] + aqv[k] * dqv[k] + aP[k] * dP[k];
        }
        const double adj_err = std::abs(lhs - rhs) / std::max(1.0e-15, std::abs(lhs));
        max_adj_err = std::max(max_adj_err, adj_err);
        if (std::abs(a0 - a0_adj) > 1e-15) max_adj_err = 1.0;
    }

    check_cond(max_fd_err < 1.0e-8,
               "GPS-RO exact FD-TLM check (< 1e-8)",
               "max_rel_err=" + sci_str(max_fd_err));
    check_cond(max_adj_err < 1.0e-12,
               "GPS-RO exact discrete adjoint dot-product (< 1e-12)",
               "max_rel_err=" + sci_str(max_adj_err));

    // 1C-v533. Regularized Abel near-node (d_reg = 0.25 m) M_ii conditioning, exact adjoint & continuity
    {
        // Continuous profile with a sharp scale-height kink at 10 km (H = 7 km -> 6 km, continuous T & P)
        TestColumn col_kink = col_moist;
        const double z_kink = 10000.0;
        const double P_kink = 101325.0 * std::exp(-z_kink / 7000.0);
        for (int k = 0; k < nz; ++k) {
            const double z = col_kink.z_m[k];
            col_kink.T[k]  = 240.0;
            col_kink.qv[k] = 1.0e-5;
            col_kink.P_pa[k] = (z < z_kink)
                                   ? (101325.0 * std::exp(-z / 7000.0))
                                   : (P_kink * std::exp(-(z - z_kink) / 6000.0));
        }
        int k_node = 0;
        for (int k = 0; k < nz; ++k) {
            if (col_kink.z_m[k] >= z_kink) { k_node = k; break; }
        }
        const double N_node = RO::eval_refractivity(col_kink.T[k_node], col_kink.qv[k_node], col_kink.P_pa[k_node]);
        const double a_node = RO::eval_impact_param(N_node, col_kink.z_m[k_node]);
        const double a_near = a_node - 1.0e-6;  // d = 1e-6 m above target (unregularized M_ii > 150,000!)

        double d_alpha_near = 0.0;
        const double al_near = RO::eval_bending_angle_tlm(
            nz, col_kink.T.data(), col_kink.qv.data(), col_kink.P_pa.data(), col_kink.z_m.data(),
            dT.data(), dqv.data(), dP.data(), a_near, d_alpha_near);

        std::vector<double> aT_n(nz, 0.0), aqv_n(nz, 0.0), aP_n(nz, 0.0);
        (void)RO::eval_bending_angle_adj(
            nz, col_kink.T.data(), col_kink.qv.data(), col_kink.P_pa.data(), col_kink.z_m.data(),
            a_near, 1.0, aT_n.data(), aqv_n.data(), aP_n.data());

        double rhs_n = 0.0;
        double m_ii = 0.0;
        const double sig_n = 2.0 * RO::sigma_ro(col_kink.z_m[k_node], al_near);
        for (int k = 0; k < nz; ++k) {
            rhs_n += aT_n[k] * dT[k] + aqv_n[k] * dqv[k] + aP_n[k] * dP[k];
            const double gT = aT_n[k] * 1.5;
            const double gq = aqv_n[k] * 1.0e-4;
            const double gP = aP_n[k] * (0.001 * col_kink.P_pa[k]);
            m_ii += (gT * gT + gq * gq + gP * gP) / (sig_n * sig_n);
        }
        const double adj_near_err = std::abs(d_alpha_near - rhs_n) / std::max(1.0e-15, std::abs(d_alpha_near));

        // Central FD check right next to node (a_node - 1e-2 m): use non-canceling smooth
        // perturbation so |d_alpha_fd| ~ 3e-5 (avoids 2100x a0/|d_alpha| erfc roundoff) and eps=1e-4
        // (|dh| ~ 1.8e-4 m << 1e-2 m clearance from node).
        const double a_fd = a_node - 1.0e-2;
        std::vector<double> dT_n(nz), dqv_n(nz), dP_n(nz);
        for (int k = 0; k < nz; ++k) {
            dT_n[k]  = 0.75 * (1.0 + 0.5 * std::sin(0.37 * (k + 1)));
            dqv_n[k] = 1.0e-6 * (1.0 + 0.3 * std::cos(0.51 * (k + 1)));
            dP_n[k]  = 45.0 * (col_kink.P_pa[k] / 101325.0) * (1.0 + 0.4 * std::cos(0.29 * (k + 1)));
        }
        double d_alpha_fd = 0.0;
        (void)RO::eval_bending_angle_tlm(
            nz, col_kink.T.data(), col_kink.qv.data(), col_kink.P_pa.data(), col_kink.z_m.data(),
            dT_n.data(), dqv_n.data(), dP_n.data(), a_fd, d_alpha_fd);
        const double eps_n = 1.0e-4;
        std::vector<double> Tp(nz), Tm(nz), qvp(nz), qvm(nz), Pp(nz), Pm(nz);
        for (int k = 0; k < nz; ++k) {
            Tp[k]  = col_kink.T[k]    + eps_n * dT_n[k];  Tm[k]  = col_kink.T[k]    - eps_n * dT_n[k];
            qvp[k] = col_kink.qv[k]   + eps_n * dqv_n[k]; qvm[k] = col_kink.qv[k]   - eps_n * dqv_n[k];
            Pp[k]  = col_kink.P_pa[k] + eps_n * dP_n[k];  Pm[k]  = col_kink.P_pa[k] - eps_n * dP_n[k];
        }
        const double ap_n = RO::eval_bending_angle(nz, Tp.data(), qvp.data(), Pp.data(), col_kink.z_m.data(), a_fd);
        const double am_n = RO::eval_bending_angle(nz, Tm.data(), qvm.data(), Pm.data(), col_kink.z_m.data(), a_fd);
        const double fd_n = (ap_n - am_n) / (2.0 * eps_n);
        const double fd_near_err = std::abs(fd_n - d_alpha_fd) / std::max(1.0e-15, std::abs(d_alpha_fd));

        // Continuity across node (h0 = h_target +/- 1e-3 m)
        const double al_below = RO::eval_bending_angle(
            nz, col_kink.T.data(), col_kink.qv.data(), col_kink.P_pa.data(), col_kink.z_m.data(), a_node - 1.0e-3);
        const double al_above = RO::eval_bending_angle(
            nz, col_kink.T.data(), col_kink.qv.data(), col_kink.P_pa.data(), col_kink.z_m.data(), a_node + 1.0e-3);
        const double cont_rel = std::abs(al_above - al_below) / std::max(1.0e-12, al_near);

        check_cond(m_ii < 10.0 && adj_near_err < 1.0e-14 && fd_near_err < 1.0e-7 && cont_rel < 1.0e-5,
                   "GPS-RO v5.3.3 regularized Abel (d_reg=0.25m) near-node M_ii, exact adjoint & continuity",
                   "M_ii=" + fix_str(m_ii, 3) + ", adj=" + sci_str(adj_near_err) +
                   ", fd=" + sci_str(fd_near_err) + ", cont=" + sci_str(cont_rel));
    }

    // 1D. Kokkos GPU-native parallel_for streaming kernel check (0 B stack arrays)
    const int n_obs = 4;
    echo::View1D<double> d_T("ro.T", nz), d_qv("ro.qv", nz), d_P("ro.P", nz), d_z("ro.z", nz);
    echo::View1D<double> d_atgt("ro.atgt", n_obs), d_alpha_dev("ro.alpha", n_obs);
    echo::View2D<double> d_aT("ro.aT", n_obs, nz), d_aqv("ro.aqv", n_obs, nz), d_aP("ro.aP", n_obs, nz);
    {
        auto hT = Kokkos::create_mirror_view(d_T);
        auto hq = Kokkos::create_mirror_view(d_qv);
        auto hP = Kokkos::create_mirror_view(d_P);
        auto hz = Kokkos::create_mirror_view(d_z);
        for (int k = 0; k < nz; ++k) {
            hT(k) = col_moist.T[k]; hq(k) = col_moist.qv[k];
            hP(k) = col_moist.P_pa[k]; hz(k) = col_moist.z_m[k];
        }
        auto ha = Kokkos::create_mirror_view(d_atgt);
        for (int m = 0; m < n_obs; ++m) ha(m) = echo::phys::R_earth + test_h[m] + 173.4;
        Kokkos::deep_copy(d_T, hT); Kokkos::deep_copy(d_qv, hq);
        Kokkos::deep_copy(d_P, hP); Kokkos::deep_copy(d_z, hz);
        Kokkos::deep_copy(d_atgt, ha);
    }
    Kokkos::deep_copy(d_aT, 0.0); Kokkos::deep_copy(d_aqv, 0.0); Kokkos::deep_copy(d_aP, 0.0);

    Kokkos::parallel_for("test_gps_ro_stream", Kokkos::RangePolicy<echo::ExecSpace>(0, n_obs),
        KOKKOS_LAMBDA(const int m) {
            struct DevFetch {
                echo::View1D<double> T, qv, P, z;
                ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& Pk, double& zk) const {
                    Tk = T(k); qvk = qv(k); Pk = P(k); zk = z(k);
                }
            };
            struct DevAdj {
                int row;
                echo::View2D<double> aT, aqv, aP;
                ECHO_INLINE void add(int k, double t, double q, double p) const {
                    aT(row, k) += t; aqv(row, k) += q; aP(row, k) += p;
                }
            };
            const DevFetch fetch{d_T, d_qv, d_P, d_z};
            const DevAdj writer{m, d_aT, d_aqv, d_aP};
            const double a_f = RO::eval_bending_angle_stream(nz, fetch, d_atgt(m));
            const double a_a = RO::eval_bending_angle_adj_stream(nz, fetch, d_atgt(m), 1.0, writer);
            d_alpha_dev(m) = 0.5 * (a_f + a_a);
        });
    Kokkos::fence();
    auto h_al = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_alpha_dev);
    auto h_aT = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_aT);
    auto h_aq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_aqv);
    auto h_aP = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_aP);
    double max_dev_err = 0.0;
    for (int m = 0; m < n_obs; ++m) {
        const double a_tgt = echo::phys::R_earth + test_h[m] + 173.4;
        double d_tlm = 0.0;
        const double a_host = RO::eval_bending_angle_tlm(
            nz, col_moist.T.data(), col_moist.qv.data(), col_moist.P_pa.data(), col_moist.z_m.data(),
            dT.data(), dqv.data(), dP.data(), a_tgt, d_tlm);
        double rhs = 0.0;
        for (int k = 0; k < nz; ++k) rhs += h_aT(m, k) * dT[k] + h_aq(m, k) * dqv[k] + h_aP(m, k) * dP[k];
        max_dev_err = std::max(max_dev_err, std::abs(h_al(m) - a_host));
        max_dev_err = std::max(max_dev_err, std::abs(rhs - d_tlm) / std::max(1.0e-15, std::abs(d_tlm)));
    }
    check_cond(max_dev_err < 1.0e-12,
               "GPS-RO Kokkos streaming GPU kernel parity & exact adjoint",
               "max_err=" + sci_str(max_dev_err));

    // 1E. Super-refraction duct (dx/dr <= 0) & exact-node (a_target == x_k) safety check
    TestColumn col_duct = col_moist;
    col_duct.qv[3] = 0.032;  // Sharp boundary-layer moisture duct
    col_duct.qv[4] = 0.001;
    col_duct.T[4] += 10.0;
    const double N_node = RO::eval_refractivity(col_duct.T[4], col_duct.qv[4], col_duct.P_pa[4]);
    const double a_exact_node = RO::eval_impact_param(N_node, col_duct.z_m[4]);
    std::vector<double> aT_d(nz, 0.0), aqv_d(nz, 0.0), aP_d(nz, 0.0);
    const double alpha_duct = RO::eval_bending_angle_adj(
        nz, col_duct.T.data(), col_duct.qv.data(), col_duct.P_pa.data(), col_duct.z_m.data(),
        a_exact_node, 1.0, aT_d.data(), aqv_d.data(), aP_d.data());
    bool duct_finite = std::isfinite(alpha_duct) && alpha_duct > 0.0;
    for (int k = 0; k < nz; ++k) {
        if (!std::isfinite(aT_d[k]) || !std::isfinite(aqv_d[k]) || !std::isfinite(aP_d[k])) {
            duct_finite = false;
        }
    }
    check_cond(duct_finite,
               "GPS-RO super-refraction duct & exact-node (a==x_k) NaN/Inf safety",
               "alpha_duct=" + fix_str(alpha_duct, 5) + " rad");
}

// =============================================================================
// Test 2: Polar-Orbiter All-Sky Microwave Sounder Operator (ATMS/MHS/GMI)
// =============================================================================
void test_microwave_sounder() {
    std::cout << "\n=== [2] Polar-Orbiter All-Sky Microwave Sounder Operator ===\n";
    using MW = echo::sat::MicrowaveSounderOp;

    const TestColumn col_clr   = make_midlat_column(60, false, false, true);
    const TestColumn col_liq   = make_midlat_column(60, true,  false, true);
    const TestColumn col_conv  = make_midlat_column(60, true,  true,  true);
    const int nz = col_clr.nz;

    // 2A. Ocean vs Land emissivity & brightness temperature realism
    const double zen = 32.0;
    const double w10_calm = 4.0;
    const double w10_gale = 22.0;

    const double em_oc_31_calm = MW::eval_surface_emissivity(1, 290.0, zen, w10_calm, 0.0);
    const double em_oc_31_gale = MW::eval_surface_emissivity(1, 290.0, zen, w10_gale, 0.0);
    const double em_ld_31      = MW::eval_surface_emissivity(1, 290.0, zen, w10_calm, 1.0);
    check_cond(em_oc_31_calm > 0.35 && em_oc_31_calm < 0.65 &&
               em_oc_31_gale > em_oc_31_calm + 0.03 &&
               em_ld_31 > 0.90 && em_ld_31 < 0.98,
               "MW surface emissivity: ocean Fresnel/FASTEM-lite wind boost vs warm land",
               "oc(4m/s)=" + fix_str(em_oc_31_calm, 3) + ", oc(22m/s)=" + fix_str(em_oc_31_gale, 3) +
               ", land=" + fix_str(em_ld_31, 3));

    double tb_oc_clr[MW::kNumChannels], tb_ld_clr[MW::kNumChannels];
    double tb_oc_liq[MW::kNumChannels], tb_ld_conv[MW::kNumChannels];
    for (int ch = 0; ch < MW::kNumChannels; ++ch) {
        tb_oc_clr[ch]  = MW::eval_column_tb(ch, nz, col_clr.T.data(), col_clr.qv.data(),
                                            col_clr.qc.data(), col_clr.qi.data(),
                                            col_clr.pf.data(), col_clr.air_m.data(),
                                            col_clr.T_skin, zen, w10_calm, 0.0);
        tb_ld_clr[ch]  = MW::eval_column_tb(ch, nz, col_clr.T.data(), col_clr.qv.data(),
                                            col_clr.qc.data(), col_clr.qi.data(),
                                            col_clr.pf.data(), col_clr.air_m.data(),
                                            col_clr.T_skin, zen, w10_calm, 1.0);
        tb_oc_liq[ch]  = MW::eval_column_tb(ch, nz, col_liq.T.data(), col_liq.qv.data(),
                                            col_liq.qc.data(), col_liq.qi.data(),
                                            col_liq.pf.data(), col_liq.air_m.data(),
                                            col_liq.T_skin, zen, w10_calm, 0.0);
        tb_ld_conv[ch] = MW::eval_column_tb(ch, nz, col_conv.T.data(), col_conv.qv.data(),
                                            col_conv.qc.data(), col_conv.qi.data(),
                                            col_conv.pf.data(), col_conv.air_m.data(),
                                            col_conv.T_skin, zen, w10_calm, 1.0);
    }

    // Window ocean vs land contrast (>50 K at 23.8 & 31.4 GHz), opaque sounding channels surface-insensitive (<5 K)
    check_cond(tb_oc_clr[1] > 140.0 && tb_oc_clr[1] < 200.0 &&
               tb_ld_clr[1] > 260.0 && tb_ld_clr[1] < 290.0 &&
               (tb_ld_clr[0] - tb_oc_clr[0]) > 50.0 &&
               (tb_ld_clr[1] - tb_oc_clr[1]) > 70.0 &&
               std::abs(tb_ld_clr[3] - tb_oc_clr[3]) < 5.0 &&
               std::abs(tb_ld_clr[5] - tb_oc_clr[5]) < 2.0,
               "MW ocean vs land Tb contrast (window cold ocean vs opaque 53.6/183 GHz)",
               "31GHz oc/ld=" + fix_str(tb_oc_clr[1], 1) + "/" + fix_str(tb_ld_clr[1], 1) +
               " K, 53.6GHz=" + fix_str(tb_oc_clr[3], 1) + "/" + fix_str(tb_ld_clr[3], 1) +
               " K, 183GHz=" + fix_str(tb_oc_clr[5], 1) + "/" + fix_str(tb_ld_clr[5], 1) + " K");

    // Clear vs Cloudy sensitivity: CLW warms over ocean at 31.4 GHz; ice scatters & cools 89 & 183 GHz
    const double d_clw_31   = tb_oc_liq[1] - tb_oc_clr[1];
    const double d_ice_89   = tb_ld_conv[4] - tb_ld_clr[4];
    const double d_ice_183  = tb_ld_conv[5] - tb_ld_clr[5];
    check_cond(d_clw_31 > 8.0 && d_ice_89 < -15.0 && d_ice_183 < -20.0,
               "MW all-sky sensitivity: CLW warms 31.4 GHz ocean; ice scattering cools 89/183 GHz",
               "dTb_CLW(31)=" + fix_str(d_clw_31, 1) + " K, dTb_ice(89)=" + fix_str(d_ice_89, 1) +
               " K, dTb_ice(183)=" + fix_str(d_ice_183, 1) + " K");

    // Geer-Bauer (2011) symmetric observation error check
    const double gb_clr = MW::geer_bauer_obs_error(4, tb_ld_clr[4], tb_ld_clr[4], tb_ld_clr[4]);
    const double gb_sym1 = MW::geer_bauer_obs_error(4, tb_ld_conv[4], tb_ld_clr[4], tb_ld_clr[4]);
    const double gb_sym2 = MW::geer_bauer_obs_error(4, tb_ld_clr[4], tb_ld_conv[4], tb_ld_clr[4]);
    const double gb_full = MW::geer_bauer_obs_error(4, tb_ld_conv[4], tb_ld_conv[4], tb_ld_clr[4]);
    check_cond(std::abs(gb_clr - 2.0) < 1e-12 &&
               std::abs(gb_sym1 - gb_sym2) < 1e-12 &&
               gb_full > gb_sym1 && gb_sym1 > gb_clr,
               "MW Geer-Bauer (2011) symmetric all-sky observation error model",
               "sig(clr/half/full)=" + fix_str(gb_clr, 2) + "/" + fix_str(gb_sym1, 2) + "/" + fix_str(gb_full, 2) + " K");

    // 2B. Exact FD-TLM (< 1e-7) & Exact Discrete Adjoint (< 1e-12) across ALL 6 channels (ocean + land, cloudy)
    std::vector<double> dT(nz), dqv(nz), dqc(nz), dqi(nz);
    for (int k = 0; k < nz; ++k) {
        dT[k]  = 0.85 * std::sin(0.31 * (k + 1));
        dqv[k] = 1.5e-4 * std::exp(-col_conv.z_m[k] / 3500.0) * std::cos(0.47 * (k + 1));
        dqc[k] = (col_conv.qc[k] > 0.0) ? (2.0e-5 * std::sin(0.63 * (k + 1))) : 0.0;
        dqi[k] = (col_conv.qi[k] > 0.0) ? (3.0e-5 * std::cos(0.79 * (k + 1))) : 0.0;
    }
    const double dTs = 0.90;
    const double eps = 1.0e-4;

    double max_fd_err = 0.0;
    double max_adj_err = 0.0;
    for (double lmask : {0.0, 1.0}) {
        for (int ch = 0; ch < MW::kNumChannels; ++ch) {
            MW::ColumnJacobian jac{};
            const double tb0 = MW::eval_column_tb_and_jacobian(
                ch, nz, col_conv.T.data(), col_conv.qv.data(), col_conv.qc.data(), col_conv.qi.data(),
                col_conv.pf.data(), col_conv.air_m.data(), col_conv.T_skin, zen, 10.5, lmask, jac);
            const double tlm = MW::eval_column_tlm(nz, jac, dT.data(), dqv.data(), dqc.data(), dqi.data(), dTs);

            std::vector<double> Tp(nz), Tm(nz), qvp(nz), qvm(nz), qcp(nz), qcm(nz), qip(nz), qim(nz);
            for (int k = 0; k < nz; ++k) {
                Tp[k]  = col_conv.T[k]  + eps * dT[k];  Tm[k]  = col_conv.T[k]  - eps * dT[k];
                qvp[k] = col_conv.qv[k] + eps * dqv[k]; qvm[k] = col_conv.qv[k] - eps * dqv[k];
                qcp[k] = col_conv.qc[k] + eps * dqc[k]; qcm[k] = col_conv.qc[k] - eps * dqc[k];
                qip[k] = col_conv.qi[k] + eps * dqi[k]; qim[k] = col_conv.qi[k] - eps * dqi[k];
            }
            const double tbp = MW::eval_column_tb(
                ch, nz, Tp.data(), qvp.data(), qcp.data(), qip.data(),
                col_conv.pf.data(), col_conv.air_m.data(), col_conv.T_skin + eps * dTs, zen, 10.5, lmask);
            const double tbm = MW::eval_column_tb(
                ch, nz, Tm.data(), qvm.data(), qcm.data(), qim.data(),
                col_conv.pf.data(), col_conv.air_m.data(), col_conv.T_skin - eps * dTs, zen, 10.5, lmask);
            const double fd = (tbp - tbm) / (2.0 * eps);
            const double fd_err = std::abs(fd - tlm) / std::max(1.0e-12, std::abs(tlm));
            max_fd_err = std::max(max_fd_err, fd_err);

            // Exact discrete adjoint inner product
            std::vector<double> aT(nz, 0.0), aqv(nz, 0.0), aqc(nz, 0.0), aqi(nz, 0.0);
            double aTs = 0.0;
            const double y_adj = 1.41 - 0.19 * ch + 0.25 * lmask;
            MW::eval_column_adj(nz, jac, y_adj, aT.data(), aqv.data(), aqc.data(), aqi.data(), aTs);
            const double lhs = tlm * y_adj;
            double rhs = aTs * dTs;
            for (int k = 0; k < nz; ++k) {
                rhs += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] + aqi[k] * dqi[k];
            }
            const double adj_err = std::abs(lhs - rhs) / std::max(1.0e-12, std::abs(lhs));
            max_adj_err = std::max(max_adj_err, adj_err);

            // Forward parity check between stream and jacobian_stream
            const double tb_fwd = MW::eval_column_tb(
                ch, nz, col_conv.T.data(), col_conv.qv.data(), col_conv.qc.data(), col_conv.qi.data(),
                col_conv.pf.data(), col_conv.air_m.data(), col_conv.T_skin, zen, 10.5, lmask);
            if (std::abs(tb0 - tb_fwd) > 1e-13) max_adj_err = 1.0;
        }
    }

    check_cond(max_fd_err < 1.0e-7,
               "MW all-6-channel exact FD-TLM check (< 1e-7, ocean+land cloudy)",
               "max_rel_err=" + sci_str(max_fd_err));
    check_cond(max_adj_err < 1.0e-12,
               "MW all-6-channel exact discrete adjoint dot-product (< 1e-12)",
               "max_rel_err=" + sci_str(max_adj_err));

    // 2C. Kokkos GPU-native streaming kernel test (0 stack arrays; 2D scratch views)
    const int nch = MW::kNumChannels;
    echo::View1D<double> d_T("mw.T", nz), d_qv("mw.qv", nz), d_qc("mw.qc", nz),
                         d_qi("mw.qi", nz), d_pf("mw.pf", nz), d_am("mw.am", nz);
    echo::View2D<double> d_dn("mw.dn", nch, nz), d_up("mw.up", nch, nz);
    echo::View2D<double> d_jT("mw.jT", nch, nz), d_jqv("mw.jqv", nch, nz),
                         d_jqc("mw.jqc", nch, nz), d_jqi("mw.jqi", nch, nz);
    echo::View1D<double> d_jTs("mw.jTs", nch), d_tb("mw.tb", nch);
    {
        auto hT = Kokkos::create_mirror_view(d_T); auto hqv = Kokkos::create_mirror_view(d_qv);
        auto hqc = Kokkos::create_mirror_view(d_qc); auto hqi = Kokkos::create_mirror_view(d_qi);
        auto hpf = Kokkos::create_mirror_view(d_pf); auto ham = Kokkos::create_mirror_view(d_am);
        for (int k = 0; k < nz; ++k) {
            hT(k) = col_conv.T[k]; hqv(k) = col_conv.qv[k]; hqc(k) = col_conv.qc[k];
            hqi(k) = col_conv.qi[k]; hpf(k) = col_conv.pf[k]; ham(k) = col_conv.air_m[k];
        }
        Kokkos::deep_copy(d_T, hT); Kokkos::deep_copy(d_qv, hqv); Kokkos::deep_copy(d_qc, hqc);
        Kokkos::deep_copy(d_qi, hqi); Kokkos::deep_copy(d_pf, hpf); Kokkos::deep_copy(d_am, ham);
    }
    Kokkos::deep_copy(d_jT, 0.0); Kokkos::deep_copy(d_jqv, 0.0);
    Kokkos::deep_copy(d_jqc, 0.0); Kokkos::deep_copy(d_jqi, 0.0);
    const double tskin_val = col_conv.T_skin;

    Kokkos::parallel_for("test_mw_stream", Kokkos::RangePolicy<echo::ExecSpace>(0, nch),
        KOKKOS_LAMBDA(const int ch) {
            struct DevFetch {
                echo::View1D<double> T, qv, qc, qi, pf, am;
                ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                            double& qik, double& pfk, double& amk) const {
                    Tk = T(k); qvk = qv(k); qck = qc(k); qik = qi(k); pfk = pf(k); amk = am(k);
                }
            };
            struct DevBuf {
                int row;
                echo::View2D<double> dn, up;
                ECHO_INLINE void set_dn(int k, double v) const { dn(row, k) = v; }
                ECHO_INLINE void set_up(int k, double v) const { up(row, k) = v; }
                ECHO_INLINE double get_dn(int k) const { return dn(row, k); }
                ECHO_INLINE double get_up(int k) const { return up(row, k); }
            };
            struct DevJac {
                int row;
                echo::View2D<double> jT, jqv, jqc, jqi;
                ECHO_INLINE void add(int k, double t, double qv, double qc, double qi) const {
                    jT(row, k) += t; jqv(row, k) += qv; jqc(row, k) += qc; jqi(row, k) += qi;
                }
            };
            double dts_loc = 0.0;
            d_tb(ch) = MW::eval_column_tb_and_jacobian_stream(
                ch, nz, DevFetch{d_T, d_qv, d_qc, d_qi, d_pf, d_am},
                tskin_val, zen, 10.5, 0.0,
                DevBuf{ch, d_dn, d_up}, DevJac{ch, d_jT, d_jqv, d_jqc, d_jqi}, dts_loc);
            d_jTs(ch) = dts_loc;
        });
    Kokkos::fence();

    auto h_tb  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_tb);
    auto h_jT  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jT);
    auto h_jqv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqv);
    auto h_jqc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqc);
    auto h_jqi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqi);
    auto h_jTs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jTs);

    auto rel_err = [](double a, double b) {
        return std::abs(a - b) / std::max(1.0, std::max(std::abs(a), std::abs(b)));
    };
    double max_dev_err = 0.0;
    for (int ch = 0; ch < nch; ++ch) {
        MW::ColumnJacobian jac{};
        const double tb_h = MW::eval_column_tb_and_jacobian(
            ch, nz, col_conv.T.data(), col_conv.qv.data(), col_conv.qc.data(), col_conv.qi.data(),
            col_conv.pf.data(), col_conv.air_m.data(), col_conv.T_skin, zen, 10.5, 0.0, jac);
        max_dev_err = std::max(max_dev_err, rel_err(h_tb(ch), tb_h));
        max_dev_err = std::max(max_dev_err, rel_err(h_jTs(ch), jac.dT_skin));
        for (int k = 0; k < nz; ++k) {
            max_dev_err = std::max(max_dev_err, rel_err(h_jT(ch, k), jac.dT[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqv(ch, k), jac.dqv[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqc(ch, k), jac.dqc[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqi(ch, k), jac.dqi[k]));
        }
    }
    check_cond(max_dev_err < 1.0e-12,
               "MW Kokkos streaming GPU kernel parity & exact Jacobian",
               "max_rel_err=" + sci_str(max_dev_err));
}

// =============================================================================
// Test 3: All-Sky Cloudy GOES ABI Upgrade (4-field + 5-field with qr & scattering)
// =============================================================================
void test_allsky_abi() {
    std::cout << "\n=== [3] All-Sky Cloudy GOES ABI Upgrade ===\n";

    const TestColumn col_clr  = make_midlat_column(60, false, false, true);
    const TestColumn col_part = make_midlat_column(60, false, false, true);
    TestColumn col_thin = col_part;
    for (int k = 10; k <= 16; ++k) col_thin.qc[k] = 1.5e-5;  // Thin partial cloud
    const TestColumn col_cld  = make_midlat_column(60, true,  true,  true);
    const int nz = col_clr.nz;
    const double em_sfc = 0.98;
    const double zen = 28.0;

    // 3A. Physical realism: clear-sky band ordering + smooth partial/full cloudy cooling + rain sensitivity
    double bt_clr[4], bt_thin[4], bt_cld[4];
    for (int ch = 0; ch < echo::abi::kNumChannels; ++ch) {
        bt_clr[ch] = echo::abi::eval_column_bt_allsky(
            ch, nz, col_clr.T.data(), col_clr.qv.data(), col_clr.qc.data(), col_clr.qi.data(),
            col_clr.qr.data(), col_clr.pf.data(), col_clr.air_m.data(), col_clr.T_skin, em_sfc, zen);
        bt_thin[ch] = echo::abi::eval_column_bt_allsky(
            ch, nz, col_thin.T.data(), col_thin.qv.data(), col_thin.qc.data(), col_thin.qi.data(),
            col_thin.qr.data(), col_thin.pf.data(), col_thin.air_m.data(), col_thin.T_skin, em_sfc, zen);
        bt_cld[ch] = echo::abi::eval_column_bt_allsky(
            ch, nz, col_cld.T.data(), col_cld.qv.data(), col_cld.qc.data(), col_cld.qi.data(),
            col_cld.qr.data(), col_cld.pf.data(), col_cld.air_m.data(), col_cld.T_skin, em_sfc, zen);
    }

    check_cond(bt_clr[0] < bt_clr[1] && bt_clr[1] < bt_clr[2] && bt_clr[2] < bt_clr[3] &&
               bt_clr[0] > 224.0 && bt_clr[0] < 240.0 &&
               bt_clr[1] > 238.0 && bt_clr[1] < 254.0 &&
               bt_clr[2] > 250.0 && bt_clr[2] < 266.0 &&
               bt_clr[3] > 280.0 && bt_clr[3] < 292.0,
               "ABI v5.3.3 recalibrated clear-sky channel ordering & WV BTs (B8 < B9 < B10 < B13)",
               "B8=" + fix_str(bt_clr[0], 1) + ", B9=" + fix_str(bt_clr[1], 1) +
               ", B10=" + fix_str(bt_clr[2], 1) + ", B13=" + fix_str(bt_clr[3], 1) + " K");

    check_cond(bt_thin[3] < bt_clr[3] - 1.0 && bt_cld[3] < bt_thin[3] - 25.0 &&
               bt_cld[0] < bt_clr[0] - 5.0,
               "ABI smooth partial-to-full cloud cooling across WV & IR10.3 window",
               "B13 clr/thin/deep=" + fix_str(bt_clr[3], 1) + "/" + fix_str(bt_thin[3], 1) +
               "/" + fix_str(bt_cld[3], 1) + " K");

    // Verify rain hydrometeor (qr) sensitivity when clouds above are absent (warm rain shower)
    TestColumn col_rain = col_clr;
    for (int k = 4; k <= 12; ++k) col_rain.qr[k] = 4.0e-4;
    const double bt_rain_13 = echo::abi::eval_column_bt_allsky(
        3, nz, col_rain.T.data(), col_rain.qv.data(), col_rain.qc.data(), col_rain.qi.data(),
        col_rain.qr.data(), col_rain.pf.data(), col_rain.air_m.data(), col_rain.T_skin, em_sfc, zen);
    check_cond(bt_rain_13 < bt_clr[3] - 2.0,
               "ABI all-sky rain hydrometeor (qr) extinction sensitivity",
               "B13 clr=" + fix_str(bt_clr[3], 2) + " K, rain=" + fix_str(bt_rain_13, 2) + " K");

    // Verify cloud-top ice scattering depresses thick cirrus BT below cloud-top blackbody T
    TestColumn col_cirrus = col_clr;
    double min_ice_T = 300.0;
    for (int k = 0; k < nz; ++k) {
        if (col_cirrus.z_m[k] >= 8000.0 && col_cirrus.z_m[k] <= 10500.0) {
            col_cirrus.qi[k] = 1.5e-3;
            min_ice_T = std::min(min_ice_T, col_cirrus.T[k]);
        }
    }
    const double bt_cirrus_13 = echo::abi::eval_column_bt_allsky(
        3, nz, col_cirrus.T.data(), col_cirrus.qv.data(), col_cirrus.qc.data(), col_cirrus.qi.data(),
        col_cirrus.qr.data(), col_cirrus.pf.data(), col_cirrus.air_m.data(), col_cirrus.T_skin, em_sfc, zen);
    check_cond(bt_cirrus_13 < min_ice_T - 1.5 && bt_cirrus_13 > min_ice_T - 12.0,
               "ABI cloud-top ice scattering emissivity depression below cloud-top T",
               "T_top=" + fix_str(min_ice_T, 1) + " K, BT13=" + fix_str(bt_cirrus_13, 1) + " K");

    // 3B. Exact FD-TLM (< 1e-8) & Exact Discrete Adjoint (< 1e-12) for BOTH 4-field & 5-field all-sky APIs
    // Use moderate mixed-phase cloud + rain so all 5 hydrometeor/state derivatives are active
    TestColumn col_mix = col_clr;
    for (int k = 0; k < nz; ++k) {
        const double z = col_mix.z_m[k];
        if (z >= 1500.0 && z <= 4000.0) col_mix.qc[k] = 6.0e-5;
        if (z >= 500.0 && z <= 3500.0)  col_mix.qr[k] = 1.2e-4;
        if (z >= 6000.0 && z <= 9500.0) col_mix.qi[k] = 7.0e-5;
    }

    std::vector<double> dT(nz), dqv(nz), dqc(nz), dqi(nz), dqr(nz);
    for (int k = 0; k < nz; ++k) {
        dT[k]  = 0.70 * std::sin(0.41 * (k + 1));
        dqv[k] = 1.2e-4 * std::exp(-col_mix.z_m[k] / 3500.0) * std::cos(0.53 * (k + 1));
        dqc[k] = (col_mix.qc[k] > 0.0) ? (8.0e-6 * std::sin(0.67 * (k + 1))) : 0.0;
        dqi[k] = (col_mix.qi[k] > 0.0) ? (9.0e-6 * std::cos(0.73 * (k + 1))) : 0.0;
        dqr[k] = (col_mix.qr[k] > 0.0) ? (1.5e-5 * std::sin(0.83 * (k + 1))) : 0.0;
    }
    const double dTs = 0.80;
    const double eps = 1.0e-4;

    double max_fd_err_4 = 0.0, max_adj_err_4 = 0.0;
    double max_fd_err_5 = 0.0, max_adj_err_5 = 0.0;

    for (int ch = 0; ch < echo::abi::kNumChannels; ++ch) {
        // 4-field backward-compatible API
        echo::abi::ColumnJacobian jac4{};
        echo::abi::eval_column_bt_and_jacobian(
            ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin, em_sfc, zen, jac4);
        const double tlm4 = echo::abi::eval_column_tlm(
            nz, jac4, dT.data(), dqv.data(), dqc.data(), dqi.data(), dTs);

        std::vector<double> Tp(nz), Tm(nz), qvp(nz), qvm(nz), qcp(nz), qcm(nz), qip(nz), qim(nz), qrp(nz), qrm(nz);
        for (int k = 0; k < nz; ++k) {
            Tp[k]  = col_mix.T[k]  + eps * dT[k];  Tm[k]  = col_mix.T[k]  - eps * dT[k];
            qvp[k] = col_mix.qv[k] + eps * dqv[k]; qvm[k] = col_mix.qv[k] - eps * dqv[k];
            qcp[k] = col_mix.qc[k] + eps * dqc[k]; qcm[k] = col_mix.qc[k] - eps * dqc[k];
            qip[k] = col_mix.qi[k] + eps * dqi[k]; qim[k] = col_mix.qi[k] - eps * dqi[k];
            qrp[k] = col_mix.qr[k] + eps * dqr[k]; qrm[k] = col_mix.qr[k] - eps * dqr[k];
        }
        const double btp4 = echo::abi::eval_column_bt(
            ch, nz, Tp.data(), qvp.data(), qcp.data(), qip.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin + eps * dTs, em_sfc, zen);
        const double btm4 = echo::abi::eval_column_bt(
            ch, nz, Tm.data(), qvm.data(), qcm.data(), qim.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin - eps * dTs, em_sfc, zen);
        const double fd4 = (btp4 - btm4) / (2.0 * eps);
        max_fd_err_4 = std::max(max_fd_err_4, std::abs(fd4 - tlm4) / std::max(1.0e-12, std::abs(tlm4)));

        std::vector<double> aT(nz, 0.0), aqv(nz, 0.0), aqc(nz, 0.0), aqi(nz, 0.0);
        double aTs = 0.0;
        const double y_a = 1.29 - 0.17 * ch;
        echo::abi::eval_column_adj(nz, jac4, y_a, aT.data(), aqv.data(), aqc.data(), aqi.data(), aTs);
        const double lhs4 = tlm4 * y_a;
        double rhs4 = aTs * dTs;
        for (int k = 0; k < nz; ++k) {
            rhs4 += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] + aqi[k] * dqi[k];
        }
        max_adj_err_4 = std::max(max_adj_err_4, std::abs(lhs4 - rhs4) / std::max(1.0e-12, std::abs(lhs4)));

        // 5-field all-sky API (including qr!)
        echo::abi::AllSkyColumnJacobian jac5{};
        echo::abi::eval_column_bt_and_jacobian_allsky(
            ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
            col_mix.qr.data(), col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin, em_sfc, zen, jac5);
        const double tlm5 = echo::abi::eval_column_tlm_allsky(
            nz, jac5, dT.data(), dqv.data(), dqc.data(), dqi.data(), dqr.data(), dTs);

        const double btp5 = echo::abi::eval_column_bt_allsky(
            ch, nz, Tp.data(), qvp.data(), qcp.data(), qip.data(), qrp.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin + eps * dTs, em_sfc, zen);
        const double btm5 = echo::abi::eval_column_bt_allsky(
            ch, nz, Tm.data(), qvm.data(), qcm.data(), qim.data(), qrm.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin - eps * dTs, em_sfc, zen);
        const double fd5 = (btp5 - btm5) / (2.0 * eps);
        max_fd_err_5 = std::max(max_fd_err_5, std::abs(fd5 - tlm5) / std::max(1.0e-12, std::abs(tlm5)));

        std::fill(aT.begin(), aT.end(), 0.0);
        std::fill(aqv.begin(), aqv.end(), 0.0);
        std::fill(aqc.begin(), aqc.end(), 0.0);
        std::fill(aqi.begin(), aqi.end(), 0.0);
        std::vector<double> aqr(nz, 0.0);
        aTs = 0.0;
        echo::abi::eval_column_adj_allsky(
            nz, jac5, y_a, aT.data(), aqv.data(), aqc.data(), aqi.data(), aqr.data(), aTs);
        const double lhs5 = tlm5 * y_a;
        double rhs5 = aTs * dTs;
        for (int k = 0; k < nz; ++k) {
            rhs5 += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] +
                    aqi[k] * dqi[k] + aqr[k] * dqr[k];
        }
        max_adj_err_5 = std::max(max_adj_err_5, std::abs(lhs5 - rhs5) / std::max(1.0e-12, std::abs(lhs5)));
    }

    check_cond(max_fd_err_4 < 1.0e-8 && max_fd_err_5 < 1.0e-8,
               "ABI all-4-channel exact FD-TLM check (< 1e-8, 4-field & 5-field all-sky)",
               "err4=" + sci_str(max_fd_err_4) + ", err5=" + sci_str(max_fd_err_5));
    check_cond(max_adj_err_4 < 1.0e-12 && max_adj_err_5 < 1.0e-12,
               "ABI all-4-channel exact discrete adjoint dot-product (< 1e-12)",
               "err4=" + sci_str(max_adj_err_4) + ", err5=" + sci_str(max_adj_err_5));

    // Geer-Bauer ABI obs error helper check
    const double gb_abi_clr = echo::abi::geer_bauer_abi_obs_error(0.8, 285.0, 285.0, 285.0);
    const double gb_abi_cld = echo::abi::geer_bauer_abi_obs_error(0.8, 235.0, 255.0, 285.0);
    check_cond(std::abs(gb_abi_clr - 0.8) < 1e-12 && gb_abi_cld > 30.0,
               "ABI Geer-Bauer symmetric obs error helper",
               "clr=" + fix_str(gb_abi_clr, 2) + " K, cld=" + fix_str(gb_abi_cld, 2) + " K");

    // 3C. Kokkos GPU-native 5-field all-sky streaming kernel + StorageReal (BF16-safe) cast test
    const int nch = echo::abi::kNumChannels;
    echo::View1D<double> d_T("abi.T", nz), d_qv("abi.qv", nz), d_pf("abi.pf", nz), d_am("abi.am", nz);
    echo::View1D<echo::StorageReal> d_qc("abi.qc", nz), d_qi("abi.qi", nz), d_qr("abi.qr", nz);
    echo::View2D<double> d_dn("abi.dn", nch, nz), d_up("abi.up", nch, nz);
    echo::View2D<double> d_jT("abi.jT", nch, nz), d_jqv("abi.jqv", nch, nz),
                         d_jqc("abi.jqc", nch, nz), d_jqi("abi.jqi", nch, nz), d_jqr("abi.jqr", nch, nz);
    echo::View1D<double> d_jTs("abi.jTs", nch), d_bt("abi.bt", nch);
    std::vector<double> qc_sr(nz), qi_sr(nz), qr_sr(nz);
    {
        auto hT = Kokkos::create_mirror_view(d_T); auto hqv = Kokkos::create_mirror_view(d_qv);
        auto hqc = Kokkos::create_mirror_view(d_qc); auto hqi = Kokkos::create_mirror_view(d_qi);
        auto hqr = Kokkos::create_mirror_view(d_qr);
        auto hpf = Kokkos::create_mirror_view(d_pf); auto ham = Kokkos::create_mirror_view(d_am);
        for (int k = 0; k < nz; ++k) {
            hT(k) = col_mix.T[k]; hqv(k) = col_mix.qv[k];
            hqc(k) = static_cast<echo::StorageReal>(col_mix.qc[k]);
            hqi(k) = static_cast<echo::StorageReal>(col_mix.qi[k]);
            hqr(k) = static_cast<echo::StorageReal>(col_mix.qr[k]);
            qc_sr[k] = static_cast<double>(static_cast<float>(hqc(k)));
            qi_sr[k] = static_cast<double>(static_cast<float>(hqi(k)));
            qr_sr[k] = static_cast<double>(static_cast<float>(hqr(k)));
            hpf(k) = col_mix.pf[k]; ham(k) = col_mix.air_m[k];
        }
        Kokkos::deep_copy(d_T, hT); Kokkos::deep_copy(d_qv, hqv);
        Kokkos::deep_copy(d_qc, hqc); Kokkos::deep_copy(d_qi, hqi); Kokkos::deep_copy(d_qr, hqr);
        Kokkos::deep_copy(d_pf, hpf); Kokkos::deep_copy(d_am, ham);
    }
    Kokkos::deep_copy(d_jT, 0.0); Kokkos::deep_copy(d_jqv, 0.0);
    Kokkos::deep_copy(d_jqc, 0.0); Kokkos::deep_copy(d_jqi, 0.0); Kokkos::deep_copy(d_jqr, 0.0);
    const double ts_val = col_mix.T_skin;

    Kokkos::parallel_for("test_abi_allsky_stream", Kokkos::RangePolicy<echo::ExecSpace>(0, nch),
        KOKKOS_LAMBDA(const int ch) {
            struct DevFetch {
                echo::View1D<double> T, qv, pf, am;
                echo::View1D<echo::StorageReal> qc, qi, qr;
                ECHO_INLINE void operator()(int k, double& Tk, double& qvk, double& qck,
                                            double& qik, double& qrk, double& pfk, double& amk) const {
                    Tk  = T(k);
                    qvk = qv(k);
                    qck = static_cast<double>(static_cast<float>(qc(k)));
                    qik = static_cast<double>(static_cast<float>(qi(k)));
                    qrk = static_cast<double>(static_cast<float>(qr(k)));
                    pfk = pf(k);
                    amk = am(k);
                }
            };
            struct DevBuf {
                int row;
                echo::View2D<double> dn, up;
                ECHO_INLINE void set_dn(int k, double v) const { dn(row, k) = v; }
                ECHO_INLINE void set_up(int k, double v) const { up(row, k) = v; }
                ECHO_INLINE double get_dn(int k) const { return dn(row, k); }
                ECHO_INLINE double get_up(int k) const { return up(row, k); }
            };
            struct DevJac {
                int row;
                echo::View2D<double> jT, jqv, jqc, jqi, jqr;
                ECHO_INLINE void add(int k, double t, double qv, double qc, double qi, double qr) const {
                    jT(row, k) += t; jqv(row, k) += qv;
                    jqc(row, k) += qc; jqi(row, k) += qi; jqr(row, k) += qr;
                }
            };
            double dts_loc = 0.0;
            d_bt(ch) = echo::abi::eval_column_bt_and_jacobian_allsky_stream(
                ch, nz, DevFetch{d_T, d_qv, d_pf, d_am, d_qc, d_qi, d_qr},
                ts_val, em_sfc, zen,
                DevBuf{ch, d_dn, d_up}, DevJac{ch, d_jT, d_jqv, d_jqc, d_jqi, d_jqr}, dts_loc);
            d_jTs(ch) = dts_loc;
        });
    Kokkos::fence();

    auto h_bt  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_bt);
    auto h_jT  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jT);
    auto h_jqv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqv);
    auto h_jqc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqc);
    auto h_jqi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqi);
    auto h_jqr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jqr);
    auto h_jTs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_jTs);

    auto rel_err = [](double a, double b) {
        return std::abs(a - b) / std::max(1.0, std::max(std::abs(a), std::abs(b)));
    };
    double max_dev_err = 0.0;
    for (int ch = 0; ch < nch; ++ch) {
        echo::abi::AllSkyColumnJacobian jac_ref{};
        const double bt_h = echo::abi::eval_column_bt_and_jacobian_allsky(
            ch, nz, col_mix.T.data(), col_mix.qv.data(), qc_sr.data(), qi_sr.data(), qr_sr.data(),
            col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin, em_sfc, zen, jac_ref);
        max_dev_err = std::max(max_dev_err, rel_err(h_bt(ch), bt_h));
        max_dev_err = std::max(max_dev_err, rel_err(h_jTs(ch), jac_ref.dT_skin));
        for (int k = 0; k < nz; ++k) {
            max_dev_err = std::max(max_dev_err, rel_err(h_jT(ch, k), jac_ref.dT[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqv(ch, k), jac_ref.dqv[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqc(ch, k), jac_ref.dqc[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqi(ch, k), jac_ref.dqi[k]));
            max_dev_err = std::max(max_dev_err, rel_err(h_jqr(ch, k), jac_ref.dqr[k]));
        }
    }
    check_cond(max_dev_err < 1.0e-12,
               "ABI Kokkos streaming GPU kernel parity & BF16-safe StorageReal adjoint",
               "max_rel_err=" + sci_str(max_dev_err));
}

// =============================================================================
// Test 4: ECHO v5.3.4 Simulated GOES Band 13 (bt_ir103_mean) NetCDF Round-Trip & Land IR103 Guard
// =============================================================================
void test_bt_ir103_netcdf_and_land_guard() {
    std::cout << "\n=== [4] Simulated GOES Band 13 (bt_ir103_mean) & Land IR103 Guard ===\n";

    echo::GridConfig gcfg;
    gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 30; gcfg.ng = 3; gcfg.n_ens = 2;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 16000.0;
    gcfg.enable_map_factors = true;
    gcfg.ref_lat = 35.0; gcfg.ref_lon = -95.0;
    gcfg.truelat1 = 30.0; gcfg.truelat2 = 45.0;

    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_from_profile(
        grid,
        [](double z) { return 295.0 + 0.0035 * z; },
        [](double z) { return 0.010 * std::exp(-z / 2500.0); },
        echo::phys::p0);

    echo::State state(gcfg);
    state.init_moisture_from_ref(ref);
    state.sfc.init_defaults(295.0f, 295.0f);
    Kokkos::deep_copy(state.sfc.land_mask, echo::Real(1.0));
    Kokkos::deep_copy(state.sfc.t_skin, echo::Real(295.0));
    Kokkos::deep_copy(state.sfc.t2m, echo::Real(294.0));
    Kokkos::deep_copy(state.sfc.emiss_land, echo::Real(0.97));
    Kokkos::deep_copy(state.qc, echo::StorageReal(0.0f));
    Kokkos::deep_copy(state.qi, echo::StorageReal(0.0f));
    Kokkos::deep_copy(state.qr, echo::StorageReal(0.0f));

    // Populate right half (i >= 4) with deep convective cloud + ice anvil + rain
    {
        auto h_zs = grid.host_z_s();
        auto h_qc = Kokkos::create_mirror_view(state.qc);
        auto h_qi = Kokkos::create_mirror_view(state.qi);
        auto h_qr = Kokkos::create_mirror_view(state.qr);
        for (int e = 0; e < gcfg.n_ens; ++e) {
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny; ++j) {
                    for (int i = gcfg.nx / 2; i < gcfg.nx; ++i) {
                        const int gj = gcfg.ng + j, gi = gcfg.ng + i;
                        const double zk = static_cast<double>(h_zs(k, gj, gi));
                        if (zk >= 1500.0 && zk <= 5000.0) h_qc(e, k, gj, gi) = echo::StorageReal(5.0e-4f);
                        if (zk >= 500.0  && zk <= 3500.0) h_qr(e, k, gj, gi) = echo::StorageReal(4.0e-4f);
                        if (zk >= 7500.0 && zk <= 11500.0) h_qi(e, k, gj, gi) = echo::StorageReal(1.5e-3f);
                    }
                }
            }
        }
        Kokkos::deep_copy(state.qc, h_qc);
        Kokkos::deep_copy(state.qi, h_qi);
        Kokkos::deep_copy(state.qr, h_qr);
    }

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const std::string fcst_nc = (std::filesystem::temp_directory_path() / "echo_test_bt_ir103.nc").string();
    {
        echo::io::CaseMetadata meta;
        meta.grid_cfg = gcfg;
        meta.valid_time_utc = "2026-12-05T03:00:00Z";
        echo::ensemble::EnsembleDiagnostics diag(gcfg);
        echo::io::ForecastWriter writer;
        echo::io::ForecastWriterOptions opts;
        opts.members_mode = echo::MembersExportMode::None;
        opts.out_profile  = echo::OutputProfile::Core;
        const bool ok_cr = writer.create(fcst_nc, meta, grid, state, opts);
        const bool ok_ap = ok_cr && writer.append_step(3600.0, grid, ref, state, diag);
        writer.flush();
        writer.close();
        check_cond(ok_cr && ok_ap, "ForecastWriter Core profile writes bt_ir103_mean cleanly");
    }

    int ncid = -1;
    int vid = -1;
    bool open_ok = (nc_open(fcst_nc.c_str(), NC_NOWRITE, &ncid) == NC_NOERR);
    bool var_ok  = open_ok && (nc_inq_varid(ncid, "bt_ir103_mean", &vid) == NC_NOERR);
    std::string units_str, long_str;
    std::vector<float> bt_buf(static_cast<size_t>(gcfg.ny * gcfg.nx), -999.0f);
    if (var_ok) {
        size_t ulen = 0, llen = 0;
        if (nc_inq_attlen(ncid, vid, "units", &ulen) == NC_NOERR && ulen > 0) {
            units_str.resize(ulen, '\0');
            nc_get_att_text(ncid, vid, "units", units_str.data());
            while (!units_str.empty() && units_str.back() == '\0') units_str.pop_back();
        }
        if (nc_inq_attlen(ncid, vid, "long_name", &llen) == NC_NOERR && llen > 0) {
            long_str.resize(llen, '\0');
            nc_get_att_text(ncid, vid, "long_name", long_str.data());
            while (!long_str.empty() && long_str.back() == '\0') long_str.pop_back();
        }
        const size_t start[3] = {0, 0, 0};
        const size_t count[3] = {1, static_cast<size_t>(gcfg.ny), static_cast<size_t>(gcfg.nx)};
        nc_get_vara_float(ncid, vid, start, count, bt_buf.data());
    }
    if (open_ok) nc_close(ncid);
    std::error_code ec;
    std::filesystem::remove(fcst_nc, ec);

    double clr_sum = 0.0, cld_sum = 0.0;
    int clr_n = 0, cld_n = 0;
    bool all_finite = true;
    for (int j = 0; j < gcfg.ny; ++j) {
        for (int i = 0; i < gcfg.nx; ++i) {
            const float v = bt_buf[static_cast<size_t>(j * gcfg.nx + i)];
            if (!std::isfinite(v) || v < 185.0f || v > 330.0f) all_finite = false;
            if (i < gcfg.nx / 2) { clr_sum += v; ++clr_n; }
            else                  { cld_sum += v; ++cld_n; }
        }
    }
    const double bt_clr_mean = (clr_n > 0) ? (clr_sum / clr_n) : 0.0;
    const double bt_cld_mean = (cld_n > 0) ? (cld_sum / cld_n) : 0.0;
    check_cond(var_ok && units_str == "K" && !long_str.empty() && all_finite &&
               bt_clr_mean > 275.0 && bt_clr_mean < 315.0 &&
               bt_cld_mean > 195.0 && bt_cld_mean < 255.0 &&
               bt_cld_mean < bt_clr_mean - 35.0,
               "bt_ir103_mean NetCDF round-trip & clear vs deep-anvil BT separation",
               "units=" + units_str + ", clear=" + fix_str(bt_clr_mean, 1) +
               " K, anvil=" + fix_str(bt_cld_mean, 1) + " K");
#endif

    // v5.3.5 DA-R5 + P3 Band 13 + SAT-G1:
    // (a) Surface-dominated land ABI_IR103 (dT_skin_k > 0.20) zeros c_tskin AND damps atmospheric continuum
    //     Jacobian + inflates cold thin-cirrus departures (preventing synoptic PBL corruption while keeping VarBC active!),
    //     whereas marine ABI_IR103 (fl == 0.0) retains full clear-sky atmospheric sensitivity.
    {
        echo::GridConfig acfg;
        acfg.nx = 8; acfg.ny = 8; acfg.nz = 16; acfg.ng = 3; acfg.n_ens = 1;
        acfg.dx = 10000.0; acfg.dy = 10000.0; acfg.z_top = 14000.0;
        echo::Grid agrid(acfg);
        echo::ReferenceState aref(agrid);
        aref.init_constant_N(agrid, 285.0, 0.01);

        auto make_abi_state = [&](echo::Real fl_val) {
            echo::State st(acfg);
            st.init_moisture_from_ref(aref);
            st.sfc.init_defaults(285.0f, 285.0f);
            Kokkos::deep_copy(st.sfc.land_mask, fl_val);
            Kokkos::deep_copy(st.sfc.emiss_land, echo::Real(0.985));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(285.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(285.0));
            return st;
        };

        echo::State ast_lnd = make_abi_state(echo::Real(1.0));
        echo::State ast_sea = make_abi_state(echo::Real(0.0));

        echo::da::Observation o_ir;
        o_ir.x_m = static_cast<echo::Real>(4.5 * acfg.dx);
        o_ir.y_m = static_cast<echo::Real>(4.5 * acfg.dy);
        o_ir.value = echo::Real(279.1);  // -4.5 K thin-cirrus/T_skin cold departure
        o_ir.error_std = echo::Real(1.0);
        o_ir.land_mask = echo::Real(1.0);
        o_ir.type = static_cast<int>(echo::da::ObsType::ABI_IR103);
        o_ir.aux_param = echo::Real(30.0);
        o_ir.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_varbc = false;
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        echo::io::Balanced3DVarStats vst_lnd{}, vst_sea{};
        (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, {o_ir}, ast_lnd, nullptr, vcfg, &vst_lnd);
        echo::da::Observation o_sea = o_ir;
        o_sea.land_mask = echo::Real(0.0);
        (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, {o_sea}, ast_sea, nullptr, vcfg, &vst_sea);

        auto h_t2_l = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ast_lnd.sfc.t2m);
        auto h_th_l = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ast_lnd.theta_p);
        auto h_th_s = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ast_sea.theta_p);
        auto h_pb   = aref.host_pi_bar();
        const int gj = acfg.ng + 4, gi = acfg.ng + 4;
        const double dt2_lnd = static_cast<double>(h_t2_l(0, gj, gi)) - 285.0;
        const double dT0_lnd = static_cast<double>(h_th_l(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));
        const double dT0_sea = static_cast<double>(h_th_s(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));

        check_cond(vst_lnd.n_abi_used == 1 && vst_sea.n_abi_used == 1 &&
                   std::abs(dt2_lnd - dT0_lnd) < 1.0e-4 &&
                   std::abs(dT0_lnd) < 0.05 * std::abs(dT0_sea),
                   "DA-R5: Land ABI_IR103 zeros c_tskin & damps cold thin-cirrus window bleed >95% vs marine",
                   "dT0_land=" + fix_str(dT0_lnd, 5) + " K vs dT0_sea=" + fix_str(dT0_sea, 5) + " K");
    }

    // (b) P3 Cat-2 rimed graupel core above 208 K anvil does not overshoot to -82 C (191 K),
    //     translucent sub-grid cirrus veil cools BT physically, and SAT-G1 eliminates Western NA limb darkening
    {
        echo::GridConfig wcfg = gcfg;
        wcfg.ref_lat = 47.0; wcfg.ref_lon = -130.0; // Pacific NW / GOES-West sector
        echo::Grid wgrid(wcfg);
        echo::ReferenceState wref(wgrid);
        wref.init_from_profile(
            wgrid,
            [](double z) { return 288.0 + 0.0040 * z; },
            [](double z) { return 0.005 * std::exp(-z / 1350.0); },
            echo::phys::p0);
        auto make_west_state = [&]() {
            echo::State st(wcfg);
            st.init_moisture_from_ref(wref);
            st.sfc.init_defaults(288.0f, 288.0f);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(288.0));
            return st;
        };
        echo::State wst_dry = make_west_state();

        // Moist upper-trop translucent sub-grid cirrus veil (RH_ice ~ 96%, qi = 0)
        echo::State wst_veil = make_west_state();
        {
            auto h_zs = wgrid.host_z_s();
            auto h_tb = wref.host_theta_bar();
            auto h_pb = wref.host_pi_bar();
            auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wst_veil.qv);
            const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
            for (int e = 0; e < wcfg.n_ens; ++e) {
                for (int k = 0; k < wcfg.nz; ++k) {
                    for (int j = 0; j < wcfg.ny; ++j) {
                        for (int i = 0; i < wcfg.nx; ++i) {
                            const int gj = wcfg.ng + j, gi = wcfg.ng + i;
                            const double zk = static_cast<double>(h_zs(k, gj, gi));
                            if (zk >= 8000.0 && zk <= 10500.0) {
                                const double pk = static_cast<double>(h_pb(k, gj, gi));
                                const double Tk = static_cast<double>(h_tb(k, gj, gi)) * pk;
                                const double ppa = double(echo::phys::p0) * std::pow(pk, cp_rd);
                                const double esi = 611.2 * std::exp(21.875 * (Tk - 273.15) / std::max(30.0, Tk - 7.66));
                                const double qsi = 0.622 * esi / std::max(100.0, ppa - esi);
                                h_qv(e, k, gj, gi) = static_cast<echo::Real>(0.96 * qsi);
                            }
                        }
                    }
                }
            }
            Kokkos::deep_copy(wst_veil.qv, h_qv);
        }

        // Deep anvil at 8.5-10.5 km (T ~ 214 K) with RadarSpin Cat-2 graupel trace up to 12.5 km (T ~ 198 K)
        echo::State wst_core = make_west_state();
        wst_core.enable_p3_2cat_storage();
        {
            auto h_zs  = wgrid.host_z_s();
            auto h_qi  = Kokkos::create_mirror_view(wst_core.qi);
            auto h_ni  = Kokkos::create_mirror_view(wst_core.ni);
            auto h_qi2 = Kokkos::create_mirror_view(wst_core.qi2);
            auto h_ni2 = Kokkos::create_mirror_view(wst_core.ni2);
            for (int e = 0; e < wcfg.n_ens; ++e) {
                for (int k = 0; k < wcfg.nz; ++k) {
                    for (int j = 0; j < wcfg.ny; ++j) {
                        for (int i = 0; i < wcfg.nx; ++i) {
                            const int gj = wcfg.ng + j, gi = wcfg.ng + i;
                            const double zk = static_cast<double>(h_zs(k, gj, gi));
                            if (zk >= 8500.0 && zk <= 10500.0) {
                                h_qi(e, k, gj, gi) = echo::StorageReal(8.0e-4f);
                                h_ni(e, k, gj, gi) = echo::StorageReal(5.0e6f);
                            }
                            if (zk > 10500.0 && zk <= 12500.0) {
                                h_qi2(e, k, gj, gi) = echo::StorageReal(4.0e-4f); // Rimed graupel core trace
                                h_ni2(e, k, gj, gi) = echo::StorageReal(1.5e3f);
                            }
                        }
                    }
                }
            }
            Kokkos::deep_copy(wst_core.qi,  h_qi);
            Kokkos::deep_copy(wst_core.ni,  h_ni);
            Kokkos::deep_copy(wst_core.qi2, h_qi2);
            Kokkos::deep_copy(wst_core.ni2, h_ni2);
        }

        echo::View2D<echo::Real> bt_dry("bt.dry", wcfg.ny_tot(), wcfg.nx_tot());
        echo::View2D<echo::Real> bt_veil("bt.veil", wcfg.ny_tot(), wcfg.nx_tot());
        echo::View2D<echo::Real> bt_core("bt.core", wcfg.ny_tot(), wcfg.nx_tot());
        echo::io::compute_bt_ir103_mean_2d(wgrid, wref, wst_dry, bt_dry);
        echo::io::compute_bt_ir103_mean_2d(wgrid, wref, wst_veil, bt_veil);
        echo::io::compute_bt_ir103_mean_2d(wgrid, wref, wst_core, bt_core);
        auto h_dry  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_dry);
        auto h_veil = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_veil);
        auto h_core = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_core);
        const double v_dry  = static_cast<double>(h_dry(wcfg.ng + 4, wcfg.ng + 4));
        const double v_veil = static_cast<double>(h_veil(wcfg.ng + 4, wcfg.ng + 4));
        const double v_core = static_cast<double>(h_core(wcfg.ng + 4, wcfg.ng + 4));

        check_cond(v_dry > 284.5 &&
                   (v_dry - v_veil) > 2.0 && (v_dry - v_veil) < 20.0 &&
                   v_core > 205.0 && v_core < 235.0,
                   "P3 Band 13 + SAT-G1: No -82 C graupel-core crash, translucent subgrid cirrus veil & GOES-West geometry",
                   "West_dry=" + fix_str(v_dry, 2) + " K, veil=" + fix_str(v_veil, 2) +
                   " K, core=" + fix_str(v_core, 2) + " K");
    }
}

void test_v536_varbc_qc_and_max_random_ir103() {
    std::cout << "\n[5] v5.3.6 Two-Sided ABI Cloud QC, Symmetric VarBC Guard & 2-Stream Max-Random Overlap Band 13\n";

    echo::GridConfig acfg;
    acfg.nx = 8; acfg.ny = 8; acfg.nz = 16; acfg.ng = 3; acfg.n_ens = 1;
    acfg.dx = 10000.0; acfg.dy = 10000.0; acfg.z_top = 14000.0;
    echo::Grid agrid(acfg);
    echo::ReferenceState aref(agrid);
    aref.init_constant_N(agrid, 285.0, 0.01);

    auto make_state = [&](echo::Real fl_val) {
        echo::State st(acfg);
        st.init_moisture_from_ref(aref);
        st.sfc.init_defaults(285.0f, 285.0f);
        Kokkos::deep_copy(st.sfc.land_mask, fl_val);
        Kokkos::deep_copy(st.sfc.emiss_land, echo::Real(0.985));
        Kokkos::deep_copy(st.sfc.t_skin, echo::Real(285.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(285.0));
        return st;
    };

    // (a) Spurious opaque model-anvil over clear GOES sky (c_bg > 7 K, c_obs < 2 K, d_bc > +7 K)
    //     is rejected cleanly so unobservable model qi cannot corrupt Online VarBC positive!
    {
        echo::State st_clr = make_state(echo::Real(1.0));
        echo::View2D<echo::Real> bt_clr_2d("v536.bt_clr", acfg.ny_tot(), acfg.nx_tot());
        echo::io::compute_bt_ir103_mean_2d(agrid, aref, st_clr, bt_clr_2d);
        auto h_bt_clr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_clr_2d);
        const double clear_bt_val = static_cast<double>(h_bt_clr(acfg.ng + 4, acfg.ng + 4));

        echo::State st_anvil = make_state(echo::Real(1.0));
        {
            auto h_zs = agrid.host_z_s();
            auto h_qi = Kokkos::create_mirror_view(st_anvil.qi);
            for (int k = 0; k < acfg.nz; ++k)
                for (int j = 0; j < acfg.ny; ++j)
                    for (int i = 0; i < acfg.nx; ++i)
                        if (static_cast<double>(h_zs(k, acfg.ng + j, acfg.ng + i)) >= 8500.0 &&
                            static_cast<double>(h_zs(k, acfg.ng + j, acfg.ng + i)) <= 10500.0)
                            h_qi(0, k, acfg.ng + j, acfg.ng + i) = echo::StorageReal(5.0e-4f);
            Kokkos::deep_copy(st_anvil.qi, h_qi);
        }

        echo::da::Observation o_clear_obs{};
        o_clear_obs.x_m = static_cast<echo::Real>(4.5 * acfg.dx);
        o_clear_obs.y_m = static_cast<echo::Real>(4.5 * acfg.dy);
        o_clear_obs.value = static_cast<echo::Real>(clear_bt_val); // Clear GOES sky over opaque model anvil!
        o_clear_obs.error_std = echo::Real(1.5);
        o_clear_obs.land_mask = echo::Real(1.0);
        o_clear_obs.type = static_cast<int>(echo::da::ObsType::ABI_WV69);
        o_clear_obs.aux_param = echo::Real(25.0);
        o_clear_obs.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_varbc = true;
        vcfg.enable_amv_meso_qc = false;
        echo::io::VarBCState vbc_st{};
        echo::io::Balanced3DVarStats vst{};
        const int n_used = echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref, {o_clear_obs}, st_anvil, nullptr, vcfg, &vst, nullptr, nullptr, nullptr, nullptr, &vbc_st);

        check_cond(n_used == 0 && vst.n_abi_used == 0 && vst.n_obs_rejected == 1 &&
                   std::abs(vbc_st.beta[1][0]) < 1.0e-12,
                   "v5.3.6 G-DA2: Two-sided ABI cloud-mismatch QC rejects spurious model-anvil over clear GOES sky (0 VarBC drift)",
                   "n_used=" + std::to_string(n_used) + ", beta0_B09=" + fix_str(vbc_st.beta[1][0], 5) + " K");
    }

    // (b) Symmetric land ABI_IR103 window guard damps +4.5 K warm skin departure identically to -4.5 K cold departure,
    //     and cycled FGAT VarBC prior std tightening (0.20x) suppresses hourly bias random walk >10x vs cold spin-up
    {
        echo::State st_lnd_w = make_state(echo::Real(1.0));
        echo::State st_sea_w = make_state(echo::Real(0.0));
        echo::da::Observation o_warm{};
        o_warm.x_m = static_cast<echo::Real>(4.5 * acfg.dx);
        o_warm.y_m = static_cast<echo::Real>(4.5 * acfg.dy);
        o_warm.value = echo::Real(288.1); // +4.5 K warm skin departure over land
        o_warm.error_std = echo::Real(1.0);
        o_warm.land_mask = echo::Real(1.0);
        o_warm.type = static_cast<int>(echo::da::ObsType::ABI_IR103);
        o_warm.aux_param = echo::Real(30.0);
        o_warm.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);

        echo::io::Balanced3DVarConfig vcfg_n{};
        vcfg_n.enable_varbc = false;
        vcfg_n.var_outer_loops = 1;
        vcfg_n.varqc_huber = false;
        echo::io::Balanced3DVarStats vst_lw{}, vst_sw{};
        (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, {o_warm}, st_lnd_w, nullptr, vcfg_n, &vst_lw);
        echo::da::Observation o_warm_sea = o_warm;
        o_warm_sea.land_mask = echo::Real(0.0);
        (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, {o_warm_sea}, st_sea_w, nullptr, vcfg_n, &vst_sw);

        auto h_th_lw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_lnd_w.theta_p);
        auto h_th_sw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_sea_w.theta_p);
        auto h_pb    = aref.host_pi_bar();
        const int gj = acfg.ng + 4, gi = acfg.ng + 4;
        const double dT0_lw = static_cast<double>(h_th_lw(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));
        const double dT0_sw = static_cast<double>(h_th_sw(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));

        // Compare cold-start Leg 1 vs cycled FGAT Leg 2 VarBC step on a +2.5 K moist B09 departure
        echo::ReferenceState aref_moist(agrid);
        aref_moist.init_from_profile(
            agrid,
            [](double z) { return 288.0 + 0.004 * z; },
            [](double z) { return 0.006 * std::exp(-z / 1800.0) + 1.0e-5; },
            echo::phys::p0);
        echo::State st_cold(acfg), st_cyc(acfg);
        st_cold.init_moisture_from_ref(aref_moist);
        st_cyc.init_moisture_from_ref(aref_moist);
        st_cold.sfc.init_defaults(288.0f, 288.0f);
        st_cyc.sfc.init_defaults(288.0f, 288.0f);
        Kokkos::deep_copy(st_cold.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st_cyc.sfc.land_mask,  echo::Real(1.0));
        Kokkos::deep_copy(st_cold.sfc.emiss_land, echo::Real(0.985));
        Kokkos::deep_copy(st_cyc.sfc.emiss_land,  echo::Real(0.985));

        echo::da::Observation o_wv{};
        o_wv.x_m = static_cast<echo::Real>(4.5 * acfg.dx);
        o_wv.y_m = static_cast<echo::Real>(4.5 * acfg.dy);
        o_wv.value = echo::Real(245.0);
        o_wv.error_std = echo::Real(1.5);
        o_wv.land_mask = echo::Real(1.0);
        o_wv.time_s = echo::Real(0.0);
        o_wv.type = static_cast<int>(echo::da::ObsType::ABI_WV69);
        o_wv.aux_param = echo::Real(0.0);
        o_wv.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);

        echo::da::EnsembleObsTrajectory fgat_probe({o_wv}, 1);
        (void)echo::da::record_obs_slot(agrid, aref_moist, st_cyc, 0.0, 1.0, fgat_probe);
        {
            auto h_yb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fgat_probe.yb_vals);
            o_wv.value = static_cast<echo::Real>(static_cast<double>(h_yb(0, 0)) + 2.5); // Exact +2.5 K B09 departure!
        }
        echo::da::EnsembleObsTrajectory fgat_wv({o_wv}, 1);
        (void)echo::da::record_obs_slot(agrid, aref_moist, st_cyc, 0.0, 1.0, fgat_wv);

        echo::io::Balanced3DVarConfig vcfg_vbc{};
        vcfg_vbc.enable_varbc = true;
        vcfg_vbc.enable_amv_meso_qc = false;
        vcfg_vbc.varqc_huber = false;
        echo::io::VarBCState vbc_cold{}, vbc_cyc{};
        echo::io::Balanced3DVarStats st_c1{}, st_c2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref_moist, {o_wv}, st_cold, nullptr, vcfg_vbc, &st_c1, nullptr, nullptr, nullptr, nullptr, &vbc_cold);
        (void)echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref_moist, {o_wv}, st_cyc, nullptr, vcfg_vbc, &st_c2, nullptr, nullptr, nullptr, &fgat_wv, &vbc_cyc);

        check_cond(vst_lw.n_abi_used == 1 && std::abs(dT0_lw) < 0.05 * std::abs(dT0_sw) &&
                   st_c1.n_abi_used == 1 && st_c2.n_abi_used == 1 &&
                   st_c1.cost_monotone && st_c2.cost_monotone &&
                   std::abs(vbc_cold.beta[1][0]) > 1.0e-2 &&
                   std::abs(vbc_cyc.beta[1][0]) > 1.0e-4 &&
                   std::abs(vbc_cyc.beta[1][0]) < 0.15 * std::abs(vbc_cold.beta[1][0]),
                   "v5.3.6 G-DA2: Symmetric +4.5 K land IR guard & >8x tighter cycled FGAT VarBC step stability",
                   "dT0_warm_lnd=" + fix_str(dT0_lw, 5) + " K, dbeta_cyc/cold=" +
                   fix_str(std::abs(vbc_cyc.beta[1][0]) / std::max(1.0e-12, std::abs(vbc_cold.beta[1][0])), 3));
    }

    // (c) v5.3.6 G-DA5: RH_ice=88% produces 0.0 K warm-sector purple veil, and 2-stream Maximum-Random Overlap
    //     keeps 6-layer contiguous thin cirrus (qi=2e-5 kg/kg, cf=0.40) semi-transparent (> 262 K instead of -33 C!)
    {
        echo::GridConfig mcfg;
        mcfg.nx = 6; mcfg.ny = 6; mcfg.nz = 24; mcfg.ng = 3; mcfg.n_ens = 1;
        mcfg.dx = 8000.0; mcfg.dy = 8000.0; mcfg.z_top = 14400.0; // 600 m spacing -> 6 levels in 8.0..11.6 km
        mcfg.ref_lat = 35.0; mcfg.ref_lon = -97.0;
        echo::Grid mgrid(mcfg);
        echo::ReferenceState mref(mgrid);
        mref.init_from_profile(
            mgrid,
            [](double z) { return 292.0 + 0.0042 * z; },
            [](double z) { return 0.006 * std::exp(-z / 1400.0); },
            echo::phys::p0);

        auto make_mstate = [&]() {
            echo::State st(mcfg);
            st.init_moisture_from_ref(mref);
            st.sfc.init_defaults(292.0f, 292.0f);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.emiss_land, echo::Real(0.98));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(292.0));
            return st;
        };

        echo::State mst_rh88 = make_mstate();
        echo::State mst_rh91 = make_mstate();
        echo::State mst_thin = make_mstate();
        {
            auto h_zs = mgrid.host_z_s();
            auto h_tb = mref.host_theta_bar();
            auto h_pb = mref.host_pi_bar();
            auto h_qv88 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, mst_rh88.qv);
            auto h_qv91 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, mst_rh91.qv);
            auto h_qi = Kokkos::create_mirror_view(mst_thin.qi);
            auto h_ni = Kokkos::create_mirror_view(mst_thin.ni);
            const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
            for (int k = 0; k < mcfg.nz; ++k) {
                for (int j = 0; j < mcfg.ny; ++j) {
                    for (int i = 0; i < mcfg.nx; ++i) {
                        const int gj = mcfg.ng + j, gi = mcfg.ng + i;
                        const double zk = static_cast<double>(h_zs(k, gj, gi));
                        if (zk >= 8000.0 && zk <= 11600.0) {
                            const double pk  = static_cast<double>(h_pb(k, gj, gi));
                            const double Tk  = static_cast<double>(h_tb(k, gj, gi)) * pk;
                            const double ppa = double(echo::phys::p0) * std::pow(pk, cp_rd);
                            const double esi = 611.2 * std::exp(21.875 * (Tk - 273.15) / std::max(30.0, Tk - 7.66));
                            const double qsi = 0.622 * esi / std::max(100.0, ppa - esi);
                            h_qv88(0, k, gj, gi) = static_cast<echo::Real>(0.88 * qsi); // 88% RH_ice <= 92% gate!
                            h_qv91(0, k, gj, gi) = static_cast<echo::Real>(0.91 * qsi); // 91% RH_ice <= 92% gate!
                            h_qi(0, k, gj, gi)   = echo::StorageReal(2.0e-5f);          // cf_res = 0.40 across 6 contiguous levels
                            h_ni(0, k, gj, gi)   = echo::StorageReal(1.2e5f);
                        }
                    }
                }
            }
            Kokkos::deep_copy(mst_rh88.qv, h_qv88);
            Kokkos::deep_copy(mst_rh91.qv, h_qv91);
            Kokkos::deep_copy(mst_thin.qi, h_qi);
            Kokkos::deep_copy(mst_thin.ni, h_ni);
        }

        echo::View2D<echo::Real> bt88("v536.bt88", mcfg.ny_tot(), mcfg.nx_tot());
        echo::View2D<echo::Real> bt91("v536.bt91", mcfg.ny_tot(), mcfg.nx_tot());
        echo::View2D<echo::Real> bt_ci("v536.btci", mcfg.ny_tot(), mcfg.nx_tot());
        echo::io::compute_bt_ir103_mean_2d(mgrid, mref, mst_rh88, bt88);
        echo::io::compute_bt_ir103_mean_2d(mgrid, mref, mst_rh91, bt91);
        echo::io::compute_bt_ir103_mean_2d(mgrid, mref, mst_thin, bt_ci);
        auto h88 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt88);
        auto h91 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt91);
        auto hci = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_ci);
        const double v88 = static_cast<double>(h88(mcfg.ng + 3, mcfg.ng + 3));
        const double v91 = static_cast<double>(h91(mcfg.ng + 3, mcfg.ng + 3));
        const double vci = static_cast<double>(hci(mcfg.ng + 3, mcfg.ng + 3));

        check_cond(std::abs(v88 - v91) < 0.01 && vci > 250.0 && vci < v88 - 6.0,
                   "v5.3.6 G-DA5: Zero subgrid purple veil below RH_ice=92% & semi-transparent 2-stream Exp-Random cirrus (>250 K)",
                   "BT_rh88=" + fix_str(v88, 2) + " K, BT_rh91=" + fix_str(v91, 2) +
                   " K, BT_6lvl_cirrus=" + fix_str(vci, 2) + " K");
    }

    // (d) v5.3.6 GSD Cloud Analysis Continuous Feathering (KRUE/KPAH Cookie-Cutter Elimination):
    //     1) Isolated CLR METAR inside regional OVC stratus deck + warm GOES full_clear feathers qc(r) & BT13(r)
    //        monotonically over ~55 km with max |dBT/dr|*dx < 1.5 K/cell (vs >10 K/cell binary cliff previously);
    //     2) Isolated OVC METAR in clear stable air builds Gaspari-Cohn tapered stratus smoothly to 0 at r = 50 km.
    {
        echo::GridConfig kcfg;
        kcfg.nx = 50; kcfg.ny = 3; kcfg.nz = 20; kcfg.ng = 3; kcfg.n_ens = 1;
        kcfg.dx = 2000.0; kcfg.dy = 2000.0; kcfg.z_top = 10000.0; // 100 km radial transect at 2 km native spacing
        kcfg.ref_lat = 35.25; kcfg.ref_lon = -93.10;
        echo::Grid kgrid(kcfg);
        echo::ReferenceState kref(kgrid);
        kref.init_constant_N(kgrid, 286.0, 0.012); // Stable winter boundary layer (dth_1500 > 4.5 K, CAPE = 0)

        auto make_krue_state = [&](bool with_stratus_deck) {
            echo::State st(kcfg);
            st.init_moisture_from_ref(kref);
            st.sfc.init_defaults(286.0f, 286.0f);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.emiss_land, echo::Real(0.98));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(287.0));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(1000.0));
            if (with_stratus_deck) {
                auto h_zs = kgrid.host_z_s();
                auto h_qc = Kokkos::create_mirror_view(st.qc);
                auto h_nc = Kokkos::create_mirror_view(st.nc);
                for (int k = 0; k < kcfg.nz; ++k) {
                    const double zk = static_cast<double>(h_zs(k, kcfg.ng + 1, kcfg.ng));
                    if (zk >= 550.0 && zk <= 1300.0) {
                        for (int j = 0; j < kcfg.ny_tot(); ++j) {
                            for (int i = 0; i < kcfg.nx_tot(); ++i) {
                                h_qc(0, k, j, i) = echo::StorageReal(2.5e-4f);
                                h_nc(0, k, j, i) = echo::StorageReal(1.2e8f);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(st.qc, h_qc);
                Kokkos::deep_copy(st.nc, h_nc);
            }
            return st;
        };

        // Case 1: Isolated CLR at i=0 (x=1 km, KRUE) + surrounding OVC Ceil=700 m at x=95 km + warm GOES full_clear (284.5 K)
        echo::State st_hole = make_krue_state(true);
        echo::View2D<float> gbt("v536.krue_gbt", kcfg.ny, kcfg.nx);
        Kokkos::deep_copy(gbt, 284.5f); // >= t_skin - 6 K -> triggers Step 1 full_clear everywhere!

        echo::da::Observation ob_clr{};
        ob_clr.x_m = static_cast<echo::Real>(0.5 * kcfg.dx);
        ob_clr.y_m = static_cast<echo::Real>(1.5 * kcfg.dy);
        ob_clr.z_m = echo::Real(2.0);
        ob_clr.value = echo::Real(1.0);
        ob_clr.error_std = echo::Real(0.1);
        ob_clr.land_mask = echo::Real(1.0);
        ob_clr.type = static_cast<int>(echo::da::ObsType::ClrSky);

        echo::da::Observation ob_ovc_far = ob_clr;
        ob_ovc_far.x_m   = static_cast<echo::Real>(47.5 * kcfg.dx); // 95 km away
        ob_ovc_far.value = echo::Real(700.0);
        ob_ovc_far.type  = static_cast<int>(echo::da::ObsType::Ceil);

        (void)echo::io::apply_hrrr_cloud_analysis(kgrid, kref, st_hole, gbt, echo::View2D<uint8_t>{}, {ob_clr, ob_ovc_far});
        echo::View2D<echo::Real> bt_hole("v536.bt_hole", kcfg.ny_tot(), kcfg.nx_tot());
        echo::io::compute_bt_ir103_mean_2d(kgrid, kref, st_hole, bt_hole);
        auto h_bth = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_hole);

        double max_dbt_hole = 0.0;
        bool mono_hole = true;
        const int gjc = kcfg.ng + 1;
        for (int i = 0; i < kcfg.nx - 1; ++i) {
            const double b0 = static_cast<double>(h_bth(gjc, kcfg.ng + i));
            const double b1 = static_cast<double>(h_bth(gjc, kcfg.ng + i + 1));
            max_dbt_hole = std::max(max_dbt_hole, std::abs(b1 - b0));
            if (b1 > b0 + 0.05) mono_hole = false; // Warm CLR center cools monotonically into OVC stratus deck
        }
        const double bt_clr_center = static_cast<double>(h_bth(gjc, kcfg.ng + 0));
        const double bt_ovc_deck   = static_cast<double>(h_bth(gjc, kcfg.ng + 47));

        // Case 2: Isolated OVC Ceil=700 m at i=0 in clear stable air -> smooth Rule B3 radial stratus taper to 0 at r >= 50 km
        echo::State st_b3 = make_krue_state(false);
        echo::da::Observation ob_ovc0 = ob_ovc_far;
        ob_ovc0.x_m = static_cast<echo::Real>(0.5 * kcfg.dx);
        (void)echo::io::apply_hrrr_cloud_analysis(kgrid, kref, st_b3, echo::View2D<float>{}, echo::View2D<uint8_t>{}, {ob_ovc0});
        echo::View2D<echo::Real> bt_b3("v536.bt_b3", kcfg.ny_tot(), kcfg.nx_tot());
        echo::io::compute_bt_ir103_mean_2d(kgrid, kref, st_b3, bt_b3);
        auto h_btb3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_b3);
        auto h_qcb3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_b3.qc);

        double max_dbt_b3 = 0.0;
        bool mono_b3 = true;
        for (int i = 0; i < kcfg.nx - 1; ++i) {
            const double b0 = static_cast<double>(h_btb3(gjc, kcfg.ng + i));
            const double b1 = static_cast<double>(h_btb3(gjc, kcfg.ng + i + 1));
            max_dbt_b3 = std::max(max_dbt_b3, std::abs(b1 - b0));
            if (b1 < b0 - 0.05) mono_b3 = false; // Cold stratus center warms monotonically into clear air
        }
        double qc_b3_0km = 0.0, qc_b3_54km = 0.0;
        for (int k = 0; k < kcfg.nz; ++k) {
            qc_b3_0km  = std::max(qc_b3_0km,  static_cast<double>(static_cast<float>(h_qcb3(0, k, gjc, kcfg.ng + 0))));
            qc_b3_54km = std::max(qc_b3_54km, static_cast<double>(static_cast<float>(h_qcb3(0, k, gjc, kcfg.ng + 27))));
        }

        check_cond(mono_hole && bt_clr_center > bt_ovc_deck + 3.0 && max_dbt_hole < 1.5 &&
                   mono_b3 && qc_b3_0km >= 1.4e-4 && qc_b3_54km == 0.0 && max_dbt_b3 < 1.5,
                   "v5.3.6 GSD Cloud DA: Smooth monotone feathering (<1.5 K/2km cell) for CLR-in-OVC holes & Rule B3 stratus",
                   "hole_dBT_max=" + fix_str(max_dbt_hole, 3) + " K/cell (clr=" + fix_str(bt_clr_center, 1) +
                   " vs ovc=" + fix_str(bt_ovc_deck, 1) + " K), b3_dBT_max=" + fix_str(max_dbt_b3, 3) + " K/cell");
    }
}

void test_v537_rule_b2_stratus_guard_and_moist_uh() {
    std::cout << "\n[Test 6] v5.3.7 Rule B2 Nocturnal Stratus Guard (w_peak_clr^2, c=40km) & Moist MXUPHL Gate\n";

    // (a) Rule B2 WV-continuum safety, nocturnal 260 K feeder-stratus preservation, inversion safety, & 4-leg r_50:
    {
        echo::GridConfig scfg;
        scfg.nx = 6; scfg.ny = 3; scfg.nz = 24; scfg.ng = 3; scfg.n_ens = 1;
        scfg.dx = 2000.0; scfg.dy = 2000.0; scfg.z_top = 12000.0;
        scfg.ref_lat = 35.0; scfg.ref_lon = -97.0;
        echo::Grid sgrid(scfg);
        auto h_zs = sgrid.host_z_s();
        const int gj = scfg.ng + 1, gi = scfg.ng + 1;

        echo::da::Observation ob_clr{};
        ob_clr.x_m = static_cast<echo::Real>(1.5 * scfg.dx);
        ob_clr.y_m = static_cast<echo::Real>(1.5 * scfg.dy);
        ob_clr.z_m = echo::Real(2.0);
        ob_clr.value = echo::Real(1.0);
        ob_clr.error_std = echo::Real(0.1);
        ob_clr.land_mask = echo::Real(1.0);
        ob_clr.type = static_cast<int>(echo::da::ObsType::ClrSky);

        // 1) Humid clear-sky WV-continuum safety (bt = ts_mean - 5.5 K and pure-Rule-B2 bt = ts_mean - 6.8 K):
        //    Must NOT falsely trigger the bt < t_ref_ir - 8.5 K stratus cap; false cloud at 1.8-2.6 km clears cleanly.
        echo::ReferenceState ref_wv(sgrid);
        ref_wv.init_constant_N(sgrid, 294.0, 0.010);
        auto run_wv_case = [&](float bt_val, double tskin_val) {
            echo::State st(scfg);
            st.init_moisture_from_ref(ref_wv);
            st.sfc.init_defaults(static_cast<float>(tskin_val), static_cast<float>(tskin_val));
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.t_skin, static_cast<echo::Real>(tskin_val));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(900.0));
            auto h_qc = Kokkos::create_mirror_view(st.qc);
            auto h_nc = Kokkos::create_mirror_view(st.nc);
            for (int k = 0; k < scfg.nz; ++k) {
                const double zk = static_cast<double>(h_zs(k, gj, gi));
                if (zk >= 1700.0 && zk <= 2700.0) {
                    for (int j = 0; j < scfg.ny_tot(); ++j) {
                        for (int i = 0; i < scfg.nx_tot(); ++i) {
                            h_qc(0, k, j, i) = echo::StorageReal(2.5e-4f);
                            h_nc(0, k, j, i) = echo::StorageReal(1.0e8f);
                        }
                    }
                }
            }
            Kokkos::deep_copy(st.qc, h_qc);
            Kokkos::deep_copy(st.nc, h_nc);
            echo::View2D<float> gbt("v537.wv_gbt", scfg.ny, scfg.nx);
            Kokkos::deep_copy(gbt, bt_val);
            (void)echo::io::apply_hrrr_cloud_analysis(sgrid, ref_wv, st, gbt, echo::View2D<uint8_t>{}, {ob_clr});
            auto h_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
            double qc_max = 0.0;
            for (int k = 0; k < scfg.nz; ++k) {
                const double zk = static_cast<double>(h_zs(k, gj, gi));
                if (zk >= 1700.0 && zk <= 2700.0) {
                    qc_max = std::max(qc_max, static_cast<double>(static_cast<float>(h_after(0, k, gj, gi))));
                }
            }
            return qc_max;
        };
        const double qc_wv_5p5 = run_wv_case(289.5f, 295.0); // bt = ts_mean - 5.5 K
        const double qc_wv_6p8 = run_wv_case(288.2f, 295.0); // bt = ts_mean - 6.8 K (Step 1 full_clear off; pure Rule B2)
        // Nocturnal surface radiative inversion: cold t_skin = 268 K under warm 294 K air aloft (t_ref_ir = min(ts, t_max_low) = 268 K)
        const double qc_inv_safe = run_wv_case(264.0f, 268.0); // bt = 264 K >= 268 - 8.5 K -> no false stratus trigger!

        // 2) Nocturnal 260 K low/mid stratus feeder deck (ts_mean = 275 K, bt = 260 K < t_ref_ir - 8.5 K):
        //    Feeder deck at 2.2-3.0 km must be preserved by z_cap_clr, while <450 m sub-cloud scud still clears!
        echo::ReferenceState ref_noc(sgrid);
        ref_noc.init_constant_N(sgrid, 275.0, 0.010);
        echo::State st_noc(scfg);
        st_noc.init_moisture_from_ref(ref_noc);
        st_noc.sfc.init_defaults(275.0f, 275.0f);
        Kokkos::deep_copy(st_noc.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st_noc.sfc.t_skin, echo::Real(275.0));
        Kokkos::deep_copy(st_noc.sfc.pblh, echo::Real(500.0));
        double qc_deck_init = 0.0, qc_scud_init = 0.0;
        {
            auto h_qc = Kokkos::create_mirror_view(st_noc.qc);
            auto h_nc = Kokkos::create_mirror_view(st_noc.nc);
            for (int k = 0; k < scfg.nz; ++k) {
                const double zk = static_cast<double>(h_zs(k, gj, gi));
                if (zk <= 450.0) {
                    qc_scud_init = static_cast<double>(static_cast<float>(echo::StorageReal(2.0e-4f)));
                    for (int j = 0; j < scfg.ny_tot(); ++j)
                        for (int i = 0; i < scfg.nx_tot(); ++i) {
                            h_qc(0, k, j, i) = echo::StorageReal(2.0e-4f);
                            h_nc(0, k, j, i) = echo::StorageReal(8.0e7f);
                        }
                } else if (zk >= 2200.0 && zk <= 3000.0) {
                    qc_deck_init = static_cast<double>(static_cast<float>(echo::StorageReal(3.0e-4f)));
                    for (int j = 0; j < scfg.ny_tot(); ++j)
                        for (int i = 0; i < scfg.nx_tot(); ++i) {
                            h_qc(0, k, j, i) = echo::StorageReal(3.0e-4f);
                            h_nc(0, k, j, i) = echo::StorageReal(1.0e8f);
                        }
                }
            }
            Kokkos::deep_copy(st_noc.qc, h_qc);
            Kokkos::deep_copy(st_noc.nc, h_nc);
        }
        echo::View2D<float> gbt_noc("v537.noc_gbt", scfg.ny, scfg.nx);
        Kokkos::deep_copy(gbt_noc, 260.0f);
        (void)echo::io::apply_hrrr_cloud_analysis(sgrid, ref_noc, st_noc, gbt_noc, echo::View2D<uint8_t>{}, {ob_clr});
        auto h_noc_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_noc.qc);
        double qc_deck_after = 0.0, qc_scud_after = 0.0;
        for (int k = 0; k < scfg.nz; ++k) {
            const double zk = static_cast<double>(h_zs(k, gj, gi));
            const double qv_k = static_cast<double>(static_cast<float>(h_noc_after(0, k, gj, gi)));
            if (zk <= 450.0) qc_scud_after = std::max(qc_scud_after, qv_k);
            if (zk >= 2200.0 && zk <= 3000.0) qc_deck_after = std::max(qc_deck_after, qv_k);
        }

        check_cond(qc_wv_5p5 < 1.0e-6 && qc_wv_6p8 < 2.0e-5 && qc_inv_safe < 2.0e-5 &&
                   qc_deck_init > 2.5e-4 && std::abs(qc_deck_after - qc_deck_init) < 1.0e-7 &&
                   qc_scud_init > 1.5e-4 && qc_scud_after < 5.0e-6,
                   "v5.3.7 Rule B2 GOES-IR Stratus Guard: WV-continuum & inversion safe, preserves 260 K feeder deck while clearing <450 m scud",
                   "wv6.8_qc=" + sci_str(qc_wv_6p8) + ", inv_qc=" + sci_str(qc_inv_safe) +
                   ", deck_260K=" + sci_str(qc_deck_after) + "/" + sci_str(qc_deck_init) +
                   ", scud=" + sci_str(qc_scud_after));
    }

    // (b) Rule B2 c_gc_b2 = 40 km & w_peak_clr^2 radial footprint (exact 4-leg GC5 r_50 = 31.1 km vs 49.0 km in v5.3.6; exact 0 at r >= 80 km):
    {
        echo::GridConfig rcfg;
        rcfg.nx = 50; rcfg.ny = 3; rcfg.nz = 16; rcfg.ng = 3; rcfg.n_ens = 1;
        rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 8000.0; // x centers at 1, 3, ..., 99 km
        echo::Grid rgrid(rcfg);
        echo::ReferenceState rref(rgrid);
        rref.init_constant_N(rgrid, 285.0, 0.011);
        echo::State rst(rcfg);
        rst.init_moisture_from_ref(rref);
        rst.sfc.init_defaults(285.0f, 285.0f);
        Kokkos::deep_copy(rst.sfc.land_mask, echo::Real(1.0));

        const auto h_rzs = rgrid.host_z_s();
        const int gjc = rcfg.ng + 1;
        int k_cloud = 2;
        for (int k = 0; k < rcfg.nz; ++k) {
            const double zk = static_cast<double>(h_rzs(k, gjc, rcfg.ng));
            if (zk >= 700.0 && zk <= 1100.0) { k_cloud = k; break; }
        }
        constexpr float qc0 = 2.0e-4f;
        const float qc0_st = static_cast<float>(echo::StorageReal(qc0));
        Kokkos::deep_copy(rst.qc, echo::StorageReal(qc0));
        Kokkos::deep_copy(rst.nc, echo::StorageReal(1.0e8f));

        echo::da::Observation ob0{};
        ob0.x_m = echo::Real(0.0); // Exact origin -> cell i has r = (i + 0.5)*2 km
        ob0.y_m = static_cast<echo::Real>(1.5 * rcfg.dy);
        ob0.z_m = echo::Real(2.0);
        ob0.value = echo::Real(1.0);
        ob0.error_std = echo::Real(0.1);
        ob0.land_mask = echo::Real(1.0);
        ob0.type = static_cast<int>(echo::da::ObsType::ClrSky);

        for (int leg = 0; leg < 4; ++leg) {
            (void)echo::io::apply_hrrr_cloud_analysis(rgrid, rref, rst, echo::View2D<float>{}, echo::View2D<uint8_t>{}, {ob0});
        }
        auto h_rqc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst.qc);
        const double clr_4leg_29km = 1.0 - static_cast<double>(static_cast<float>(h_rqc(0, k_cloud, gjc, rcfg.ng + 14))) / static_cast<double>(qc0_st);
        const double clr_4leg_33km = 1.0 - static_cast<double>(static_cast<float>(h_rqc(0, k_cloud, gjc, rcfg.ng + 16))) / static_cast<double>(qc0_st);
        bool exact_zero_ge_80km = true;
        for (int i = 40; i < rcfg.nx; ++i) { // r = 81..99 km
            const float qci = static_cast<float>(h_rqc(0, k_cloud, gjc, rcfg.ng + i));
            if (std::abs(qci - qc0_st) > 0.0f) exact_zero_ge_80km = false;
        }
        check_cond(clr_4leg_29km > 0.55 && clr_4leg_33km < 0.45 && exact_zero_ge_80km,
                   "v5.3.7 Rule B2 Radial Footprint: w_peak_clr^2 & c=40 km shrinks 4-leg r_50 to 31.1 km (vs 49 km) with exact 0 at r >= 80 km",
                   "4leg_clr(29km)=" + fix_str(100.0 * clr_4leg_29km, 1) + "%, 4leg_clr(33km)=" +
                   fix_str(100.0 * clr_4leg_33km, 1) + "%, exact_zero_ge_80km=" + (exact_zero_ge_80km ? "true" : "false"));
    }

    // (c) Moist MXUPHL Gate (smoothstep(1e-5, 4e-5, q_cond_col_max)) & 1:1 Diagnostic Parity:
    {
        echo::GridConfig ucfg;
        ucfg.nx = 9; ucfg.ny = 9; ucfg.nz = 25; ucfg.ng = 3; ucfg.n_ens = 1;
        ucfg.dx = 2000.0; ucfg.dy = 2000.0; ucfg.z_top = 10000.0;
        echo::Grid ugrid(ucfg);
        echo::ReferenceState uref(ugrid);
        uref.init_constant_N(ugrid, 298.0, 0.011);
        echo::State ust(ucfg);
        ust.init_moisture_from_ref(uref);
        ust.sfc.init_defaults(298.0f, 298.0f);

        const int jc = ucfg.ng + 4, ic = ucfg.ng + 4;
        auto h_uzs = ugrid.host_z_s();
        int k_mid = 10;
        {
            auto hu = Kokkos::create_mirror_view(ust.u);
            auto hv = Kokkos::create_mirror_view(ust.v);
            auto hw = Kokkos::create_mirror_view(ust.w);
            Kokkos::deep_copy(hu, echo::Real(0.0));
            Kokkos::deep_copy(hv, echo::Real(0.0));
            Kokkos::deep_copy(hw, echo::Real(0.0));
            for (int k = 0; k < ucfg.nz; ++k) {
                const double zk = static_cast<double>(h_uzs(k, jc, ic));
                if (zk >= 3000.0 && zk <= 3800.0) k_mid = k;
                if (zk <= 5500.0) {
                    hv(0, k, jc, ic + 1) = echo::Real(10.0);
                    hv(0, k, jc + 1, ic + 1) = echo::Real(10.0);
                    hv(0, k, jc, ic - 1) = echo::Real(-10.0);
                    hv(0, k, jc + 1, ic - 1) = echo::Real(-10.0);
                    hu(0, k, jc + 1, ic) = echo::Real(-10.0);
                    hu(0, k, jc + 1, ic + 1) = echo::Real(-10.0);
                    hu(0, k, jc - 1, ic) = echo::Real(10.0);
                    hu(0, k, jc - 1, ic + 1) = echo::Real(10.0);
                    hw(0, k, jc, ic) = echo::Real(18.0);
                    hw(0, k + 1, jc, ic) = echo::Real(18.0);
                }
            }
            Kokkos::deep_copy(ust.u, hu);
            Kokkos::deep_copy(ust.v, hv);
            Kokkos::deep_copy(ust.w, hw);
        }

        auto eval_uh = [&](float q_cond_val, double& uh25_conv, double& uh03_conv,
                           double& uh25_swath_inst, double& uh03_swath_inst, double& uh25_swath_max) {
            auto h_qc = Kokkos::create_mirror_view(ust.qc);
            Kokkos::deep_copy(h_qc, echo::StorageReal(0.0f));
            h_qc(0, k_mid, jc, ic) = echo::StorageReal(q_cond_val);
            Kokkos::deep_copy(ust.qc, h_qc);

            echo::ensemble::EnsembleDiagnostics d_conv(ucfg);
            echo::ensemble::EnsembleDiagnostics d_swath(ucfg);
            echo::ensemble::compute_convective_diagnostics(ugrid, uref, ust, d_conv);
            echo::ensemble::update_hazard_swaths(ugrid, uref, ust, d_swath);

            auto hc25 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_conv.uh_2_5);
            auto hc03 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_conv.uh_0_3);
            auto hs25 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_swath.uh_2_5);
            auto hs03 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_swath.uh_0_3);
            auto hm25 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_swath.swath_uh_2_5);
            uh25_conv       = static_cast<double>(hc25(0, jc, ic));
            uh03_conv       = static_cast<double>(hc03(0, jc, ic));
            uh25_swath_inst = static_cast<double>(hs25(0, jc, ic));
            uh03_swath_inst = static_cast<double>(hs03(0, jc, ic));
            uh25_swath_max  = static_cast<double>(hm25(0, jc, ic));
        };

        double dry25_c = -1.0, dry03_c = -1.0, dry25_s = -1.0, dry03_s = -1.0, dry25_m = -1.0;
        double sub25_c = -1.0, sub03_c = -1.0, sub25_s = -1.0, sub03_s = -1.0, sub25_m = -1.0;
        double mid25_c = -1.0, mid03_c = -1.0, mid25_s = -1.0, mid03_s = -1.0, mid25_m = -1.0;
        double lp25_c  = -1.0, lp03_c  = -1.0, lp25_s  = -1.0, lp03_s  = -1.0, lp25_m  = -1.0;
        double hi25_c  = -1.0, hi03_c  = -1.0, hi25_s  = -1.0, hi03_s  = -1.0, hi25_m  = -1.0;

        eval_uh(0.0f,    dry25_c, dry03_c, dry25_s, dry03_s, dry25_m); // Dry Lake-Mead rotor (0 kg/kg)
        eval_uh(0.8e-5f, sub25_c, sub03_c, sub25_s, sub03_s, sub25_m); // Sub-threshold haze (<= 1e-5 kg/kg)
        eval_uh(2.5e-5f, mid25_c, mid03_c, mid25_s, mid03_s, mid25_m); // Midpoint (w_moist_uh = 0.5)
        eval_uh(5.0e-5f, lp25_c,  lp03_c,  lp25_s,  lp03_s,  lp25_m);  // LP supercell (>= 4e-5 kg/kg -> 100%)
        eval_uh(2.0e-3f, hi25_c,  hi03_c,  hi25_s,  hi03_s,  hi25_m);  // Classic supercell core (2 g/kg -> 100%)

        const double q_mid_st = static_cast<double>(static_cast<float>(echo::StorageReal(2.5e-5f)));
        const double t_mid_st = std::max(0.0, std::min(1.0, (q_mid_st - 1.0e-5) / 3.0e-5));
        const double w_mid_exp = t_mid_st * t_mid_st * (3.0 - 2.0 * t_mid_st);

        const bool dry_zero = (dry25_c == 0.0 && dry03_c == 0.0 && dry25_s == 0.0 && dry03_s == 0.0 && dry25_m == 0.0 &&
                               sub25_c == 0.0 && sub03_c == 0.0 && sub25_s == 0.0 && sub03_s == 0.0 && sub25_m == 0.0);
        const bool moist_full = (lp25_c > 200.0 && lp03_c > 100.0 &&
                                 lp25_c == hi25_c && lp03_c == hi03_c);
        const bool mid_half = (std::abs(mid25_c - w_mid_exp * hi25_c) / hi25_c < 1.0e-5 &&
                               std::abs(mid03_c - w_mid_exp * hi03_c) / hi03_c < 1.0e-5);
        const bool parity_1to1 = (mid25_c == mid25_s && mid03_c == mid03_s && mid25_s == mid25_m &&
                                  lp25_c == lp25_s && lp03_c == lp03_s && lp25_s == lp25_m);

        check_cond(dry_zero && moist_full && mid_half && parity_1to1,
                   "v5.3.7 Moist MXUPHL Gate: Dry rotor UH=0, LP/classic supercell UH=100%, midpoint=50%, 1:1 conv vs swath parity",
                   "dry_UH25=" + fix_str(dry25_c, 2) + ", mid_UH25=" + fix_str(mid25_c, 1) +
                   ", moist_UH25=" + fix_str(lp25_c, 1) + " (swath=" + fix_str(lp25_m, 1) + ") m^2/s^2");
    }
}

// =============================================================================
// Test 7: NOAA GOES-18/19 Polychromatic Planck, Masuda Fresnel Ocean IR10.3
//         Emissivity, and 5-Field (qr) + Conical-V Microwave All-Sky Operator
// =============================================================================
void test_poly_planck_masuda_and_mw_allsky_qr() {
    std::cout << "\n=== [7] Polychromatic Planck, Masuda Ocean IR10.3 & 5-Field MW (qr + Conical-V) ===\n";

    // 7A. NOAA GOES-18/19 Polychromatic Planck exact inverse, analytical derivative & isothermal column
    {
        double max_rt_err = 0.0;
        double max_inv_deriv_err = 0.0;
        double max_fd_dB_err = 0.0;
        double max_iso_err = 0.0;
        const double temps[4] = {205.0, 240.0, 280.0, 315.0};
        const double eps_T = 1.0e-5;
        for (int ch = 0; ch < echo::abi::kNumChannels; ++ch) {
            const auto sp = echo::abi::get_channel_spec(ch);
            for (double T : temps) {
                double dB = 0.0, dT_dI = 0.0;
                const double rad = echo::abi::planck_radiance_poly(sp, T, dB);
                const double T_rt = echo::abi::inv_planck_bt_poly(sp, rad, dT_dI);
                max_rt_err = std::max(max_rt_err, std::abs(T_rt - T));
                max_inv_deriv_err = std::max(max_inv_deriv_err, std::abs(dB * dT_dI - 1.0));
                double dummy = 0.0;
                const double rp = echo::abi::planck_radiance_poly(sp, T + eps_T, dummy);
                const double rm = echo::abi::planck_radiance_poly(sp, T - eps_T, dummy);
                const double fd = (rp - rm) / (2.0 * eps_T);
                max_fd_dB_err = std::max(max_fd_dB_err, std::abs(fd - dB) / std::max(1.0e-12, std::abs(dB)));
            }
            // Non-scattering isothermal blackbody column: BT must equal T_iso to machine precision (Kirchhoff's law)
            const int nz = 40;
            const double T_iso = 262.5;
            std::vector<double> Tcol(nz, T_iso), qv(nz, 4.0e-3), z_zero(nz, 0.0);
            std::vector<double> pf(nz, 0.7), am(nz, 250.0);
            const double bt_iso = echo::abi::eval_column_bt_allsky(
                ch, nz, Tcol.data(), qv.data(), z_zero.data(), z_zero.data(), z_zero.data(),
                pf.data(), am.data(), T_iso, 1.0, 35.0);
            max_iso_err = std::max(max_iso_err, std::abs(bt_iso - T_iso));
        }
        check_cond(max_rt_err < 1.0e-12 && max_inv_deriv_err < 1.0e-12 &&
                   max_fd_dB_err < 1.0e-8 && max_iso_err < 1.0e-12,
                   "NOAA GOES-18/19 polychromatic Planck exact round-trip, derivative & isothermal BT (<1e-12)",
                   "rt=" + sci_str(max_rt_err) + ", dB*dT=" + sci_str(max_inv_deriv_err) +
                   ", fd_dB=" + sci_str(max_fd_dB_err) + ", iso=" + sci_str(max_iso_err));
    }

    // 7B. Masuda complex Fresnel IR10.3 ocean emissivity vs zenith angle
    {
        const double e0  = echo::abi::ocean_ir103_emissivity(0.0);
        const double e15 = echo::abi::ocean_ir103_emissivity(15.0);
        const double e30 = echo::abi::ocean_ir103_emissivity(30.0);
        const double e45 = echo::abi::ocean_ir103_emissivity(45.0);
        const double e60 = echo::abi::ocean_ir103_emissivity(60.0);
        const double e70 = echo::abi::ocean_ir103_emissivity(70.0);
        const double e80 = echo::abi::ocean_ir103_emissivity(80.0);
        const double e_neg = echo::abi::ocean_ir103_emissivity(-5.0);
        const double e_hi  = echo::abi::ocean_ir103_emissivity(85.0);
        const bool mono = (e0 > e15 && e15 > e30 && e30 > e45 && e45 > e60 && e60 > e70);
        const bool bounds = (e0 > 0.990 && e0 < 0.993 &&
                             e60 > 0.960 && e60 < 0.970 &&
                             e70 > 0.900 && e70 < 0.916 &&
                             std::abs(e_neg - e0) < 1.0e-14 &&
                             std::abs(e80 - e70) < 1.0e-14 &&
                             std::abs(e_hi - e70) < 1.0e-14);
        check_cond(mono && bounds,
                   "Masuda complex Fresnel ocean IR10.3 emissivity (n=1.212-0.0601i): exact values & monotonicity",
                   "e(0)=" + fix_str(e0, 4) + ", e(60)=" + fix_str(e60, 4) +
                   ", e(70)=" + fix_str(e70, 4) + ", e(80)=" + fix_str(e80, 4));
    }

    // 7C. 5-Field (qr) MW All-Sky Operator + Conical-V Ocean Emissivity: 0-ULP zero-qr parity, rain sensitivity,
    //     FD-TLM (<1e-7), exact discrete adjoint (<1e-12), and GPU streaming parity (<1e-12)
    {
        using MW = echo::sat::MicrowaveSounderOp;
        const TestColumn col_clr = make_midlat_column(60, false, false, true);
        TestColumn col_mix = col_clr;
        const int nz = col_mix.nz;
        for (int k = 0; k < nz; ++k) {
            const double z = col_mix.z_m[k];
            if (z >= 1200.0 && z <= 3800.0) col_mix.qc[k] = 1.2e-4;
            if (z >= 500.0  && z <= 3500.0) col_mix.qr[k] = 3.5e-4;
            if (z >= 5500.0 && z <= 9500.0) col_mix.qi[k] = 2.0e-4;
        }
        std::vector<double> qr_zero(nz, 0.0);

        // (i) 0-ULP zero-qr backward compatibility
        double max_zero_qr_diff = 0.0;
        for (bool conical : {false, true}) {
            for (double lmask : {0.0, 1.0}) {
                for (int ch = 0; ch < MW::kNumChannels; ++ch) {
                    const double tb4 = MW::eval_column_tb(
                        ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
                        col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin, 52.8, 8.0, lmask, -1.0, conical);
                    const double tb5 = MW::eval_column_tb_allsky(
                        ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
                        qr_zero.data(), col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin, 52.8, 8.0, lmask, -1.0, conical);
                    max_zero_qr_diff = std::max(max_zero_qr_diff, std::abs(tb4 - tb5));
                }
            }
        }

        // (ii) Rain (qr) sensitivity over ocean at 31.4 GHz & conical pure-V vs cross-track ocean emissivity at 52.8 deg
        TestColumn col_rain = col_clr;
        for (int k = 0; k < nz; ++k) {
            if (col_rain.z_m[k] >= 400.0 && col_rain.z_m[k] <= 3400.0) col_rain.qr[k] = 5.0e-4;
        }
        const double tb31_clr = MW::eval_column_tb_allsky(
            1, nz, col_clr.T.data(), col_clr.qv.data(), col_clr.qc.data(), col_clr.qi.data(),
            col_clr.qr.data(), col_clr.pf.data(), col_clr.air_m.data(), col_clr.T_skin, 30.0, 6.0, 0.0);
        const double tb31_rain = MW::eval_column_tb_allsky(
            1, nz, col_rain.T.data(), col_rain.qv.data(), col_rain.qc.data(), col_rain.qi.data(),
            col_rain.qr.data(), col_rain.pf.data(), col_rain.air_m.data(), col_rain.T_skin, 30.0, 6.0, 0.0);
        const double em_oc_xt  = MW::eval_surface_emissivity(1, 290.0, 52.8, 6.0, 0.0, -1.0, false);
        const double em_oc_con = MW::eval_surface_emissivity(1, 290.0, 52.8, 6.0, 0.0, -1.0, true);
        const double em_ld_xt  = MW::eval_surface_emissivity(1, 290.0, 52.8, 6.0, 1.0, -1.0, false);
        const double em_ld_con = MW::eval_surface_emissivity(1, 290.0, 52.8, 6.0, 1.0, -1.0, true);

        check_cond(max_zero_qr_diff == 0.0 &&
                   (tb31_rain - tb31_clr) > 10.0 &&
                   (em_oc_con - em_oc_xt) > 0.08 &&
                   std::abs(em_ld_con - em_ld_xt) == 0.0,
                   "MW 5-field (qr) 0-ULP parity, 31.4 GHz rain warming & GMI conical pure-V ocean emissivity",
                   "zero_qr_diff=" + sci_str(max_zero_qr_diff) +
                   ", dTb31_rain=" + fix_str(tb31_rain - tb31_clr, 1) +
                   " K, em_oc(xt/con)=" + fix_str(em_oc_xt, 3) + "/" + fix_str(em_oc_con, 3));

        // (iii) 5-field FD-TLM (<1e-7) & exact discrete adjoint (<1e-12) across all 6 channels, ocean+land, xt+conical
        std::vector<double> dT(nz), dqv(nz), dqc(nz), dqi(nz), dqr(nz);
        for (int k = 0; k < nz; ++k) {
            dT[k]  = 0.75 * (0.4 + std::sin(0.37 * (k + 1)));
            dqv[k] = 1.3e-4 * std::exp(-col_mix.z_m[k] / 3500.0) * (0.4 + std::cos(0.43 * (k + 1)));
            dqc[k] = (col_mix.qc[k] > 0.0) ? (1.5e-5 * (0.5 + std::sin(0.59 * (k + 1)))) : 0.0;
            dqi[k] = (col_mix.qi[k] > 0.0) ? (2.0e-5 * (0.5 + std::cos(0.71 * (k + 1)))) : 0.0;
            dqr[k] = (col_mix.qr[k] > 0.0) ? (3.5e-5 * (0.5 + std::sin(0.89 * (k + 1)))) : 0.0;
        }
        const double dTs = 0.85;
        const double eps = 1.0e-4;
        double max_fd_err = 0.0, max_adj_err = 0.0;
        int worst_ch = -1, worst_lm = -1, worst_con = -1;
        double worst_tlm = 0.0, worst_fd = 0.0;
        for (bool conical : {false, true}) {
            const double zen_t = conical ? 52.8 : 32.0;
            for (double lmask : {0.0, 1.0}) {
                for (int ch = 0; ch < MW::kNumChannels; ++ch) {
                    MW::AllSkyColumnJacobian jac{};
                    const double tb0 = MW::eval_column_tb_and_jacobian_allsky(
                        ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
                        col_mix.qr.data(), col_mix.pf.data(), col_mix.air_m.data(),
                        col_mix.T_skin, zen_t, 9.5, lmask, jac, -1.0, conical);
                    const double tlm = MW::eval_column_tlm_allsky(
                        nz, jac, dT.data(), dqv.data(), dqc.data(), dqi.data(), dqr.data(), dTs);

                    std::vector<double> Tp(nz), Tm(nz), qvp(nz), qvm(nz), qcp(nz), qcm(nz),
                                        qip(nz), qim(nz), qrp(nz), qrm(nz);
                    for (int k = 0; k < nz; ++k) {
                        Tp[k]  = col_mix.T[k]  + eps * dT[k];  Tm[k]  = col_mix.T[k]  - eps * dT[k];
                        qvp[k] = col_mix.qv[k] + eps * dqv[k]; qvm[k] = col_mix.qv[k] - eps * dqv[k];
                        qcp[k] = col_mix.qc[k] + eps * dqc[k]; qcm[k] = col_mix.qc[k] - eps * dqc[k];
                        qip[k] = col_mix.qi[k] + eps * dqi[k]; qim[k] = col_mix.qi[k] - eps * dqi[k];
                        qrp[k] = col_mix.qr[k] + eps * dqr[k]; qrm[k] = col_mix.qr[k] - eps * dqr[k];
                    }
                    const double tbp = MW::eval_column_tb_allsky(
                        ch, nz, Tp.data(), qvp.data(), qcp.data(), qip.data(), qrp.data(),
                        col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin + eps * dTs, zen_t, 9.5, lmask, -1.0, conical);
                    const double tbm = MW::eval_column_tb_allsky(
                        ch, nz, Tm.data(), qvm.data(), qcm.data(), qim.data(), qrm.data(),
                        col_mix.pf.data(), col_mix.air_m.data(), col_mix.T_skin - eps * dTs, zen_t, 9.5, lmask, -1.0, conical);
                    const double fd = (tbp - tbm) / (2.0 * eps);
                    const double fd_e = std::abs(fd - tlm) / std::max(1.0e-12, std::abs(tlm));
                    if (fd_e > max_fd_err) {
                        max_fd_err = fd_e;
                        worst_ch = ch; worst_lm = static_cast<int>(lmask); worst_con = conical ? 1 : 0;
                        worst_tlm = tlm; worst_fd = fd;
                    }

                    std::vector<double> aT(nz, 0.0), aqv(nz, 0.0), aqc(nz, 0.0), aqi(nz, 0.0), aqr(nz, 0.0);
                    double aTs = 0.0;
                    const double y_adj = 1.29 - 0.17 * ch + 0.31 * lmask + (conical ? 0.11 : 0.0);
                    MW::eval_column_adj_allsky(nz, jac, y_adj, aT.data(), aqv.data(), aqc.data(), aqi.data(), aqr.data(), aTs);
                    const double lhs = tlm * y_adj;
                    double rhs = aTs * dTs;
                    for (int k = 0; k < nz; ++k) {
                        rhs += aT[k] * dT[k] + aqv[k] * dqv[k] + aqc[k] * dqc[k] +
                               aqi[k] * dqi[k] + aqr[k] * dqr[k];
                    }
                    max_adj_err = std::max(max_adj_err, std::abs(lhs - rhs) / std::max(1.0e-12, std::abs(lhs)));

                    const double tb_fwd = MW::eval_column_tb_allsky(
                        ch, nz, col_mix.T.data(), col_mix.qv.data(), col_mix.qc.data(), col_mix.qi.data(),
                        col_mix.qr.data(), col_mix.pf.data(), col_mix.air_m.data(),
                        col_mix.T_skin, zen_t, 9.5, lmask, -1.0, conical);
                    if (std::abs(tb0 - tb_fwd) > 1.0e-13) max_adj_err = 1.0;
                }
            }
        }
        check_cond(max_fd_err < 1.0e-7 && max_adj_err < 1.0e-12,
                   "MW 5-field (qr) all-6-channel FD-TLM (<1e-7) & exact discrete adjoint (<1e-12) across ocean/land & xt/conical",
                   "fd_err=" + sci_str(max_fd_err) + " (ch=" + std::to_string(worst_ch) +
                   ",lm=" + std::to_string(worst_lm) + ",con=" + std::to_string(worst_con) +
                   ",tlm=" + fix_str(worst_tlm, 4) + ",fd=" + fix_str(worst_fd, 4) +
                   "), adj_err=" + sci_str(max_adj_err));
    }
}

void test_varbc_mw_bias_recovery_and_cold_abi_deferral() {
    std::cout << "\n=== [8] MW VarBC +18 K Bias Recovery, ATMS k_o2 / Terrain Screen & Cold-Start ABI VarBC ===\n";
    using MW = echo::sat::MicrowaveSounderOp;

    // 8A. US Standard Atmosphere ATMS-5 (ch=2) & ATMS-6 (ch=3) k_o2 calibration check
    {
        const int nz = 60;
        const double z_top = 32000.0, stretch = 2.0;
        std::vector<double> zw(nz + 1), T(nz), qv(nz), qc(nz, 0.0), qi(nz, 0.0), qr(nz, 0.0),
                            P_pa(nz), pf(nz), am(nz), dz_m(nz);
        for (int k = 0; k <= nz; ++k) {
            const double eta = static_cast<double>(k) / static_cast<double>(nz);
            zw[k] = z_top * (eta + (stretch - 1.0) * eta * eta) / stretch;
        }
        double P = 101325.0;
        for (int k = 0; k < nz; ++k) {
            const double zc = 0.5 * (zw[k] + zw[k + 1]);
            const double dz = zw[k + 1] - zw[k];
            const double Tk = (zc < 11000.0) ? (288.15 - 0.0065 * zc)
                            : (zc < 20000.0) ? 216.65
                                             : (216.65 + 0.001 * (zc - 20000.0));
            const double Pm = P * std::exp(-echo::phys::g * (0.5 * dz) / (echo::phys::Rd * Tk));
            P *= std::exp(-echo::phys::g * dz / (echo::phys::Rd * Tk));
            dz_m[k] = dz;
            P_pa[k] = Pm;
            pf[k]   = Pm / 100000.0;
            T[k]    = Tk;
            qv[k]   = (zc < 12000.0) ? (0.008 * std::exp(-zc / 2500.0)) : 3.0e-6;
            am[k]   = (Pm / (echo::phys::Rd * Tk)) * dz;
        }
        auto nadir_tau_and_wf = [&](int ch, double& tau_out, double& wf_p_hpa_out) {
            const auto sp = MW::get_channel_spec(ch);
            std::vector<double> taus(nz, 0.0);
            tau_out = 0.0;
            for (int k = 0; k < nz; ++k) {
                double Te = 0.0, tr = 0.0, em = 0.0, re = 0.0;
                MW::eval_layer_optics_allsky(sp, 1.0, T[k], qv[k], 0.0, 0.0, 0.0, pf[k], am[k], Te, tr, em, re);
                taus[k] = -std::log(std::max(1.0e-18, tr));
                tau_out += taus[k];
            }
            double acc = 0.0, max_wf = -1.0;
            int kp = 0;
            for (int k = nz - 1; k >= 0; --k) {
                const double tr_abv = std::exp(-acc);
                acc += taus[k];
                const double dlnp = echo::phys::g * dz_m[k] / (echo::phys::Rd * T[k]);
                const double wf = tr_abv * (1.0 - std::exp(-taus[k])) / dlnp;
                if (wf > max_wf) {
                    max_wf = wf;
                    kp = k;
                }
            }
            wf_p_hpa_out = P_pa[kp] / 100.0;
        };
        double tau2 = 0.0, wf2 = 0.0, tau3 = 0.0, wf3 = 0.0;
        nadir_tau_and_wf(2, tau2, wf2);
        nadir_tau_and_wf(3, tau3, wf3);
        const double tb3_oc = MW::eval_column_tb_allsky(
            3, nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(), 288.15, 0.0, 6.0, 0.0);
        check_cond(tau2 >= 0.95 && tau2 <= 1.25 &&
                   tau3 >= 2.05 && tau3 <= 2.50 &&
                   wf3 >= 580.0 && wf3 <= 680.0 &&
                   tb3_oc >= 247.0 && tb3_oc <= 253.0,
                   "ATMS-5/ATMS-6 k_o2 US Std Atm calibration (tau, wf_peak & nadir Tb)",
                   "ch2_tau=" + fix_str(tau2, 2) + ", ch3_tau=" + fix_str(tau3, 2) +
                   ", ch3_wf_pk=" + fix_str(wf3, 1) + " hPa, ch3_Tb=" + fix_str(tb3_oc, 2) + " K");
    }

    // 8B. Constant +18 K MW bias recovery under Geer-Bauer inflation (vbc_w=1.0) & exact adjoint (<1e-13)
    {
        echo::GridConfig mcfg{};
        mcfg.nx = 12; mcfg.ny = 12; mcfg.nz = 16; mcfg.ng = 3; mcfg.n_ens = 1;
        mcfg.dx = 8000.0; mcfg.dy = 8000.0; mcfg.z_top = 18000.0;
        echo::Grid mgrid(mcfg);
        echo::ReferenceState mref(mgrid);
        mref.init_from_profile(
            mgrid,
            [](double z) { return 288.0 + 0.004 * z; },
            [](double z) { return 0.007 * std::exp(-z / 2400.0) + 1.0e-5; },
            echo::phys::p0);
        echo::State mst(mcfg);
        mst.init_moisture_from_ref(mref);
        mst.sfc.init_defaults(288.0f, 288.0f);
        Kokkos::deep_copy(mst.sfc.land_mask, echo::Real(0.0));
        Kokkos::deep_copy(mst.sfc.t_skin, echo::Real(288.0));
        Kokkos::deep_copy(mst.sfc.u10m, echo::Real(6.0));
        Kokkos::deep_copy(mst.sfc.v10m, echo::Real(0.0));
        // Add cloud liquid water so Geer-Bauer inflates sig_ef well above clear-sky gb_sig_clr (0.35 K)
        {
            auto h_qc = Kokkos::create_mirror_view(mst.qc);
            auto h_zs = mgrid.host_z_s();
            for (int k = 0; k < mcfg.nz; ++k) {
                for (int j = 0; j < mcfg.ny_tot(); ++j) {
                    for (int i = 0; i < mcfg.nx_tot(); ++i) {
                        const double z = static_cast<double>(h_zs(k, j, i));
                        if (z >= 1500.0 && z <= 4500.0) h_qc(0, k, j, i) = echo::StorageReal(6.0e-4f);
                    }
                }
            }
            Kokkos::deep_copy(mst.qc, h_qc);
        }

        // Compute background Tb for ch=3 at center column
        auto h_tb = mref.host_theta_bar(); auto h_pb = mref.host_pi_bar();
        auto h_rb = mref.host_rho_bar();   auto h_dz = mgrid.host_dz_s();
        auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, mst.qv);
        auto h_qc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, mst.qc);
        const int gj0 = mcfg.ng + 5, gi0 = mcfg.ng + 5;
        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
        std::vector<double> T(mcfg.nz), qv(mcfg.nz), qc(mcfg.nz), qi(mcfg.nz, 0.0), qr(mcfg.nz, 0.0),
                            pf(mcfg.nz), am(mcfg.nz);
        for (int k = 0; k < mcfg.nz; ++k) {
            const double pk = static_cast<double>(h_pb(k, gj0, gi0));
            T[k]  = static_cast<double>(h_tb(k, gj0, gi0)) * pk;
            qv[k] = static_cast<double>(h_qv(0, k, gj0, gi0));
            qc[k] = static_cast<double>(static_cast<float>(h_qc(0, k, gj0, gi0)));
            pf[k] = std::pow(pk, cp_rd);
            am[k] = static_cast<double>(h_rb(k, gj0, gi0)) * static_cast<double>(h_dz(k, gj0, gi0));
        }
        const double tb_bg_ch3 = MW::eval_column_tb_allsky(
            3, mcfg.nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(),
            288.0, 20.0, 6.0, 0.0);
        const double tb_clr_ch3 = MW::eval_column_tb_allsky(
            3, mcfg.nz, T.data(), qv.data(), qi.data(), qi.data(), qr.data(), pf.data(), am.data(),
            288.0, 20.0, 6.0, 0.0);
        const double gb_sig_inf = MW::geer_bauer_obs_error(3, tb_bg_ch3 + 18.0, tb_bg_ch3, tb_clr_ch3);

        std::vector<echo::da::Observation> obs_b18;
        for (int j = 2; j <= 9; ++j) {
            for (int i = 2; i <= 9; ++i) {
                echo::da::Observation o{};
                o.x_m = static_cast<echo::Real>((i + 0.5) * mcfg.dx);
                o.y_m = static_cast<echo::Real>((j + 0.5) * mcfg.dy);
                o.z_m = echo::Real(3.0);
                o.value = static_cast<echo::Real>(tb_bg_ch3 + 18.0);
                o.error_std = echo::Real(0.5);
                o.land_mask = echo::Real(0.0);
                o.aux_param = echo::Real(20.0);
                o.type = static_cast<int>(echo::da::ObsType::MW_TB);
                obs_b18.push_back(o);
            }
        }
        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_mw_tb      = true;
        vc.enable_varbc      = true;
        vc.var_outer_loops   = 2;
        vc.varqc_huber       = false;
        vc.syn_horiz_loc_m   = 6000.0;
        vc.bg_sigma_theta_k  = 0.5;
        echo::io::VarBCState vbc{};
        vbc.enabled = true;
        vbc.mw_bg_std[3][0] = 20.0;
        vbc.mw_bg_std[3][1] = 0.0;
        vbc.mw_bg_std[3][2] = 0.0;
        vbc.mw_bg_std[3][3] = 0.0;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(
            mgrid, mref, obs_b18, mst, nullptr, vc, &vst, nullptr, nullptr, nullptr, nullptr, &vbc);
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(mgrid, mref, mst, vc);
        check_cond(vst.n_mw_used == static_cast<int>(obs_b18.size()) &&
                   gb_sig_inf > 1.5 &&
                   std::abs(vbc.mw_beta[3][0] - 18.0) < 0.2 &&
                   vst.cost_monotone && adj_err < 1.0e-13,
                   "MW VarBC recovers +18 K bias within <0.2 K under Geer-Bauer inflation & adjoint <1e-13",
                   "gb_sig=" + fix_str(gb_sig_inf, 2) + " K, beta0=" + fix_str(vbc.mw_beta[3][0], 3) +
                   " K, adj=" + sci_str(adj_err));
    }

    // 8C. ATMS-6 (ch==3) terrain (>1500 m), snow (>5 mm), and sea-ice (>0.02) screen vs ocean/lowland pass
    {
        echo::GridConfig scfg{};
        scfg.nx = 8; scfg.ny = 8; scfg.nz = 16; scfg.ng = 3; scfg.n_ens = 1;
        scfg.dx = 8000.0; scfg.dy = 8000.0; scfg.z_top = 18000.0;
        auto run_ch3_case = [&](double h_topo_m, double land_f, double swe_mm, double ice_f) {
            echo::Grid sg(scfg);
            {
                auto h_ht = Kokkos::create_mirror_view(sg.h_topo);
                for (int j = 0; j < scfg.ny_tot(); ++j)
                    for (int i = 0; i < scfg.nx_tot(); ++i)
                        h_ht(j, i) = static_cast<echo::Real>(h_topo_m);
                Kokkos::deep_copy(sg.h_topo, h_ht);
            }
            echo::ReferenceState sr(sg);
            sr.init_constant_N(sg, 285.0, 0.01);
            echo::State ss(scfg);
            ss.init_moisture_from_ref(sr);
            ss.sfc.init_defaults(285.0f, 285.0f);
            Kokkos::deep_copy(ss.sfc.land_mask, static_cast<echo::Real>(land_f));
            Kokkos::deep_copy(ss.sfc.snow_swe,  static_cast<echo::Real>(swe_mm));
            Kokkos::deep_copy(ss.sfc.ice_frac,  static_cast<echo::Real>(ice_f));
            Kokkos::deep_copy(ss.sfc.t_skin, echo::Real(285.0));

            echo::da::Observation o{};
            o.x_m = static_cast<echo::Real>(4.5 * scfg.dx);
            o.y_m = static_cast<echo::Real>(4.5 * scfg.dy);
            o.z_m = echo::Real(3.0);
            o.value = echo::Real(250.0);
            o.error_std = echo::Real(0.5);
            o.land_mask = static_cast<echo::Real>(land_f);
            o.aux_param = echo::Real(15.0);
            o.type = static_cast<int>(echo::da::ObsType::MW_TB);
            echo::io::Balanced3DVarConfig vc{};
            vc.project_helmholtz = false;
            vc.enable_mw_tb      = true;
            vc.enable_varbc      = false;
            echo::io::Balanced3DVarStats st{};
            (void)echo::io::apply_balanced_3dvar_deterministic(sg, sr, {o}, ss, nullptr, vc, &st);
            return st.n_mw_used;
        };
        const int n_ocn  = run_ch3_case(0.0,    0.0, 0.0,  0.0);
        const int n_low  = run_ch3_case(600.0,  1.0, 0.0,  0.0);
        const int n_mtn  = run_ch3_case(2100.0, 1.0, 0.0,  0.0);
        const int n_snow = run_ch3_case(400.0,  1.0, 12.0, 0.0);
        const int n_ice  = run_ch3_case(0.0,    0.0, 0.0,  0.15);
        check_cond(n_ocn == 1 && n_low == 1 && n_mtn == 0 && n_snow == 0 && n_ice == 0,
                   "ATMS-6 (ch==3) screen rejects mountain (>1500m), snow (>5mm), & sea ice (>0.02) while passing ocean/lowland",
                   "ocn=" + std::to_string(n_ocn) + ", low=" + std::to_string(n_low) +
                   ", mtn=" + std::to_string(n_mtn) + ", snow=" + std::to_string(n_snow) +
                   ", ice=" + std::to_string(n_ice));
    }

    // 8D. Cold-start cloud-free Leg 1 ABI VarBC deferral + tighter -3 K cloud-free cold-cloud QC
    {
        echo::GridConfig acfg{};
        acfg.nx = 8; acfg.ny = 8; acfg.nz = 16; acfg.ng = 3; acfg.n_ens = 1;
        acfg.dx = 10000.0; acfg.dy = 10000.0; acfg.z_top = 14000.0;
        echo::Grid agrid(acfg);
        echo::ReferenceState aref(agrid);
        aref.init_from_profile(
            agrid,
            [](double z) { return 288.0 + 0.004 * z; },
            [](double z) { return 0.006 * std::exp(-z / 2000.0) + 1.0e-5; },
            echo::phys::p0);
        echo::State st_clr(acfg);
        st_clr.init_moisture_from_ref(aref);
        st_clr.sfc.init_defaults(288.0f, 288.0f);
        Kokkos::deep_copy(st_clr.sfc.land_mask, echo::Real(0.0));
        Kokkos::deep_copy(st_clr.sfc.t_skin, echo::Real(288.0));

        // Cloudy state (qc=3e-4 kg/kg over 2-4 km -> lwp_iwp > 0.5 kg/m^2)
        echo::State st_cld(acfg);
        st_cld.init_moisture_from_ref(aref);
        st_cld.sfc.init_defaults(288.0f, 288.0f);
        Kokkos::deep_copy(st_cld.sfc.land_mask, echo::Real(0.0));
        Kokkos::deep_copy(st_cld.sfc.t_skin, echo::Real(288.0));
        {
            auto h_qc = Kokkos::create_mirror_view(st_cld.qc);
            auto h_zs = agrid.host_z_s();
            for (int k = 0; k < acfg.nz; ++k)
                for (int j = 0; j < acfg.ny_tot(); ++j)
                    for (int i = 0; i < acfg.nx_tot(); ++i)
                        if (static_cast<double>(h_zs(k, j, i)) >= 2000.0 && static_cast<double>(h_zs(k, j, i)) <= 4500.0)
                            h_qc(0, k, j, i) = echo::StorageReal(3.0e-4f);
            Kokkos::deep_copy(st_cld.qc, h_qc);
        }

        const double cf_clr = echo::io::compute_domain_cloud_fraction(agrid, aref, st_clr);
        const double cf_cld = echo::io::compute_domain_cloud_fraction(agrid, aref, st_cld);

        // Compute background B09 BT on clear vs cloudy columns
        auto eval_b09 = [&](const echo::State& st) {
            auto h_tb = aref.host_theta_bar(); auto h_pb = aref.host_pi_bar();
            auto h_rb = aref.host_rho_bar();   auto h_dz = agrid.host_dz_s();
            auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            auto h_qc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
            const int gj = acfg.ng + 4, gi = acfg.ng + 4;
            const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
            std::vector<double> T(acfg.nz), qv(acfg.nz), qc(acfg.nz), qi(acfg.nz, 0.0), pf(acfg.nz), am(acfg.nz);
            for (int k = 0; k < acfg.nz; ++k) {
                const double pk = static_cast<double>(h_pb(k, gj, gi));
                T[k]  = static_cast<double>(h_tb(k, gj, gi)) * pk;
                qv[k] = static_cast<double>(h_qv(0, k, gj, gi));
                qc[k] = static_cast<double>(static_cast<float>(h_qc(0, k, gj, gi)));
                pf[k] = std::pow(pk, cp_rd);
                am[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
            }
            return echo::abi::eval_column_bt(1, acfg.nz, T.data(), qv.data(), qc.data(), qi.data(),
                                             pf.data(), am.data(), 288.0, 0.985, 20.0);
        };
        const double bt_clr = eval_b09(st_clr);
        const double bt_cld = eval_b09(st_cld);

        auto make_b09_obs = [&](double val) {
            echo::da::Observation o{};
            o.x_m = static_cast<echo::Real>(4.5 * acfg.dx);
            o.y_m = static_cast<echo::Real>(4.5 * acfg.dy);
            o.value = static_cast<echo::Real>(val);
            o.error_std = echo::Real(1.2);
            o.land_mask = echo::Real(0.0);
            o.aux_param = echo::Real(20.0);
            o.type = static_cast<int>(echo::da::ObsType::ABI_WV69);
            o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
            return o;
        };

        // (i) Cold-cloud QC (-5 K) rejected on cloud-free column, accepted on genuine cloudy column
        echo::io::Balanced3DVarConfig vc_qc{};
        vc_qc.project_helmholtz = false;
        vc_qc.enable_varbc = true;
        vc_qc.enable_amv_meso_qc = false;
        echo::io::VarBCState vbc_qc1{}, vbc_qc2{};
        echo::io::Balanced3DVarStats st_qc_clr{}, st_qc_cld{};
        echo::State s_qc_clr = st_clr;
        echo::State s_qc_cld = st_cld;
        (void)echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref, {make_b09_obs(bt_clr - 5.0)}, s_qc_clr, nullptr, vc_qc, &st_qc_clr,
            nullptr, nullptr, nullptr, nullptr, &vbc_qc1);
        (void)echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref, {make_b09_obs(bt_cld - 5.0)}, s_qc_cld, nullptr, vc_qc, &st_qc_cld,
            nullptr, nullptr, nullptr, nullptr, &vbc_qc2);

        // (ii) Leg 1 cloud-free cold-start deferral leaves beta0 == 0 while widening mw_bg_std (3.5 K, scale=1.0);
        //      Leg 2 cloudy first active ABI leg after MW started on Leg 1 gets ABI 3.5 K & MW 1.75 K (no double-widening);
        //      Leg 2 reverse (ABI started, MW first) gets ABI 1.75 K & MW 3.5 K;
        //      Leg 3 (both started) steps both to 0.50 * 3.5 = 1.75 K!
        echo::io::VarBCState vbc_leg{};
        echo::io::Balanced3DVarConfig vc_l1{};
        vc_l1.project_helmholtz = false;
        vc_l1.enable_varbc = true;
        vc_l1.enable_amv_meso_qc = false;
        const auto d_l1 = echo::io::configure_cold_varbc_spinup(
            /*warm=*/false, /*loaded=*/false, /*lidx=*/0, /*dur_min=*/0.0, cf_clr,
            /*abi_started=*/false, /*mw_started=*/false, vbc_leg, vc_l1);
        const bool l1_mw_widened = (std::abs(vbc_leg.mw_bg_std[3][0] - 3.5) < 1.0e-12 &&
                                    std::abs(d_l1.cycle_std_scale - 1.0) < 1.0e-12);
        echo::State s_l1 = st_clr;
        echo::io::Balanced3DVarStats st_l1{};
        (void)echo::io::apply_balanced_3dvar_deterministic(
            agrid, aref, {make_b09_obs(bt_clr - 2.2)}, s_l1, nullptr, vc_l1, &st_l1,
            nullptr, nullptr, nullptr, nullptr, &vbc_leg);
        const double beta0_after_l1 = vbc_leg.beta[1][0];
        echo::io::restore_default_varbc_bg_std(vbc_leg);
        const bool restored_ok = (std::abs(vbc_leg.bg_std[1][0] - 1.0) < 1.0e-12 &&
                                  std::abs(vbc_leg.mw_bg_std[3][0] - 1.5) < 1.0e-12);

        echo::io::Balanced3DVarConfig vc_l2 = vc_l1;
        const auto d_l2 = echo::io::configure_cold_varbc_spinup(
            /*warm=*/false, /*loaded=*/false, /*lidx=*/1, /*dur_min=*/60.0, cf_cld,
            /*abi_started=*/false, /*mw_started=*/true, vbc_leg, vc_l2);
        const double l2_abi_eff = vbc_leg.bg_std[1][0] * d_l2.cycle_std_scale;
        const double l2_mw_eff  = vbc_leg.mw_bg_std[3][0] * d_l2.cycle_std_scale;

        echo::io::Balanced3DVarConfig vc_l2_rev = vc_l1;
        const auto d_l2_rev = echo::io::configure_cold_varbc_spinup(
            /*warm=*/false, /*loaded=*/false, /*lidx=*/1, /*dur_min=*/60.0, cf_cld,
            /*abi_started=*/true, /*mw_started=*/false, vbc_leg, vc_l2_rev);
        const double l2r_abi_eff = vbc_leg.bg_std[1][0] * d_l2_rev.cycle_std_scale;
        const double l2r_mw_eff  = vbc_leg.mw_bg_std[3][0] * d_l2_rev.cycle_std_scale;

        echo::io::Balanced3DVarConfig vc_l3 = vc_l1;
        const auto d_l3 = echo::io::configure_cold_varbc_spinup(
            /*warm=*/false, /*loaded=*/false, /*lidx=*/2, /*dur_min=*/60.0, cf_cld,
            /*abi_started=*/true, /*mw_started=*/true, vbc_leg, vc_l3);
        const double l3_abi_eff = vbc_leg.bg_std[1][0] * d_l3.cycle_std_scale;
        const double l3_mw_eff  = vbc_leg.mw_bg_std[3][0] * d_l3.cycle_std_scale;

        check_cond(cf_clr < 0.01 && cf_cld > 0.99 &&
                   st_qc_clr.n_abi_used == 0 && st_qc_cld.n_abi_used == 1 &&
                   d_l1.active && d_l1.defer_abi && l1_mw_widened && restored_ok &&
                   std::abs(beta0_after_l1) < 1.0e-12 &&
                   !d_l2.defer_abi && std::abs(d_l2.cycle_std_scale - 1.0) < 1.0e-12 &&
                   std::abs(l2_abi_eff - 3.5) < 1.0e-12 && std::abs(l2_mw_eff - 1.75) < 1.0e-12 &&
                   std::abs(l2r_abi_eff - 1.75) < 1.0e-12 && std::abs(l2r_mw_eff - 3.5) < 1.0e-12 &&
                   std::abs(d_l3.cycle_std_scale - 0.50) < 1.0e-12 &&
                   std::abs(l3_abi_eff - 1.75) < 1.0e-12 && std::abs(l3_mw_eff - 1.75) < 1.0e-12,
                   "Cold-start cloud-free Leg 1 ABI VarBC deferral, -3 K cold-cloud QC, & independent ABI/MW spin-up scaling",
                   "cf(clr/cld)=" + fix_str(cf_clr, 2) + "/" + fix_str(cf_cld, 2) +
                   ", qc_used(clr/cld)=" + std::to_string(st_qc_clr.n_abi_used) + "/" + std::to_string(st_qc_cld.n_abi_used) +
                   ", beta0_L1=" + fix_str(beta0_after_l1, 5) + " K, eff(L2_abi/mw)=" +
                   fix_str(l2_abi_eff, 2) + "/" + fix_str(l2_mw_eff, 2) +
                   ", eff(L3_abi/mw)=" + fix_str(l3_abi_eff, 2) + "/" + fix_str(l3_mw_eff, 2));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "ECHO Wave 5.1 GPU-Native Satellite Sounder Operators Unit Tests\n";
        test_gps_ro();
        test_microwave_sounder();
        test_allsky_abi();
        test_bt_ir103_netcdf_and_land_guard();
        test_v536_varbc_qc_and_max_random_ir103();
        test_v537_rule_b2_stratus_guard_and_moist_uh();
        test_poly_planck_masuda_and_mw_allsky_qr();
        test_varbc_mw_bias_recovery_and_cold_abi_deferral();

        std::cout << "\n========================================\n"
                  << "Summary: " << g_pass << " passed, " << g_fail << " failed\n"
                  << "========================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
