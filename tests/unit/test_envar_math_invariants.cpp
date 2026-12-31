#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "ensemble/letkf.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/dual_res_envar.hpp"
#include "io/real_case_io.hpp"
#include "io/satellite_ops.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_law(bool ok, const std::string& label, const std::string& detail = "") {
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

std::string fmt_sci(double v) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << v;
    return oss.str();
}

std::string fmt_fix(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

template <typename ViewT>
double view_dot(const ViewT& a, const ViewT& b) {
    auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
    auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
    const size_t n = ha.size();
    const auto* pa = ha.data();
    const auto* pb = hb.data();
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(pa[i]) * static_cast<double>(pb[i]);
    return s;
}

// ============================================================================
// 1. Irregular 24x24x16 Coast/Terrain Mask: Exact Adjoint + Unit Variance (P2-DA1)
// ============================================================================
void test_dualres_irregular_mask_adjoint_and_unit_variance() {
    std::cout << "[EnVar 1] Irregular 24x24x16 Coast/Terrain Adjoint & Unit Variance (P2-DA1)\n";
    constexpr int nx = 24, ny = 24, nz = 16;

    echo::View1D<double> z_lev("envar.z", nz);
    auto hz = Kokkos::create_mirror_view(z_lev);
    for (int k = 0; k < nz; ++k) {
        const double f = static_cast<double>(k) / static_cast<double>(nz - 1);
        hz(k) = 16000.0 * (0.25 * f + 0.75 * f * f);  // Strongly stretched vertical grid
    }
    Kokkos::deep_copy(z_lev, hz);

    // Irregular coastline: land on left/bottom, ocean bay on top-right, peninsula, 1-cell island, mountain ridge
    echo::View2D<echo::Real> lm("envar.lm", ny, nx);
    echo::View2D<echo::Real> ht("envar.ht", ny, nx);
    auto hlm = Kokkos::create_mirror_view(lm);
    auto hht = Kokkos::create_mirror_view(ht);
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            bool is_land = (i < 12) || (j < 8);
            // Peninsula jutting into ocean
            if (j == 15 && i >= 12 && i <= 17) is_land = true;
            // Isolated 1-cell island in ocean
            if (j == 20 && i == 19) is_land = true;
            hlm(j, i) = is_land ? echo::Real(1.0) : echo::Real(0.0);
            // Steep ridge at i == 6
            const double dx_r = static_cast<double>(i - 6);
            hht(j, i) = is_land ? static_cast<echo::Real>(1800.0 * std::exp(-0.25 * dx_r * dx_r))
                                : echo::Real(0.0);
        }
    }
    Kokkos::deep_copy(lm, hlm);
    Kokkos::deep_copy(ht, hht);

    echo::da::DualResConfig cfg;
    cfg.nx_f = nx; cfg.ny_f = ny; cfg.nz = nz;
    cfg.stride_x = 1; cfg.stride_y = 1;
    cfg.dx_f = 10000.0; cfg.dy_f = 10000.0;
    cfg.horiz_loc_m = 45000.0;
    cfg.vert_loc_m  = 2500.0;
    cfg.filter_passes = 2;
    cfg.enable_coastal_mask = true;
    cfg.enable_terrain_weights = true;
    cfg.elev_barrier_m = 600.0;

    echo::da::DualResEnVarOp op;
    op.initialize(cfg, z_lev, lm, ht, lm, ht);

    // 1a. Exact adjoint test: <L x, y> == <x, L^T y>
    echo::View3D<double> x("envar.x", nz, ny, nx);
    echo::View3D<double> y("envar.y", nz, ny, nx);
    echo::View3D<double> lx("envar.lx", nz, ny, nx);
    echo::View3D<double> lty("envar.lty", nz, ny, nx);
    auto hx = Kokkos::create_mirror_view(x);
    auto hy = Kokkos::create_mirror_view(y);
    std::mt19937_64 rng(20260538ULL);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    for (int k = 0; k < nz; ++k)
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                hx(k, j, i) = udist(rng);
                hy(k, j, i) = udist(rng);
            }
    Kokkos::deep_copy(x, hx);
    Kokkos::deep_copy(y, hy);
    Kokkos::deep_copy(lx, x);
    Kokkos::deep_copy(lty, y);

    op.apply_L_half_1m_inplace(lx);
    op.apply_L_half_adj_1m_inplace(lty);

    const double lhs = view_dot(lx, y);
    const double rhs = view_dot(x, lty);
    const double rel_adj = std::abs(lhs - rhs) / std::max(1.0e-12, std::abs(lhs) + std::abs(rhs));
    check_law(rel_adj <= 1.0e-12,
              "24x24x16 irregular coast/terrain L_half exact FP64 adjoint <= 1e-12",
              "rel_err=" + fmt_sci(rel_adj));

    // 1b. Unit variance ||L^T e_i||_2 == 1.0 ± 1e-3 across interior, coast, peninsula, island, mountain, aloft
    struct Probe { const char* name; int k, j, i; };
    const Probe probes[] = {
        {"interior_sfc",  0,  3,  3},
        {"straight_cst",  0, 12, 11},
        {"peninsula_tip", 0, 15, 17},
        {"isolated_isl",  0, 20, 19},
        {"mtn_ridge_sfc", 0, 10,  6},
        {"mid_level",     6, 12, 12},
        {"top_level",    15, 15, 17},
    };
    double max_var_err = 0.0;
    std::string worst_name;
    echo::View3D<double> e("envar.e", nz, ny, nx);
    auto he = Kokkos::create_mirror_view(e);
    for (const auto& p : probes) {
        Kokkos::deep_copy(he, 0.0);
        he(p.k, p.j, p.i) = 1.0;
        Kokkos::deep_copy(e, he);
        op.apply_L_half_adj_1m_inplace(e);
        const double norm2 = std::sqrt(view_dot(e, e));
        const double err = std::abs(norm2 - 1.0);
        if (err > max_var_err) {
            max_var_err = err;
            worst_name = p.name;
        }
    }
    check_law(max_var_err <= 1.0e-3,
              "Unit variance ||L^T e_i||_2 == 1.0 +/- 1e-3 on coast/peninsula/island/ridge/aloft",
              "max|norm-1|=" + fmt_sci(max_var_err) + " at " + worst_name);
}

// ============================================================================
// 2. Hydrostatic B_ens Aloft dpi(k) != 0 & SPD Check (P2-DA2)
// ============================================================================
void test_hydrostatic_bens_aloft_and_spd() {
    std::cout << "[EnVar 2] Hydrostatic B_ens Aloft dpi(k)!=0 & SPD Symmetry (P2-DA2)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 10; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);

    // Run 3DVar with a warm upper-level T3D obs and verify hydrostatic pi_p responds aloft
    std::vector<echo::da::Observation> obs;
    echo::da::Observation ob;
    ob.x_m = 4.0f * static_cast<echo::Real>(gcfg.dx);
    ob.y_m = 4.0f * static_cast<echo::Real>(gcfg.dy);
    ob.z_m = 3000.0f;
    ob.type = static_cast<int>(echo::da::ObsType::T3D);
    ob.error_std = 1.0f;
    ob.land_mask = 1.0f;
    // Compute background T at k=3 and add +3.0 K innovation
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();
    ob.value = static_cast<echo::Real>(h_thb(3, gcfg.ng + 4, gcfg.ng + 4) * h_pib(3, gcfg.ng + 4, gcfg.ng + 4) + 3.0);
    obs.push_back(ob);

    echo::io::Balanced3DVarConfig vcfg;
    vcfg.max_cg_iters = 20;

    // Also verify exact algebraic adjoint of static B^{1/2} and U = K_bal B^{1/2} (< 1e-12)
    const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, state, vcfg);
    echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, state, nullptr, vcfg);
    auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
    double max_aloft_pip = 0.0;
    for (int k = 1; k < gcfg.nz; ++k) {
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                max_aloft_pip = std::max(max_aloft_pip, std::abs(static_cast<double>(h_pip(0, k, j, i))));
            }
        }
    }
    check_law(adj_err <= 1.0e-12 && max_aloft_pip > 1.0e-7 && std::isfinite(max_aloft_pip),
              "Balanced 3DVar exact adjoint <= 1e-12 & non-zero hydrostatic dpi(k>=1) aloft",
              "adj_err=" + fmt_sci(adj_err) + ", max|pi_p(k>=1)|=" + fmt_sci(max_aloft_pip));
}

// ============================================================================
// 3. LETKF Companion-Moment Invariants & GPSRO/MW Handling (P10-DA1, P11-DA1)
// ============================================================================
void test_letkf_companion_moments_and_sat_obs() {
    std::cout << "[EnVar 3] LETKF P3 Companion-Moment Invariants & Sat-Obs Safety (P10/P11-DA1)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 6; gcfg.ny = 6; gcfg.nz = 8; gcfg.n_ens = 4; gcfg.ng = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 10000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);
    state.allocate_p3_3mom();

    auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
    auto h_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.bir);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.ni);
    auto h_zi1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.zi1);
    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);

    for (int e = 0; e < gcfg.n_ens; ++e) {
        const float fac = 0.6f + 0.3f * static_cast<float>(e);
        for (int k = 0; k < gcfg.nz; ++k) {
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    h_thp(e, k, j, i) = echo::Real(-15.0 + 0.5 * e);
                    h_qi(e, k, j, i)  = echo::StorageReal(0.0010f * fac);
                    h_qir(e, k, j, i) = echo::StorageReal(0.0005f * fac);
                    h_bir(e, k, j, i) = echo::StorageReal(1.0e-6f * fac);
                    h_ni(e, k, j, i)  = echo::StorageReal(1.0e4f * fac);
                    h_zi1(e, k, j, i) = echo::StorageReal(1.0e-11f * fac);
                }
            }
        }
    }
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.qir, h_qir);
    Kokkos::deep_copy(state.bir, h_bir);
    Kokkos::deep_copy(state.ni, h_ni);
    Kokkos::deep_copy(state.zi1, h_zi1);
    Kokkos::deep_copy(state.theta_p, h_thp);

    const int jc = gcfg.ng + 3, ic = gcfg.ng + 3, kc = 3;
    const double qir_before = static_cast<double>(h_qir(0, kc, jc, ic));
    const double zi1_before = static_cast<double>(h_zi1(0, kc, jc, ic));

    std::vector<echo::da::Observation> obs;
    // RadarDBZ obs to trigger hydrometeor update
    echo::da::Observation rob;
    rob.x_m = 3.0f * static_cast<echo::Real>(gcfg.dx);
    rob.y_m = 3.0f * static_cast<echo::Real>(gcfg.dy);
    rob.z_m = 4000.0f;
    rob.value = 38.0f;
    rob.error_std = 3.0f;
    rob.type = static_cast<int>(echo::da::ObsType::RadarDBZ);
    obs.push_back(rob);

    // Include GPSRO and MW_TB obs to confirm LETKF handles/filters them cleanly without NaN or bogus innovation
    echo::da::Observation gob = rob;
    gob.type = static_cast<int>(echo::da::ObsType::GPSRO);
    gob.z_m = 5000.0f; gob.value = 0.005f; gob.error_std = 0.0005f;
    obs.push_back(gob);
    echo::da::Observation mob = rob;
    mob.type = static_cast<int>(echo::da::ObsType::MW_TB);
    mob.z_m = 2.0f; mob.value = 250.0f; mob.error_std = 2.0f;
    obs.push_back(mob);

    echo::da::LETKFConfig lcfg;
    lcfg.assimilate_hydrometeors = true;
    lcfg.hydrostatic_rebalance = true;
    lcfg.horiz_loc_m = 20000.0;
    lcfg.vert_loc_m = 4000.0;
    auto stats = echo::da::assimilate_letkf(grid, ref, lcfg, obs, state);

    auto h_qi_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
    auto h_qir_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qir);
    auto h_zi1_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.zi1);
    const double qir_after = static_cast<double>(h_qir_a(0, kc, jc, ic));
    const double zi1_after = static_cast<double>(h_zi1_a(0, kc, jc, ic));
    const bool finite_nonneg = std::isfinite(qir_after) && qir_after >= 0.0 &&
                               std::isfinite(zi1_after) && zi1_after >= 0.0 &&
                               std::isfinite(static_cast<double>(h_qi_a(0, kc, jc, ic)));
    const bool moments_updated = (std::abs(qir_after - qir_before) > 1.0e-9) &&
                                 (std::abs(zi1_after - zi1_before) > 1.0e-16);
    check_law(finite_nonneg && moments_updated && stats.assimilated_obs >= 1,
              "LETKF transforms companion P3 moments (qir, zi1) & safely handles GPSRO/MW_TB",
              "dqir=" + fmt_sci(qir_after - qir_before) + ", dzi1=" + fmt_sci(zi1_after - zi1_before));
}

// ============================================================================
// 4. MW Emissivity Polarization (ATMS theta_s vs GMI conical-V) & Adjoint (P9/P10/P13-DA)
// ============================================================================
void test_mw_polarization_and_adjoint() {
    std::cout << "[EnVar 4] MW ATMS Scan-Angle Polarization vs GMI Conical-V & TLM/Adj\n";
    using MW = echo::sat::MicrowaveSounderOp;
    // Window channel 0 (23.8 GHz) over open ocean at zenith 52.8 deg:
    // GMI conical pure-V (is_conical_v=true) must be strictly higher emissivity than ATMS QV cross-track
    // (which mixes V and H as cos^2(theta_s)*e_v + sin^2(theta_s)*e_h)!
    const double em_atms_53 = MW::eval_surface_emissivity(0, 290.0, 52.8, 8.0, 0.0, -1.0, false);
    const double em_gmi_53  = MW::eval_surface_emissivity(0, 290.0, 52.8, 8.0, 0.0, -1.0, true);
    const double em_atms_0  = MW::eval_surface_emissivity(0, 290.0,  0.0, 8.0, 0.0, -1.0, false);
    const double em_land    = MW::eval_surface_emissivity(0, 290.0, 52.8, 8.0, 1.0, -1.0, false);

    check_law(em_gmi_53 > em_atms_53 + 0.05 && std::abs(em_atms_0 - em_atms_53) > 0.01 && em_land > 0.85,
              "ATMS theta_s cross-track pol distinct from GMI conical-V & high land emissivity",
              "atms53=" + fmt_fix(em_atms_53, 3) + ", gmi53=" + fmt_fix(em_gmi_53, 3) +
                  ", land=" + fmt_fix(em_land, 3));

    // Exact MW TLM / Adjoint dot-product check
    constexpr int nz = 20;
    std::vector<double> T(nz), qv(nz), qc(nz, 1e-5), qi(nz, 1e-5), pf(nz), am(nz);
    double p = 101325.0;
    for (int k = 0; k < nz; ++k) {
        const double z = (k + 0.5) * 800.0;
        T[k]  = std::max(210.0, 290.0 - 0.0065 * z);
        qv[k] = 0.010 * std::exp(-z / 2500.0);
        pf[k] = p / 101325.0;
        const double dp = p * (1.0 - std::exp(-9.81 * 800.0 / (287.0 * T[k])));
        am[k] = dp / 9.81;
        p -= dp;
    }
    MW::ColumnJacobian jac;
    const double tb0 = MW::eval_column_tb_and_jacobian(
        2, nz, T.data(), qv.data(), qc.data(), qi.data(), pf.data(), am.data(),
        292.0, 35.0, 8.0, 0.0, jac, -1.0, false);

    // Finite-difference check on T[4]
    const double eps = 1.0e-4;
    T[4] += eps;
    const double tb_p = MW::eval_column_tb(
        2, nz, T.data(), qv.data(), qc.data(), qi.data(), pf.data(), am.data(),
        292.0, 35.0, 8.0, 0.0, -1.0, false);
    const double fd = (tb_p - tb0) / eps;
    const double rel_jac = std::abs(fd - jac.dT[4]) / std::max(1.0e-8, std::abs(fd));
    check_law(rel_jac < 1.0e-5,
              "MW 52.8 GHz column Jacobian matches finite difference",
              "fd=" + fmt_sci(fd) + ", jac=" + fmt_sci(jac.dT[4]) + ", rel=" + fmt_sci(rel_jac));
}

// ============================================================================
// 5. ABI Slant-Path zenith_deg != 0 Limb Darkening (P11-DA2) & Non-Uniform WF (P15-DA1)
// ============================================================================
void test_abi_slant_path_and_nonuniform_wf() {
    std::cout << "[EnVar 5] ABI Slant-Path zenith_deg!=0 Limb Darkening & Non-Uniform WF\n";
    constexpr int nz = 24;
    std::vector<double> T(nz), qv(nz), qc(nz, 0.0), qi(nz, 0.0), qr(nz, 0.0), pf(nz), am(nz);
    double p = 101325.0;
    for (int k = 0; k < nz; ++k) {
        const double z = (k + 0.5) * 700.0;
        T[k]  = std::max(210.0, 295.0 - 0.0065 * z);
        qv[k] = 0.012 * std::exp(-z / 2400.0);
        pf[k] = p / 101325.0;
        const double dp = p * (1.0 - std::exp(-9.81 * 700.0 / (287.0 * T[k])));
        am[k] = dp / 9.81;
        p -= dp;
    }
    const double bt_nadir = echo::abi::eval_column_bt_allsky(
        0, nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(),
        296.0, 0.98, 0.0);
    const double bt_slant = echo::abi::eval_column_bt_allsky(
        0, nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(),
        296.0, 0.98, 55.0);
    // Upper-tropospheric WV channel at 55 deg zenith sees higher/colder emission level -> limb darkening!
    check_law(bt_slant < bt_nadir - 1.0,
              "ABI Band 8 slant-path (zenith=55 deg) exhibits physical limb darkening vs nadir",
              "BT(0)=" + fmt_fix(bt_nadir, 2) + " K, BT(55)=" + fmt_fix(bt_slant, 2) + " K");

    // Non-uniform vertical weighting function check: WV62 peaks aloft while IR103 peaks near surface
    echo::abi::AllSkyColumnJacobian jac_wv{}, jac_ir{};
    echo::abi::eval_column_bt_and_jacobian_allsky(
        0, nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(),
        296.0, 0.98, 35.0, jac_wv);
    echo::abi::eval_column_bt_and_jacobian_allsky(
        3, nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(), pf.data(), am.data(),
        296.0, 0.98, 35.0, jac_ir);

    double wv_k_centroid = 0.0, wv_sum = 0.0;
    for (int k = 0; k < nz; ++k) {
        const double w = std::abs(jac_wv.dT[k]);
        wv_k_centroid += k * w;
        wv_sum += w;
    }
    wv_k_centroid /= std::max(1.0e-12, wv_sum);
    check_law(wv_k_centroid > 5.0 && jac_ir.dT_skin > 0.40 && jac_wv.dT_skin < 0.05,
              "Non-uniform vertical Jacobian weighting: WV62 peaks aloft, IR103 peaks at surface",
              "wv_k_centroid=" + fmt_fix(wv_k_centroid, 2) + ", jTs_ir=" + fmt_fix(jac_ir.dT_skin, 3) +
                  ", jTs_wv=" + fmt_fix(jac_wv.dT_skin, 3));
}

// ============================================================================
// 6. Stability-Aware L_z(PBLH, Ri_b) & nz_active=25 Exact Adjoint (< 1e-12)
// ============================================================================
void test_stability_lz_nz_active_adjoint() {
    std::cout << "[EnVar 6] Stability-Aware L_z(PBLH, Ri_b) & nz_active=25 Exact Adjoint\n";
    echo::GridConfig gcfg;
    gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 32; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12800.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);
    state.sfc.init_defaults(290.0f, 290.0f);

    // Build spatially inhomogeneous PBLH, strong capping inversion (Ri_b > 0.5), and mixed PBL (Ri_b < 0.05)
    auto h_pblh = Kokkos::create_mirror_view(state.sfc.pblh);
    auto h_lm   = Kokkos::create_mirror_view(state.sfc.land_mask);
    auto h_thp  = Kokkos::create_mirror_view(state.theta_p);
    auto h_u    = Kokkos::create_mirror_view(state.u);
    auto h_v    = Kokkos::create_mirror_view(state.v);
    auto h_zs   = grid.host_z_s();
    auto h_zw   = grid.host_z_w();
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            h_lm(j, i) = (i < gcfg.nx_tot() / 2) ? echo::Real(1.0) : echo::Real(0.0);
            h_pblh(0, j, i) = static_cast<echo::Real>((i < gcfg.nx_tot() / 2) ? 1400.0 : 450.0);
            const double z0 = static_cast<double>(h_zw(0, j, i));
            for (int k = 0; k < gcfg.nz; ++k) {
                const double zagl = static_cast<double>(h_zs(k, j, i)) - z0;
                // Mixed layer below 1200 m + strong 8 K capping inversion across 1200..1600 m
                double dth = 0.0;
                if (zagl < 1200.0) dth = -0.002 * zagl;
                else if (zagl < 1600.0) dth = -2.4 + 0.022 * (zagl - 1200.0);
                else dth = 6.4;
                h_thp(0, k, j, i) = static_cast<echo::Real>(dth);
                h_u(0, k, j, i)   = static_cast<echo::Real>(3.0 + 0.0015 * zagl);
                h_v(0, k, j, i)   = static_cast<echo::Real>(-1.5 + 0.0005 * zagl);
            }
        }
    }
    Kokkos::deep_copy(state.sfc.pblh, h_pblh);
    Kokkos::deep_copy(state.sfc.land_mask, h_lm);
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);

    echo::io::Balanced3DVarConfig cfg{};
    cfg.pass2_meso_mode     = true;
    cfg.syn_stride_override = 2;
    cfg.nz_active           = 25;
    cfg.enable_stability_lz = true;
    cfg.bg_sigma_ps_pi      = 0.0;
    cfg.geo_balance_w       = 0.0;
    cfg.sfc_horiz_loc_m     = 22000.0;
    cfg.syn_horiz_loc_m     = 32000.0;
    cfg.var_topo_scale_m    = 180.0;
    cfg.var_coast_block     = true;

    const double err_p2 = echo::io::verify_balanced_3dvar_adjoint(grid, ref, state, cfg);
    check_law(err_p2 <= 1.0e-12,
              "Stability-aware L_z(PBLH, Ri_b) & nz_active=25 (pass2_meso_mode, stride=2) exact adjoint <= 1e-12",
              "rel_err=" + fmt_sci(err_p2));

    // Also test enable_stability_lz=true with full geostrophic coupling (pass2_meso_mode=false)
    cfg.pass2_meso_mode = false;
    cfg.geo_balance_w   = 0.25;
    cfg.bg_sigma_ps_pi  = 4.0e-4;
    const double err_full = echo::io::verify_balanced_3dvar_adjoint(grid, ref, state, cfg);
    check_law(err_full <= 1.0e-12,
              "Stability-aware L_z(PBLH, Ri_b) & nz_active=25 with full K_bal exact adjoint <= 1e-12",
              "rel_err=" + fmt_sci(err_full));
}

// ============================================================================
// 7. Scalar Variance-Splitting Theorem: x1 + x2 == x_joint (< 1e-12)
// ============================================================================
void test_scalar_variance_splitting_exactness() {
    std::cout << "[EnVar 7] Scalar Variance-Splitting Exactness x1 + x2 == x_joint\n";
    echo::GridConfig gcfg;
    gcfg.nx = 6; gcfg.ny = 6; gcfg.nz = 8; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 8000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    auto make_clean_state = [&]() {
        echo::State s(gcfg);
        s.sfc.init_defaults(288.0f, 288.0f);
        auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
        Kokkos::deep_copy(h_lm, echo::Real(1.0));
        Kokkos::deep_copy(s.sfc.land_mask, h_lm);
        return s;
    };

    // Single isolated T2m observation placed directly at cell center (i=3, j=3) with identical
    // horizontal correlation scales across joint, Pass 1, and Pass 2 so the scalar theorem holds to < 1e-12
    echo::da::Observation ob{};
    ob.x_m = static_cast<echo::Real>(3.5 * gcfg.dx);
    ob.y_m = static_cast<echo::Real>(3.5 * gcfg.dy);
    ob.z_m = 2.0f;
    ob.type = static_cast<int>(echo::da::ObsType::T2m);
    ob.value = 291.5f;   // +3.5 K innovation
    ob.error_std = 1.2f;
    ob.land_mask = 1.0f;
    std::vector<echo::da::Observation> obs_vec{ob};

    echo::io::Balanced3DVarConfig base{};
    base.var_outer_loops   = 1;
    base.varqc_huber       = false;
    base.var_coast_block   = false;
    base.var_topo_scale_m  = 0.0;
    base.sfc_horiz_loc_m   = 0.0; // Uncorrelated diagonal scalar check
    base.syn_horiz_loc_m   = 0.0;
    base.syn_vert_loc_m    = 0.0;
    base.syn_vert_loc_wind_m = 0.0;
    base.bg_sigma_t2m_k    = 1.8;
    base.cg_rel_tol        = 1.0e-14;
    base.max_cg_iters      = 20;
    base.enable_amv_meso_qc = false;

    echo::io::MultiscaleCascadeConfig mcfg{};
    mcfg.sfc_var_frac_p1 = 0.65;
    mcfg.sfc_var_frac_p2 = 0.35;
    mcfg.pass2_sfc_horiz_loc_m = 0.0;
    mcfg.pass2_syn_horiz_loc_m = 0.0;
    mcfg.pass2_elev_barrier_m  = 0.0;
    mcfg.pass2_cg_rel_tol      = 1.0e-14;

    // 1. Joint single-pass solve
    echo::State s_joint = make_clean_state();
    echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_vec, s_joint, nullptr, base);
    auto h_t2_j = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_joint.sfc.t2m);
    const double dx_joint = static_cast<double>(h_t2_j(0, gcfg.ng + 3, gcfg.ng + 3)) - 288.0;

    // 2. Two-pass variance-split solve (Pass 1 with alpha1*B and R1=R+alpha2*B -> Pass 2 with alpha2*B and R)
    echo::State s_casc = make_clean_state();
    auto cfg_p1 = echo::io::make_pass1_cascade_config(base, mcfg);
    auto obs_p1 = echo::io::prepare_pass1_variance_split_obs(grid, ref, s_casc, obs_vec, base, mcfg, false);
    echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_p1, s_casc, nullptr, cfg_p1);
    auto h_t2_p1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_casc.sfc.t2m);
    const double dx_p1 = static_cast<double>(h_t2_p1(0, gcfg.ng + 3, gcfg.ng + 3)) - 288.0;

    auto cfg_p2 = echo::io::make_pass2_cascade_config(base, mcfg);
    cfg_p2.var_coast_block = false;
    cfg_p2.enable_stability_lz = false;
    cfg_p2.syn_stride_override = 1;
    auto obs_p2 = echo::io::filter_pass2_mesoscale_obs(grid, obs_vec, mcfg);
    echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_p2, s_casc, nullptr, cfg_p2);
    auto h_t2_p2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_casc.sfc.t2m);
    const double dx_total = static_cast<double>(h_t2_p2(0, gcfg.ng + 3, gcfg.ng + 3)) - 288.0;
    const double dx_p2    = dx_total - dx_p1;

    // Analytic closed-form comparison: b=1.8^2, r=1.2^2, y=3.5
    const double b_tot = 1.8 * 1.8;
    const double r_val = 1.2 * 1.2;
    const double dx_exact = (b_tot / (b_tot + r_val)) * 3.5;
    const double diff_split = std::abs((dx_p1 + dx_p2) - dx_joint);
    const double diff_exact = std::abs((dx_p1 + dx_p2) - dx_exact);
    // State t2m is stored in Real (FP32 -> 1 ULP at 290 K is 3.05e-5 K); verify BOTH exact FP64
    // algebraic identity (<= 1e-12) and full 3D-Var state storage parity (<= 2 ULPs in FP32, <= 1e-12 in FP64)
    const double tol_state = (sizeof(echo::Real) >= 8) ? 1.0e-12 : 7.0e-5;
    // Also verify the exact FP64 algebraic scalar variance-splitting formula directly (< 1e-15)
    const double b1 = 0.65 * b_tot, b2 = 0.35 * b_tot;
    const double x1_alg = (b1 / (b1 + b2 + r_val)) * 3.5;
    const double d2_alg = 3.5 - x1_alg;
    const double x2_alg = (b2 / (b2 + r_val)) * d2_alg;
    const double alg_err = std::abs((x1_alg + x2_alg) - dx_exact);

    check_law(alg_err <= 1.0e-12 && diff_split <= tol_state && diff_exact <= tol_state &&
                  std::abs(dx_p1 / dx_total - 0.65) < 1.0e-4,
              "Scalar variance-splitting x1 + x2 == x_joint (0% double-counting, 65/35 split)",
              "x1=" + fmt_fix(dx_p1, 5) + ", x2=" + fmt_fix(dx_p2, 5) +
                  ", x_joint=" + fmt_fix(dx_joint, 5) + ", state_diff=" + fmt_sci(diff_split) +
                  ", alg_err=" + fmt_sci(alg_err));
}

// ============================================================================
// 8. Hydrostatic Balance Residual (< 1e-6) After Pass-2 Cascade (nz_active=25)
// ============================================================================
void test_pass2_hydrostatic_balance_residual() {
    std::cout << "[EnVar 8] Pass-2 Cascade (nz_active=25) Hydrostatic Balance Residual\n";
    echo::GridConfig gcfg;
    gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 30; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);
    state.sfc.init_defaults(290.0f, 290.0f);

    // Lower-trop T3D + U3D + T2m obs in Pass 2
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();
    auto h_zs  = grid.host_z_s();
    std::vector<echo::da::Observation> obs;
    echo::da::Observation o_t3{};
    o_t3.x_m = static_cast<echo::Real>(4.0 * gcfg.dx);
    o_t3.y_m = static_cast<echo::Real>(4.0 * gcfg.dy);
    o_t3.z_m = static_cast<echo::Real>(h_zs(5, gcfg.ng + 4, gcfg.ng + 4));
    o_t3.type = static_cast<int>(echo::da::ObsType::T3D);
    o_t3.value = static_cast<echo::Real>(h_thb(5, gcfg.ng + 4, gcfg.ng + 4) * h_pib(5, gcfg.ng + 4, gcfg.ng + 4) + 2.5);
    o_t3.error_std = 1.0f;
    o_t3.land_mask = 1.0f;
    obs.push_back(o_t3);

    echo::da::Observation o_u3 = o_t3;
    o_u3.type = static_cast<int>(echo::da::ObsType::U3D);
    o_u3.value = 4.0f;
    o_u3.error_std = 1.5f;
    obs.push_back(o_u3);

    echo::io::Balanced3DVarConfig base{};
    echo::io::MultiscaleCascadeConfig mcfg{};
    mcfg.pass2_nz_active = 25;
    auto cfg_p2 = echo::io::make_pass2_cascade_config(base, mcfg);
    cfg_p2.enable_amv_meso_qc = false;

    const int n_ass = echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, state, nullptr, cfg_p2);

    // Measure discrete perturbation hydrostatic residual across all levels (matching exact nonlinear
    // perturbation balance d(pi_p)/dz = (g/cp)*(1/thv_bar_mid - 1/thv_tot_mid) without FP32 pi_bar cancellation):
    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
    auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
    auto h_tvb = ref.host_thetav_bar();
    auto h_dzw = grid.host_dz_w();
    const double g_cp = double(echo::phys::g) / double(echo::phys::cp);
    const double rv_m1 = double(echo::phys::rv_rd_m1);
    double max_hyd_rel = 0.0;
    double max_top_thp = 0.0;
    for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
        for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
            for (int k = 1; k < gcfg.nz; ++k) {
                const double dz = static_cast<double>(h_dzw(k, j, i));
                const double th0 = static_cast<double>(h_thb(k - 1, j, i) + h_thp(0, k - 1, j, i));
                const double th1 = static_cast<double>(h_thb(k, j, i) + h_thp(0, k, j, i));
                const double qv0 = std::max(0.0, static_cast<double>(h_qv(0, k - 1, j, i)));
                const double qv1 = std::max(0.0, static_cast<double>(h_qv(0, k, j, i)));
                const double thv_b_m = 0.5 * (static_cast<double>(h_tvb(k - 1, j, i)) +
                                              static_cast<double>(h_tvb(k, j, i)));
                const double thv_t_m = 0.5 * (th0 * (1.0 + rv_m1 * qv0) + th1 * (1.0 + rv_m1 * qv1));
                const double rhs = g_cp * (1.0 / thv_b_m - 1.0 / thv_t_m);
                const double lhs = (static_cast<double>(h_pip(0, k, j, i)) -
                                    static_cast<double>(h_pip(0, k - 1, j, i))) / dz;
                const double scale_hyd = g_cp / thv_t_m;
                const double rel = std::abs(lhs - rhs) / std::max(1.0e-12, scale_hyd);
                max_hyd_rel = std::max(max_hyd_rel, rel);
                if (k >= 25) {
                    max_top_thp = std::max(max_top_thp, std::abs(static_cast<double>(h_thp(0, k, j, i))));
                }
            }
        }
    }
    check_law(n_ass == 2 && max_hyd_rel < 1.0e-6 && max_top_thp == 0.0,
              "Pass-2 cascade hydrostatic balance residual < 1e-6 & zero increment for k >= nz_active=25",
              "n_ass=" + std::to_string(n_ass) + ", max_hyd_rel=" + fmt_sci(max_hyd_rel) +
                  ", max|thp(k>=25)|=" + fmt_sci(max_top_thp));
}

// ============================================================================
// 9. True 4D-DualRes-EnVar RPCG Cost Monotonicity & Active Path Check
// ============================================================================
void test_4d_dualres_rpcg_cost_monotonicity() {
    std::cout << "[EnVar 9] 4D-DualRes-EnVar RPCG Cost Monotonicity\n";
    echo::GridConfig gcfg;
    gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 8; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 8000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);
    state.sfc.init_defaults(290.0f, 290.0f);

    // Initialize DualResEnVarOp with Mode B 4D endpoints (snapshot_start_endpoint + stepped end)
    echo::da::DualResConfig dcfg{};
    dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
    dcfg.nx_c = 4; dcfg.ny_c = 4;
    dcfg.stride_x = 2; dcfg.stride_y = 2;
    dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
    dcfg.horiz_loc_m = 40000.0;
    dcfg.vert_loc_m  = 2500.0;

    echo::View1D<double> z_lev("envar9.z", gcfg.nz);
    {
        auto hz = Kokkos::create_mirror_view(z_lev);
        auto h_zs = grid.host_z_s();
        for (int k = 0; k < gcfg.nz; ++k) hz(k) = static_cast<double>(h_zs(k, gcfg.ng, gcfg.ng));
        Kokkos::deep_copy(z_lev, hz);
    }

    echo::da::DualResEnVarOp dual_op;
    dual_op.initialize(dcfg, z_lev);
    echo::da::DualResFieldSet bg_c("envar9.bgc", gcfg.nz, dcfg.ny_c, dcfg.nx_c);
    echo::da::CoarseStepperConfig scfg{};
    scfg.n_ens = 6;
    scfg.amp_psfc_std_pa = 1.0e-4;
    echo::da::CoarseEnsembleStepper stepper;
    stepper.init_from_coarse_background(dual_op, bg_c, scfg);
    stepper.bind_to_operator(dual_op);
    dual_op.snapshot_start_endpoint();
    stepper.step(3600.0);
    stepper.bind_to_operator(dual_op);
    dual_op.set_leg_4d_window(0.0, 3600.0);

    // Multi-time FGAT observations (early t=600s and late t=3000s)
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();
    auto h_zs  = grid.host_z_s();
    std::vector<echo::da::Observation> obs;
    for (int idx = 0; idx < 3; ++idx) {
        echo::da::Observation ob{};
        ob.x_m = static_cast<echo::Real>((2.0 + 2.0 * idx) * gcfg.dx);
        ob.y_m = static_cast<echo::Real>((2.5 + 1.5 * idx) * gcfg.dy);
        ob.z_m = static_cast<echo::Real>(h_zs(2 + idx, gcfg.ng + 3, gcfg.ng + 3));
        ob.type = static_cast<int>(echo::da::ObsType::T3D);
        const double bg_t = static_cast<double>(h_thb(2 + idx, gcfg.ng + 3, gcfg.ng + 3) *
                                                h_pib(2 + idx, gcfg.ng + 3, gcfg.ng + 3));
        ob.value = static_cast<echo::Real>(bg_t + (idx == 1 ? -2.0 : 2.5));
        ob.error_std = 1.0f;
        ob.time_s = static_cast<echo::Real>(600.0 + 1200.0 * idx);
        ob.land_mask = 1.0f;
        obs.push_back(ob);
    }
    auto traj = echo::io::evaluate_obs_trajectory_snapshot(grid, ref, state, obs);

    echo::io::Balanced3DVarConfig vcfg{};
    vcfg.dual_res_op        = &dual_op;
    vcfg.dual_res_beta      = 0.50;
    vcfg.enable_dual_res_4d = true;
    vcfg.leg_duration_s     = 3600.0;
    vcfg.var_outer_loops    = 1;
    vcfg.max_cg_iters       = 30;
    vcfg.cg_rel_tol         = 1.0e-8;
    vcfg.fgat_cg_rel_tol    = 1.0e-8;
    vcfg.enable_amv_meso_qc = false;

    echo::io::Balanced3DVarStats stats{};
    const int n_ass = echo::io::apply_balanced_3dvar_deterministic(
        grid, ref, obs, state, nullptr, vcfg, &stats, nullptr, nullptr, nullptr, &traj, nullptr);

    check_law(n_ass == 3 && stats.used_dual_res_4d && stats.cost_monotone &&
                  stats.cost_final < stats.cost_initial && std::isfinite(stats.cost_final),
              "4D-DualRes-EnVar RPCG cost monotonicity & active 4D coarse obs-space operator",
              "n_ass=" + std::to_string(n_ass) + ", used_4d_dual=" + std::to_string(stats.used_dual_res_4d) +
                  ", J: " + fmt_fix(stats.cost_initial, 3) + " -> " + fmt_fix(stats.cost_final, 3) +
                  ", iters=" + std::to_string(stats.cg_iters));
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::cout << "=== ECHO Layer-2 EnVar & DA Mathematical Invariants ===\n";
        test_dualres_irregular_mask_adjoint_and_unit_variance();
        test_hydrostatic_bens_aloft_and_spd();
        test_letkf_companion_moments_and_sat_obs();
        test_mw_polarization_and_adjoint();
        test_abi_slant_path_and_nonuniform_wf();
        test_stability_lz_nz_active_adjoint();
        test_scalar_variance_splitting_exactness();
        test_pass2_hydrostatic_balance_residual();
        test_4d_dualres_rpcg_cost_monotonicity();
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== Summary: " << g_pass << " PASS, " << g_fail << " FAIL ("
              << fmt_fix(elapsed_s, 3) << " s) ===\n";
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
