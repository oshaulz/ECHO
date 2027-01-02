#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/radar_p3_inverse.hpp"
#include "io/real_case_io.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

// ============================================================================
// 1. 3M P3 atten_cloud_cell(keep): Preserves mu_i & Exact 10*log10(keep) dBZ (P3-DA1)
// ============================================================================
void test_atten_cloud_cell_3m_invariants() {
    std::cout << "[Micro/DA 1] 3M P3 atten_cloud_cell(keep) Preserves mu_i & Exact 10*log10(keep) dBZ\n";
    echo::View4D<echo::Real> qv("t.qv", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> qc("t.qc", 1, 1, 1, 1), nc("t.nc", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> qr("t.qr", 1, 1, 1, 1), nr("t.nr", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> qi("t.qi", 1, 1, 1, 1), qir("t.qir", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> bir("t.bir", 1, 1, 1, 1), ni("t.ni", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> qi2("t.qi2", 1, 1, 1, 1), qir2("t.qir2", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> bir2("t.bir2", 1, 1, 1, 1), ni2("t.ni2", 1, 1, 1, 1);
    echo::View4D<echo::StorageReal> zi1("t.zi1", 1, 1, 1, 1), zi2("t.zi2", 1, 1, 1, 1);

    const double rho = 0.85;
    const double qi0 = 1.2e-3, qir0 = 4.0e-4, bir0 = 1.0e-6, ni0 = 2.0e4;
    const double zi0 = echo::radar_p3::diagnose_p3_zi(qi0, qir0, bir0, ni0, qir0 / qi0);

    auto init_cell = [&]() {
        Kokkos::deep_copy(qv, echo::Real(0.005));
        Kokkos::deep_copy(qc, echo::StorageReal(0.0f));
        Kokkos::deep_copy(nc, echo::StorageReal(0.0f));
        Kokkos::deep_copy(qr, echo::StorageReal(0.0f));
        Kokkos::deep_copy(nr, echo::StorageReal(0.0f));
        Kokkos::deep_copy(qi, echo::StorageReal(static_cast<float>(qi0)));
        Kokkos::deep_copy(qir, echo::StorageReal(static_cast<float>(qir0)));
        Kokkos::deep_copy(bir, echo::StorageReal(static_cast<float>(bir0)));
        Kokkos::deep_copy(ni, echo::StorageReal(static_cast<float>(ni0)));
        Kokkos::deep_copy(qi2, echo::StorageReal(static_cast<float>(0.5 * qi0)));
        Kokkos::deep_copy(qir2, echo::StorageReal(static_cast<float>(0.5 * qir0)));
        Kokkos::deep_copy(bir2, echo::StorageReal(static_cast<float>(0.5 * bir0)));
        Kokkos::deep_copy(ni2, echo::StorageReal(static_cast<float>(0.5 * ni0)));
        Kokkos::deep_copy(zi1, echo::StorageReal(static_cast<float>(zi0)));
        Kokkos::deep_copy(zi2, echo::StorageReal(static_cast<float>(0.5 * zi0)));
    };
    init_cell();

    const double ze_before = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
        static_cast<echo::Real>(rho), static_cast<echo::Real>(qi0), static_cast<echo::Real>(qir0),
        static_cast<echo::Real>(bir0), static_cast<echo::Real>(ni0), static_cast<echo::Real>(zi0));
    const double dbz_before = 10.0 * std::log10(std::max(1.0e-3, ze_before));
    // Dimensionless shape invariant G = (zi * ni) / (qi^2) is strictly invariant under uniform scaling by keep!
    const double shape_before = (zi0 * ni0) / (qi0 * qi0);

    const double keep = 0.25;  // alpha_clr = 0.75 -> exact -6.0206 dB shift
    const echo::Real alpha_clr = static_cast<echo::Real>(1.0 - keep);
    Kokkos::parallel_for("atten_3m_test", Kokkos::RangePolicy<echo::ExecSpace>(0, 1),
                         KOKKOS_LAMBDA(const int) {
                             echo::io::detail::atten_cloud_cell(
                                 0, 0, 0, 0, alpha_clr, echo::Real(0.01),
                                 false, false, true, true, true,
                                 qv, qc, nc, qr, nr, qi, qir, bir, ni,
                                 qi2, qir2, bir2, ni2, zi1, zi2);
                         });
    Kokkos::fence();

    auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qi);
    auto h_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bir);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ni);
    auto h_zi1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, zi1);
    auto h_zi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, zi2);

    const double qi1  = static_cast<double>(h_qi(0, 0, 0, 0));
    const double qir1 = static_cast<double>(h_qir(0, 0, 0, 0));
    const double bir1 = static_cast<double>(h_bir(0, 0, 0, 0));
    const double ni1  = static_cast<double>(h_ni(0, 0, 0, 0));
    const double z1   = static_cast<double>(h_zi1(0, 0, 0, 0));
    const double z2   = static_cast<double>(h_zi2(0, 0, 0, 0));

    const double ze_after = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
        static_cast<echo::Real>(rho), static_cast<echo::Real>(qi1), static_cast<echo::Real>(qir1),
        static_cast<echo::Real>(bir1), static_cast<echo::Real>(ni1), static_cast<echo::Real>(z1));
    const double dbz_after = 10.0 * std::log10(std::max(1.0e-3, ze_after));
    const double shape_after = (z1 * ni1) / std::max(1.0e-30, qi1 * qi1);
    const double expected_ddbz = 10.0 * std::log10(keep);
    const double actual_ddbz = dbz_after - dbz_before;
    const double shape_rel = std::abs(shape_after - shape_before) / shape_before;
    const double zi2_rel   = std::abs(z2 - keep * 0.5 * zi0) / (keep * 0.5 * zi0);

    check_law(shape_rel < 2.0e-2 && std::abs(actual_ddbz - expected_ddbz) < 0.15 && zi2_rel < 2.0e-2,
              "atten_cloud_cell(keep=0.25) scales zi1/zi2, preserves mu_i shape & shifts dBZ by 10*log10(keep)",
              "ddBZ=" + fmt_fix(actual_ddbz, 3) + " (exp " + fmt_fix(expected_ddbz, 3) +
                  "), shape_rel=" + fmt_sci(shape_rel));
}

// ============================================================================
// 2. 3-Way rime_boost Parity: p3_column.hpp == diagnostics.hpp == radar_p3_inverse.hpp (P3-B1)
// ============================================================================
void test_three_way_rime_boost_parity() {
    std::cout << "[Micro/DA 2] 3-Way rime_boost Parity (p3_column == diagnostics == radar_p3_inverse)\n";
    struct Case { const char* name; double fr, rho_r, T_k, q_liq; };
    const Case cases[] = {
        {"dry_snow",      0.00, 150.0, 260.0, 0.0000},
        {"rimed_graupel", 0.65, 500.0, 265.0, 0.0002},
        {"bright_band",   0.20, 300.0, 273.0, 0.0005},
        {"melting_snow",  0.10, 200.0, 274.2, 0.0008},
        {"wet_hail",      0.92, 850.0, 270.0, 0.0025},
        {"cold_anvil",    0.05, 250.0, 235.0, 0.0000},
    };
    double max_diff_p3_diag = 0.0;
    double max_diff_diag_inv = 0.0;
    for (const auto& c : cases) {
        const double rho_eff = (1.0 - c.fr) * 100.0 + c.fr * c.rho_r;
        const double rb_p3   = echo::microphysics::p3_ice_rime_boost(c.fr, c.rho_r, rho_eff, c.T_k, c.q_liq);
        const double rb_diag = echo::ensemble::compute_p3_ice_rime_boost(c.fr, c.rho_r, rho_eff, c.T_k, c.q_liq);
        const double rb_inv  = echo::radar_p3::compute_ice_rime_boost(c.fr, c.rho_r, c.T_k, c.q_liq);
        max_diff_p3_diag  = std::max(max_diff_p3_diag, std::abs(rb_p3 - rb_diag));
        max_diff_diag_inv = std::max(max_diff_diag_inv, std::abs(rb_diag - rb_inv));
    }
    check_law(max_diff_p3_diag <= 1.0e-12 && max_diff_diag_inv <= 1.0e-12,
              "3-way rime_boost bit-level parity across all 6 hydrometeor regimes",
              "max|p3-diag|=" + fmt_sci(max_diff_p3_diag) + ", max|diag-inv|=" + fmt_sci(max_diff_diag_inv));
}

// ============================================================================
// 3. Radar Forward-Inverse Round-Trip & LH-IAU Linear-Z 50/50 Blend (P2-DA5, RAD-DA2)
// ============================================================================
void test_radar_roundtrip_and_linear_z_blend() {
    std::cout << "[Micro/DA 3] Radar Forward-Inverse Round-Trip & LH-IAU Linear-Z 50/50 Blend\n";
    // 3a. Exact analytical rain reflectivity forward-inverse round-trip
    double max_rt_err = 0.0;
    for (double dbz_in : {15.0, 30.0, 45.0, 55.0}) {
        double qr = 0.0, nr = 0.0;
        echo::radar_p3::invert_dbz_to_p3_rain(dbz_in, 1.15, qr, nr);
        const double dbz_out = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
            echo::Real(1.15), static_cast<echo::Real>(qr), static_cast<echo::Real>(nr),
            echo::Real(0.0), echo::Real(0.0), echo::Real(0.0), echo::Real(0.0)));
        max_rt_err = std::max(max_rt_err, std::abs(dbz_out - dbz_in));
    }
    check_law(max_rt_err < 0.05,
              "Rain radar inverse -> forward round-trip exact across 15..55 dBZ",
              "max|err|=" + fmt_fix(max_rt_err, 4) + " dB");

    // 3b. LH-IAU Linear-Z 50/50 blend preserves convective core (-3.01 dB, not dBZ-space average!)
    const double dbz_core = 45.0;
    const double dbz_clr  = -30.0;
    const double z_blend  = 0.5 * std::pow(10.0, 0.1 * dbz_core) + 0.5 * std::pow(10.0, 0.1 * dbz_clr);
    const double dbz_lin  = 10.0 * std::log10(z_blend);
    const double dbz_bad  = 0.5 * (dbz_core + dbz_clr);  // Wrong dBZ-space average = 7.5 dBZ
    check_law(std::abs(dbz_lin - (dbz_core - 3.0103)) < 0.01 && (dbz_lin - dbz_bad) > 30.0,
              "Linear-Z 50/50 blend gives exact -3.01 dB shift (preserves moving storm cores)",
              "linear_Z=" + fmt_fix(dbz_lin, 2) + " dBZ vs dBZ_avg=" + fmt_fix(dbz_bad, 2) + " dBZ");
}

// ============================================================================
// 4. Bourgouin T_sfc > T0 => FRZR == 0, Stability-Gated GUST, Physical SLR (P4/P7/P8-DIAG1)
// ============================================================================
void test_diagnostics_frzr_gust_slr() {
    std::cout << "[Micro/DA 4] Diagnostics: T_sfc>T0 => FRZR==0, Stability-Gated GUST, Physical SLR\n";
    echo::GridConfig gcfg;
    gcfg.nx = 4; gcfg.ny = 2; gcfg.nz = 16; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 8000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);

    auto h_thp  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
    auto h_thb  = ref.host_theta_bar();
    auto h_pib  = ref.host_pi_bar();
    auto h_u    = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.u);
    auto h_qv   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
    auto h_qr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qr);
    auto h_nr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.nr);
    auto h_qi   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
    auto h_qir  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qir);
    auto h_bir  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.bir);
    auto h_ni   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.ni);
    auto h_t2m  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t2m);
    auto h_u10m = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.u10m);
    auto h_hfx  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.hfx);
    auto h_pblh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.pblh);
    auto h_z    = grid.host_z_s();

    // 4 distinct columns at j = ng:
    //   i = ng+0: Warm surface (T_sfc = 276 K > T0) with rain + warm nose -> MUST NOT be FRZR!
    //   i = ng+1: Stable nocturnal inversion (hfx = -30, pblh = 150, u_aloft = 18, u10 = 4) -> suppressed GUST
    //   i = ng+2: Unstable convective BL (hfx = +220, pblh = 1500, u_aloft = 18, u10 = 4) -> stronger GUST
    //   i = ng+3: Cold unrimed dendrite snow (T = 263 K, fr = 0.0) vs rimed graupel at (ng+1, ng+3)
    const int j0 = gcfg.ng;
    const int j1 = gcfg.ng + 1;
    for (int k = 0; k < gcfg.nz; ++k) {
        const double zk = static_cast<double>(h_z(k, j0, gcfg.ng));
        const double pib = static_cast<double>(h_pib(k, j0, gcfg.ng));
        const double thb = static_cast<double>(h_thb(k, j0, gcfg.ng));

        // Col (j0, ng+0): Warm surface T=276 K, aloft warm nose 277 K, raining
        const double T_warm = (zk < 1500.0) ? 276.0 : std::max(240.0, 276.0 - 0.006 * (zk - 1500.0));
        h_thp(0, k, j0, gcfg.ng + 0) = static_cast<echo::Real>(T_warm / pib - thb);
        h_qr(0, k, j0, gcfg.ng + 0)  = echo::StorageReal(0.0008f);
        h_nr(0, k, j0, gcfg.ng + 0)  = echo::StorageReal(1.0e4f);

        // Col (j0, ng+1): Strong nocturnal inversion, LLJ aloft u = 18 m/s
        const double T_sbl = (zk < 500.0) ? (265.0 + 0.016 * zk) : (273.0 - 0.005 * (zk - 500.0));
        h_thp(0, k, j0, gcfg.ng + 1) = static_cast<echo::Real>(T_sbl / pib - thb);
        h_u(0, k, j0, gcfg.ng + 1)   = static_cast<echo::Real>((zk < 1000.0) ? (4.0 + 14.0 * zk / 1000.0) : 18.0);
        h_u(0, k, j0, gcfg.ng + 2)   = h_u(0, k, j0, gcfg.ng + 1);

        // Col (j0, ng+2): Well-mixed unstable CBL, same wind profile
        const double T_cbl = (zk < 1500.0) ? (295.0 - 0.0098 * zk) : (280.3 - 0.005 * (zk - 1500.0));
        h_thp(0, k, j0, gcfg.ng + 2) = static_cast<echo::Real>(T_cbl / pib - thb);
        h_qv(0, k, j0, gcfg.ng + 2)  = echo::Real(0.008);

        // Col (j0, ng+3): Cold unrimed dendrite snow
        const double T_snw = std::max(230.0, 263.0 - 0.006 * zk);
        h_thp(0, k, j0, gcfg.ng + 3) = static_cast<echo::Real>(T_snw / pib - thb);
        h_qi(0, k, j0, gcfg.ng + 3)  = echo::StorageReal(0.0008f);
        h_qir(0, k, j0, gcfg.ng + 3) = echo::StorageReal(0.0f);
        h_bir(0, k, j0, gcfg.ng + 3) = echo::StorageReal(0.0f);
        h_ni(0, k, j0, gcfg.ng + 3)  = echo::StorageReal(2.0e4f);

        // Col (j1, ng+3): Dense rimed graupel snow (T = 271 K, fr = 0.85, rho_r = 700)
        const double T_grp = std::max(230.0, 271.0 - 0.006 * zk);
        h_thp(0, k, j1, gcfg.ng + 3) = static_cast<echo::Real>(T_grp / pib - thb);
        h_qi(0, k, j1, gcfg.ng + 3)  = echo::StorageReal(0.0010f);
        h_qir(0, k, j1, gcfg.ng + 3) = echo::StorageReal(0.00085f);
        h_bir(0, k, j1, gcfg.ng + 3) = echo::StorageReal(0.00085f / 700.0f);
        h_ni(0, k, j1, gcfg.ng + 3)  = echo::StorageReal(2.0e3f);
    }

    h_t2m(0, j0, gcfg.ng + 0) = echo::Real(276.0);
    h_t2m(0, j0, gcfg.ng + 1) = echo::Real(265.0);
    h_u10m(0, j0, gcfg.ng + 1) = echo::Real(4.0);
    h_hfx(0, j0, gcfg.ng + 1) = echo::Real(-30.0);
    h_pblh(0, j0, gcfg.ng + 1) = echo::Real(150.0);

    h_t2m(0, j0, gcfg.ng + 2) = echo::Real(295.0);
    h_u10m(0, j0, gcfg.ng + 2) = echo::Real(4.0);
    h_hfx(0, j0, gcfg.ng + 2) = echo::Real(220.0);
    h_pblh(0, j0, gcfg.ng + 2) = echo::Real(1500.0);

    h_t2m(0, j0, gcfg.ng + 3) = echo::Real(263.0);
    h_t2m(0, j1, gcfg.ng + 3) = echo::Real(271.0);

    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.qr, h_qr);
    Kokkos::deep_copy(state.nr, h_nr);
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.qir, h_qir);
    Kokkos::deep_copy(state.bir, h_bir);
    Kokkos::deep_copy(state.ni, h_ni);
    Kokkos::deep_copy(state.sfc.t2m, h_t2m);
    Kokkos::deep_copy(state.sfc.u10m, h_u10m);
    Kokkos::deep_copy(state.sfc.hfx, h_hfx);
    Kokkos::deep_copy(state.sfc.pblh, h_pblh);

    echo::ensemble::EnsembleDiagnostics diag(gcfg);
    echo::ensemble::compute_swath_only_diagnostics(grid, ref, state, diag);

    auto h_ptype = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.ptype);
    auto h_gust  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.gust_10m);
    auto h_slr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.slr);

    const int ptype_warm = static_cast<int>(std::lround(static_cast<double>(h_ptype(0, j0, gcfg.ng + 0))));
    check_law(ptype_warm != static_cast<int>(echo::ensemble::PrecipType::FreezingRain),
              "Bourgouin T_sfc > 273.15 K strictly forbids FreezingRain (FRZR == 0)",
              "ptype=" + std::to_string(ptype_warm));

    const double gust_sbl = static_cast<double>(h_gust(0, j0, gcfg.ng + 1));
    const double gust_cbl = static_cast<double>(h_gust(0, j0, gcfg.ng + 2));
    check_law(gust_cbl > gust_sbl + 1.0 && gust_sbl >= 4.0,
              "Stability-gated GUST suppresses nocturnal SBL mixing vs daytime CBL",
              "gust_sbl=" + fmt_fix(gust_sbl, 2) + ", gust_cbl=" + fmt_fix(gust_cbl, 2));

    const double slr_dend = static_cast<double>(h_slr(0, j0, gcfg.ng + 3));
    const double slr_grpl = static_cast<double>(h_slr(0, j1, gcfg.ng + 3));
    check_law(slr_dend >= 5.0 && slr_dend <= 25.0 && slr_grpl >= 3.0 && slr_grpl <= 15.0 && slr_dend > slr_grpl,
              "Physical SLR bounds [3, 25] & unrimed dendrite SLR > rimed graupel SLR",
              "slr_dend=" + fmt_fix(slr_dend, 2) + ", slr_grpl=" + fmt_fix(slr_grpl, 2));
}

// ============================================================================
// 5. v5.4.0 3M P3 Snow d_snow_cap Parity, Hail Invariance & Aggregation mu_i Conservation
// ============================================================================
void test_v540_p3_3m_snow_cap_and_aggregation() {
    std::cout << "[Micro/DA 5] v5.4.0 3M P3 Snow d_snow_cap Parity, Hail Invariance & Aggregation mu_i\n";

    // 5a. Unrimed stratiform snow (fr=0, T=-5C, ni=ni_floor, mu_i=2): 3M matches 2M within 1.0 dB
    //     across qi = 0.01..0.50 g/kg (eliminating +13..+17 dB blowup!)
    const double rho = 1.0;
    const double T_k = 268.15;
    double max_diff_db = 0.0;
    double dbz_3m_001 = 0.0;
    for (double qi_g : {0.01, 0.02, 0.05, 0.50}) {
        const double qi = qi_g * 1.0e-3;
        const double ni = 10.0 + std::min(2.0e4, qi / 1.8e-7);
        const echo::Real zi = echo::microphysics::p3_zi_from_moments(
            static_cast<echo::Real>(qi), static_cast<echo::Real>(ni),
            echo::Real(100.0), echo::Real(2.0));
        const double ze_2m = echo::ensemble::compute_p3_ice_ze_mm6_m3(
            static_cast<echo::Real>(rho), static_cast<echo::Real>(qi),
            echo::Real(0.0), echo::Real(0.0), static_cast<echo::Real>(ni),
            static_cast<echo::Real>(T_k), echo::Real(0.0));
        const double ze_3m = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
            static_cast<echo::Real>(rho), static_cast<echo::Real>(qi),
            echo::Real(0.0), echo::Real(0.0), static_cast<echo::Real>(ni), zi,
            static_cast<echo::Real>(T_k), echo::Real(0.0));
        const double dbz_2m = 10.0 * std::log10(std::max(1.0e-3, ze_2m));
        const double dbz_3m = 10.0 * std::log10(std::max(1.0e-3, ze_3m));
        if (qi_g < 0.015) dbz_3m_001 = dbz_3m;
        max_diff_db = std::max(max_diff_db, std::abs(dbz_3m - dbz_2m));
    }
    check_law(max_diff_db < 1.0 && dbz_3m_001 < 5.0,
              "3M P3 unrimed snow matches 2M d_snow_cap within 1 dB & keeps 0.01 g/kg < 5 dBZ",
              "max|3M-2M|=" + fmt_fix(max_diff_db, 3) + " dB, dbz(0.01)=" + fmt_fix(dbz_3m_001, 2) + " dBZ");

    // 5b. Convective rimed graupel/hail (fr=0.95, rho_r=850): d_eq_cap leaves hail reflectivity untouched (>45 dBZ)
    const double qi_h = 2.0e-3, qir_h = 1.9e-3, bir_h = qir_h / 850.0, ni_h = 500.0;
    const double rho_eff_h = 0.05 * 100.0 + 0.95 * 850.0;
    const echo::Real zi_h = echo::microphysics::p3_zi_from_moments(
        static_cast<echo::Real>(qi_h), static_cast<echo::Real>(ni_h),
        static_cast<echo::Real>(rho_eff_h), echo::Real(1.0));
    const double ze_hail = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
        echo::Real(0.95), static_cast<echo::Real>(qi_h), static_cast<echo::Real>(qir_h),
        static_cast<echo::Real>(bir_h), static_cast<echo::Real>(ni_h), zi_h,
        echo::Real(270.0), echo::Real(1.5e-3));
    const double dbz_hail = 10.0 * std::log10(std::max(1.0e-3, ze_hail));
    check_law(dbz_hail > 45.0,
              "Convective rimed graupel/hail (fr=0.95) remains uncapped (>45 dBZ)",
              "dbz_hail=" + fmt_fix(dbz_hail, 2) + " dBZ");

    // 5c. Snow aggregation exponent 1.00 conserves Gamma shape parameter G(mu_i) = zi / n_d6
    echo::Real T = echo::Real(270.0), th_tot = echo::Real(275.0);
    const echo::Real pi_tot = T / th_tot;
    const echo::Real p_tot = echo::Real(90000.0);
    const echo::Real es_i = echo::microphysics::p3_esat_ice(T);
    echo::Real qv = static_cast<echo::Real>(echo::phys::eps_v) * es_i / (p_tot - es_i);
    echo::Real qc = echo::Real(0.0), nc = echo::Real(0.0);
    echo::Real qr = echo::Real(0.0), nr = echo::Real(0.0);
    echo::Real qi = echo::Real(3.0e-4), qir = echo::Real(0.0), bir = echo::Real(0.0);
    echo::Real ni = echo::Real(5.0e4);
    echo::Real zi = echo::microphysics::p3_zi_from_moments(qi, ni, echo::Real(100.0), echo::Real(2.0));
    echo::Real qi_hm = echo::Real(0.0), ni_hm = echo::Real(0.0), zi_hm = echo::Real(0.0);
    const double g_before = static_cast<double>(zi) / echo::microphysics::p3_ice_n_d6(qi, ni, echo::Real(100.0));
    const double ni_before = static_cast<double>(ni);
    for (int s = 0; s < 35; ++s) {
        echo::microphysics::p3_ice_subzero_step_impl<true, false, true>(
            T, th_tot, pi_tot, p_tot, echo::Real(1.0), echo::Real(60.0),
            qv, qc, nc, qr, nr, qi, qir, bir, ni, qi_hm, ni_hm, zi, zi_hm);
    }
    const double g_after = static_cast<double>(zi) / echo::microphysics::p3_ice_n_d6(qi, ni, echo::Real(100.0));
    const double g_rel = std::abs(g_after - g_before) / std::max(1.0e-6, g_before);
    check_law(static_cast<double>(ni) < 0.85 * ni_before && g_rel < 0.02,
              "3M snow aggregation (exp=1.00) decays ni while conserving Gamma shape G(mu_i)",
              "ni=" + fmt_sci(ni_before) + "->" + fmt_sci(static_cast<double>(ni)) +
                  ", G=" + fmt_fix(g_before, 3) + "->" + fmt_fix(g_after, 3));

    // 5d. v5.4.1 low-qc warm-rain autoconversion onset taper over [0.5e-4, 2.0e-4] kg/kg:
    //     trace stratus qc (0.4e-4) produces 0 rain, mid qc (1.25e-4) is 50%-tapered,
    //     convective qc (3.0e-4) retains full KK2000 autoconversion.
    struct WarmAutoCol {
        echo::Real thb = echo::Real(290.0), pib = echo::Real(0.97), rhob = echo::Real(1.1);
        echo::Real dzs = echo::Real(200.0), thp_v = echo::Real(0.0), pip_v = echo::Real(0.0);
        echo::Real qv_v = echo::Real(0.010), qc_v = echo::Real(0.0), nc_v = echo::Real(1.0e8);
        echo::Real qr_v = echo::Real(0.0), nr_v = echo::Real(0.0);
        echo::Real qi_v = echo::Real(0.0), qir_v = echo::Real(0.0), bir_v = echo::Real(0.0), ni_v = echo::Real(0.0);
        echo::Real pr_v = echo::Real(0.0);
        ECHO_INLINE echo::Real th_bar(int) const { return thb; }
        ECHO_INLINE echo::Real pi_bar(int) const { return pib; }
        ECHO_INLINE echo::Real rho_bar(int) const { return rhob; }
        ECHO_INLINE echo::Real dz_s(int) const { return dzs; }
        ECHO_INLINE echo::Real& thp(int) { return thp_v; }
        ECHO_INLINE echo::Real pip(int) const { return pip_v; }
        ECHO_INLINE echo::Real& qv(int) { return qv_v; }
        ECHO_INLINE echo::Real& qc(int) { return qc_v; }
        ECHO_INLINE echo::Real& nc(int) { return nc_v; }
        ECHO_INLINE echo::Real& qr(int) { return qr_v; }
        ECHO_INLINE echo::Real& nr(int) { return nr_v; }
        ECHO_INLINE echo::Real& qi(int) { return qi_v; }
        ECHO_INLINE echo::Real& qir(int) { return qir_v; }
        ECHO_INLINE echo::Real& bir(int) { return bir_v; }
        ECHO_INLINE echo::Real& ni(int) { return ni_v; }
        ECHO_INLINE echo::Real w_half(int) const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real land_frac() const { return echo::Real(1.0); }
        ECHO_INLINE void add_precip_rain(echo::Real) {}
        ECHO_INLINE void add_precip_ice(echo::Real) {}
        ECHO_INLINE echo::Real& precip_rate() { return pr_v; }
    };
    auto run_auto = [](echo::Real qc_init) {
        WarmAutoCol c;
        const echo::Real T_w = c.thb * c.pib;
        const echo::Real p_w = static_cast<echo::Real>(echo::phys::p0) *
                               std::pow(static_cast<double>(c.pib), echo::phys::cp / echo::phys::Rd);
        const echo::Real es_w = echo::microphysics::p3_esat_liquid(T_w);
        c.qv_v = static_cast<echo::Real>(echo::phys::eps_v) * es_w / (p_w - es_w);
        c.qc_v = qc_init;
        echo::microphysics::step_p3_column(c, 1, 60.0, false, false);
        return static_cast<double>(c.qr_v);
    };
    const double qr_trace = run_auto(echo::Real(0.4e-4));
    const double qr_mid   = run_auto(echo::Real(1.25e-4));
    const double qr_conv  = run_auto(echo::Real(3.0e-4));
    check_law(qr_trace == 0.0 && qr_mid > 0.0 && qr_conv > 10.0 * qr_mid,
              "v5.4.1 low-qc autoconversion taper blocks trace stratus (0.4e-4) while preserving convective rain (3e-4)",
              "qr(0.4e-4)=" + fmt_sci(qr_trace) + ", qr(1.25e-4)=" + fmt_sci(qr_mid) +
                  ", qr(3.0e-4)=" + fmt_sci(qr_conv));
}

// ============================================================================
// 6. v5.4.2 Exact Dry-Density PWAT Diagnostic (Eliminates rho_bar Airmass Bias)
// ============================================================================
void test_v542_exact_dry_density_pwat() {
    std::cout << "[Micro/DA 6] v5.4.2 Exact Dry-Density PWAT Diagnostic (Zero rho_bar Airmass Bias)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 16; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);
    echo::State state(gcfg);

    // Perturb column: warm humid Gulf column (+18 K, qv=0.016) vs cold Plains column (-22 K, qv=0.004)
    auto h_thp  = Kokkos::create_mirror_view(state.theta_p);
    auto h_pip  = Kokkos::create_mirror_view(state.pi_p);
    auto h_qv   = Kokkos::create_mirror_view(state.qv);
    auto h_thb  = ref.host_theta_bar();
    auto h_pib  = ref.host_pi_bar();
    auto h_rhob = ref.host_rho_bar();
    auto h_dzs  = grid.host_dz_s();

    for (int k = 0; k < gcfg.nz; ++k) {
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const bool is_warm = (i < gcfg.ng + 2);
                h_thp(0, k, j, i) = is_warm ? echo::Real(18.0) : echo::Real(-22.0);
                h_pip(0, k, j, i) = is_warm ? echo::Real(-0.005) : echo::Real(0.008);
                h_qv(0, k, j, i)  = is_warm ? echo::Real(0.016) : echo::Real(0.004);
            }
        }
    }
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.pi_p, h_pip);
    Kokkos::deep_copy(state.qv, h_qv);

    echo::ensemble::EnsembleDiagnostics diag(gcfg);
    echo::ensemble::compute_convective_diagnostics(grid, ref, state, diag);
    auto h_pwat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.pwat_mm);

    auto check_col = [&](int j, int i, const char* tag) {
        double pwat_exact = 0.0, pwat_rhobar = 0.0;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double dzk  = static_cast<double>(h_dzs(k, j, i));
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, j, i) + h_pip(0, k, j, i)));
            const double p_k  = echo::phys::p0 * std::pow(pi_k, echo::phys::cp / echo::phys::Rd);
            const double T_k  = static_cast<double>(h_thb(k, j, i) + h_thp(0, k, j, i)) * pi_k;
            const double qv_k = static_cast<double>(h_qv(0, k, j, i));
            const double rho_d = p_k / (echo::phys::Rd * T_k * (1.0 + (echo::phys::Rv / echo::phys::Rd) * qv_k));
            pwat_exact  += rho_d * qv_k * dzk;
            pwat_rhobar += static_cast<double>(h_rhob(k, j, i)) * qv_k * dzk;
        }
        const double got = static_cast<double>(h_pwat(0, j, i));
        const double rel_err = std::abs(got - pwat_exact) / std::max(1.0e-6, pwat_exact);
        const double bar_err = std::abs(pwat_rhobar - pwat_exact) / std::max(1.0e-6, pwat_exact);
        check_law(rel_err < 5.0e-4 && bar_err > 0.05,
                  std::string("v5.4.2 exact dry-density PWAT matches analytic integral on ") + tag,
                  "got=" + fmt_fix(got, 3) + " mm, exact=" + fmt_fix(pwat_exact, 3) +
                      " mm, old_rhobar=" + fmt_fix(pwat_rhobar, 3) + " mm, rel_err=" + fmt_sci(rel_err));
    };
    check_col(gcfg.ng + 1, gcfg.ng + 1, "warm humid Gulf column");
    check_col(gcfg.ng + 1, gcfg.ng + 3, "cold dry Plains column");
}

// ============================================================================
// 7. v5.4.3 P3 Raindrop Breakup Onset (0.80 mm -> Dv_eq ~ 1.101 mm) & 2.5 mm Ze Cap
// ============================================================================
void test_v543_p3_rain_breakup_and_ze_cap() {
    std::cout << "[Micro/DA 7] v5.4.3 P3 Raindrop Breakup Equilibrium (Dv_eq ~ 1.101 mm) & 2.5 mm Ze Cap\n";

    struct BreakupCol {
        // Thick layer isolates pure collisional self-collection/breakup with negligible sedimentation loss
        echo::Real dz_v = echo::Real(1.0e6);
        echo::Real rhob = echo::Real(1.15), pib = echo::Real(0.98), thb = echo::Real(292.0);
        echo::Real thp_v = echo::Real(0.0), pip_v = echo::Real(0.0);
        echo::Real qv_v = echo::Real(0.0), qc_v = echo::Real(0.0), nc_v = echo::Real(0.0);
        echo::Real qr_v = echo::Real(2.0e-3), nr_v = echo::Real(1.0);
        echo::Real qi_v = echo::Real(0.0), qir_v = echo::Real(0.0), bir_v = echo::Real(0.0), ni_v = echo::Real(0.0);
        echo::Real pr_v = echo::Real(0.0);
        ECHO_INLINE echo::Real dz_s(int) const { return dz_v; }
        ECHO_INLINE echo::Real rho_bar(int) const { return rhob; }
        ECHO_INLINE echo::Real pi_bar(int) const { return pib; }
        ECHO_INLINE echo::Real th_bar(int) const { return thb; }
        ECHO_INLINE echo::Real& thp(int) { return thp_v; }
        ECHO_INLINE echo::Real pip(int) const { return pip_v; }
        ECHO_INLINE echo::Real& qv(int) { return qv_v; }
        ECHO_INLINE echo::Real& qc(int) { return qc_v; }
        ECHO_INLINE echo::Real& nc(int) { return nc_v; }
        ECHO_INLINE echo::Real& qr(int) { return qr_v; }
        ECHO_INLINE echo::Real& nr(int) { return nr_v; }
        ECHO_INLINE echo::Real& qi(int) { return qi_v; }
        ECHO_INLINE echo::Real& qir(int) { return qir_v; }
        ECHO_INLINE echo::Real& bir(int) { return bir_v; }
        ECHO_INLINE echo::Real& ni(int) { return ni_v; }
        ECHO_INLINE echo::Real w_half(int) const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real land_frac() const { return echo::Real(1.0); }
        ECHO_INLINE void add_precip_rain(echo::Real) {}
        ECHO_INLINE void add_precip_ice(echo::Real) {}
        ECHO_INLINE echo::Real& precip_rate() { return pr_v; }
    };

    auto run_breakup_eq = [](double dv_init_m) {
        BreakupCol c;
        const echo::Real T_w = c.thb * c.pib;
        const echo::Real p_w = static_cast<echo::Real>(echo::phys::p0) *
                               std::pow(static_cast<double>(c.pib), echo::phys::cp / echo::phys::Rd);
        const echo::Real es_w = echo::microphysics::p3_esat_liquid(T_w);
        const echo::Real qs_w = static_cast<echo::Real>(echo::phys::eps_v) * es_w / (p_w - es_w);
        const double m_drop = (echo::phys::pi_num / 6.0) * echo::phys::rho_w * dv_init_m * dv_init_m * dv_init_m;
        c.qr_v = echo::Real(2.0e-3);
        c.nr_v = static_cast<echo::Real>(2.0e-3 / m_drop);
        for (int s = 0; s < 120; ++s) {
            c.qv_v = qs_w;
            c.qr_v = echo::Real(2.0e-3);  // Hold qr fixed (steady heavy-rain core) to isolate breakup/self-collection
            echo::microphysics::step_p3_column(c, 1, 5.0, false, false);
        }
        const double m_eq = static_cast<double>(c.qr_v) / std::max(1.0, static_cast<double>(c.nr_v));
        return std::cbrt(6.0 * m_eq / (echo::phys::pi_num * echo::phys::rho_w)) * 1000.0;  // mm
    };

    const double dv_from_big   = run_breakup_eq(2.0e-3);
    const double dv_from_small = run_breakup_eq(0.5e-3);
    const double dv_analytic   = (0.80e-3 + std::log(2.0) / 2300.0) * 1000.0;  // 1.1014 mm

    // Diagnostics d_r cap at 2.5 mm conserving qr: d_r=3.5 mm must equal d_r=2.5 mm exactly,
    // and Dv=1.101 mm vs old buggy 1.401 mm cuts heavy-rain Ze by ~3.14 dB (3*10*log10(1.401/1.101))!
    const echo::Real rho_t = echo::Real(1.15);
    const echo::Real qr_t  = echo::Real(2.0e-3);
    auto nr_for_dv = [&](double dv_m) {
        return static_cast<echo::Real>(static_cast<double>(qr_t) /
                                       ((echo::phys::pi_num / 6.0) * echo::phys::rho_w * dv_m * dv_m * dv_m));
    };
    const double ze_25 = echo::ensemble::compute_p3_rain_ze_mm6_m3(rho_t, qr_t, nr_for_dv(2.5e-3));
    const double ze_35 = echo::ensemble::compute_p3_rain_ze_mm6_m3(rho_t, qr_t, nr_for_dv(3.5e-3));
    const double ze_20 = echo::ensemble::compute_p3_rain_ze_mm6_m3(rho_t, qr_t, nr_for_dv(2.0e-3));
    const double dbz_new = 10.0 * std::log10(echo::ensemble::compute_p3_rain_ze_mm6_m3(rho_t, qr_t, nr_for_dv(1.101e-3)));
    const double dbz_old = 10.0 * std::log10(echo::ensemble::compute_p3_rain_ze_mm6_m3(rho_t, qr_t, nr_for_dv(1.401e-3)));

    check_law(std::abs(dv_from_big - dv_analytic) < 0.03 &&
                  std::abs(dv_from_small - dv_analytic) < 0.03 &&
                  std::abs(ze_35 - ze_25) / std::max(1.0, ze_25) < 1.0e-6 &&
                  ze_20 < ze_25 * 0.6 &&
                  (dbz_old - dbz_new) > 3.0,
              "v5.4.3 (#367): P3 rain breakup converges to Dv_eq ~ 1.101 mm from both sides & diagnostics caps d_r at 2.5 mm",
              "Dv_eq(big/small/exact)=(" + fmt_fix(dv_from_big, 3) + "/" + fmt_fix(dv_from_small, 3) + "/" +
                  fmt_fix(dv_analytic, 3) + " mm), Ze_cap_rel=" +
                  fmt_sci(std::abs(ze_35 - ze_25) / std::max(1.0, ze_25)) +
                  ", dBZ(1.401->1.101)=" + fmt_fix(dbz_old, 2) + "->" + fmt_fix(dbz_new, 2));
}

// ============================================================================
// 8. P3 Exact Exponential-PSD Rain Evaporation & Cirrus Microphysics Invariants
// ============================================================================
void test_p3_rain_evap_integral_and_cirrus_physics() {
    std::cout << "[Micro/DA 8] P3 Exact Rain Evaporation Integral & Cirrus HW10 / Cold-Agg / Porosity Invariants\n";

    struct SingleCellCol {
        echo::Real dz_v = echo::Real(1.0e6);
        echo::Real rhob = echo::Real(1.1), pib = echo::Real(0.97), thb = echo::Real(300.0);
        echo::Real thp_v = echo::Real(0.0), pip_v = echo::Real(0.0);
        echo::Real qv_v = echo::Real(0.0), qc_v = echo::Real(0.0), nc_v = echo::Real(0.0);
        echo::Real qr_v = echo::Real(0.0), nr_v = echo::Real(0.0);
        echo::Real qi_v = echo::Real(0.0), qir_v = echo::Real(0.0), bir_v = echo::Real(0.0), ni_v = echo::Real(0.0);
        echo::Real zi1_v = echo::Real(0.0);
        ECHO_INLINE echo::Real dz_s(int) const { return dz_v; }
        ECHO_INLINE echo::Real rho_bar(int) const { return rhob; }
        ECHO_INLINE echo::Real pi_bar(int) const { return pib; }
        ECHO_INLINE echo::Real th_bar(int) const { return thb; }
        ECHO_INLINE echo::Real& thp(int) { return thp_v; }
        ECHO_INLINE echo::Real pip(int) const { return pip_v; }
        ECHO_INLINE echo::Real& qv(int) { return qv_v; }
        ECHO_INLINE echo::Real& qc(int) { return qc_v; }
        ECHO_INLINE echo::Real& nc(int) { return nc_v; }
        ECHO_INLINE echo::Real& qr(int) { return qr_v; }
        ECHO_INLINE echo::Real& nr(int) { return nr_v; }
        ECHO_INLINE echo::Real& qi(int) { return qi_v; }
        ECHO_INLINE echo::Real& qir(int) { return qir_v; }
        ECHO_INLINE echo::Real& bir(int) { return bir_v; }
        ECHO_INLINE echo::Real& ni(int) { return ni_v; }
        ECHO_INLINE echo::Real get_zi1(int) const { return zi1_v; }
        ECHO_INLINE void set_zi1(int, echo::Real z) { zi1_v = z; }
        ECHO_INLINE echo::Real w_half(int) const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real land_frac() const { return echo::Real(1.0); }
        ECHO_INLINE void add_precip_rain(echo::Real) {}
        ECHO_INLINE void add_precip_ice(echo::Real) {}
    };

    // (a) Exact exponential-PSD rain evaporation integral vs numerical quadrature at Dv_eq = 1.101 mm
    {
        SingleCellCol c;
        const double T_k = 293.0, p_pa = 92000.0;
        const double pi_c = std::pow(p_pa / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
        const double rho = p_pa / (echo::phys::Rd * T_k);
        c.pib = static_cast<echo::Real>(pi_c);
        c.thb = static_cast<echo::Real>(T_k / pi_c);
        c.rhob = static_cast<echo::Real>(rho);
        const double es_l = static_cast<double>(echo::microphysics::p3_esat_liquid(static_cast<echo::Real>(T_k)));
        const double qs_l = static_cast<double>(echo::microphysics::qsat_from_es(
            static_cast<echo::Real>(es_l), static_cast<echo::Real>(p_pa)));
        const double qr0 = 5.0e-4;
        const double dv_m = 1.101e-3;
        const double nr0 = qr0 / ((echo::phys::pi_num / 6.0) * echo::phys::rho_w * dv_m * dv_m * dv_m);
        c.qv_v = static_cast<echo::Real>(0.55 * qs_l);
        c.qr_v = static_cast<echo::Real>(qr0);
        c.nr_v = static_cast<echo::Real>(nr0);

        const double dt_s = 1.0;
        echo::microphysics::step_p3_column(c, 1, dt_s, false, echo::Real(1.0e8), 1);
        const double dT_model = static_cast<double>(c.thp_v) * pi_c;  // K over 1 s

        // Exact numerical Atlas-Ulbrich exponential-PSD integral:
        // int_0^inf D * lambda * exp(-lambda * D) * (0.78 + 0.308 * Sc^(1/3) * sqrt(Re(D))) dD
        const double lam = std::cbrt(6.0) / dv_m;
        const double dv_diff = 2.11e-5 * std::pow(T_k / echo::phys::T0, 1.94) * (echo::phys::p0 / p_pa);
        const double ka = 2.43e-2 * (T_k / echo::phys::T0);
        const double ab_l = (echo::phys::Lv * echo::phys::Lv) / (ka * echo::phys::Rv * T_k * T_k) +
                            (echo::phys::Rv * T_k) / (dv_diff * es_l);
        const double sc13 = std::cbrt((1.7e-5 / rho) / dv_diff);
        const double rho_fac = std::sqrt(1.225 / rho);
        const int n_q = 4000;
        const double d_max = 15.0 / lam;
        const double dd = d_max / n_q;
        double integ = 0.0;
        for (int m = 0; m < n_q; ++m) {
            const double D = (m + 0.5) * dd;
            const double vt = std::max(0.0, std::min(12.0, (9.65 - 10.3 * std::exp(-600.0 * D)) * rho_fac));
            const double re = rho * vt * D / 1.7e-5;
            const double fv = 0.78 + 0.308 * sc13 * std::sqrt(std::max(0.0, re));
            integ += D * lam * std::exp(-lam * D) * fv * dd;
        }
        const double sub_sat = (qs_l - 0.55 * qs_l) / qs_l;
        const double evap_exact = 2.0 * echo::phys::pi_num * nr0 * integ * sub_sat / ab_l;
        const double dT_exact = -(echo::phys::Lv / echo::phys::cp) * evap_exact * dt_s;
        const double rel_err = std::abs(dT_model - dT_exact) / std::max(1.0e-12, std::abs(dT_exact));
        // Naive unintegrated formula (using Dv & vtr_m directly) over-evaporated by ~2.53x
        echo::Real d_tmp = 0, vtm_tmp = 0, vtn_tmp = 0;
        echo::microphysics::compute_rain_fallspeed(
            static_cast<echo::Real>(qr0), static_cast<echo::Real>(nr0), static_cast<echo::Real>(rho),
            d_tmp, vtm_tmp, vtn_tmp);
        const double f_naive = 0.78 + 0.31 * std::sqrt(rho * static_cast<double>(vtm_tmp) * dv_m / 1.7e-5);
        const double evap_naive = 2.0 * echo::phys::pi_num * nr0 * dv_m * f_naive * sub_sat / ab_l;
        const double ratio_vs_naive = (evap_exact > 0.0) ? (std::abs(dT_model) / ((echo::phys::Lv / echo::phys::cp) * evap_naive * dt_s)) : 0.0;

        check_law(rel_err < 0.02 && ratio_vs_naive > 0.35 && ratio_vs_naive < 0.45,
                  "Exact rain evaporation integral matches numerical Atlas-Ulbrich PSD integral (<2%) & cuts old 2.53x bias",
                  "dT_model=" + fmt_sci(dT_model) + " K/s, dT_exact=" + fmt_sci(dT_exact) +
                      " K/s, rel_err=" + fmt_fix(rel_err * 100.0, 2) + "%, ratio_vs_old=" + fmt_fix(ratio_vs_naive, 3));
    }

    // (b) HW10 cirrus fallspeed (<0.1 m/s), 3M strict ordering vt_z > vt_m > vt_n >= 0.001, & 0-ULP snow >= 350 um
    {
        const echo::Real rho_cir = echo::Real(0.40);
        const double d_sol_grid[] = {15e-6, 25e-6, 40e-6, 60e-6, 150e-6, 200e-6, 350e-6, 500e-6, 1000e-6};
        bool mono_ok = true;
        bool ord_3m_ok = true;
        bool zero_ulp_350 = true;
        echo::Real vt_prev = echo::Real(0.0);
        echo::Real vt_15 = echo::Real(0.0), vt_40 = echo::Real(0.0);

        const echo::Real rho_fac = echo::microphysics::fast_pow_pos(echo::Real(1.225) / rho_cir, echo::Real(0.54));
        for (double d_sol : d_sol_grid) {
            const double m_i = (echo::phys::pi_num / 6.0) * echo::phys::rho_i * d_sol * d_sol * d_sol;
            const echo::Real qi = echo::Real(2.0e-5);
            const echo::Real ni = static_cast<echo::Real>(static_cast<double>(qi) / m_i);
            const echo::Real zi = echo::microphysics::p3_zi_from_moments(qi, ni, echo::Real(100.0), echo::Real(2.0));
            const auto ip2 = echo::microphysics::compute_p3_ice_props(qi, echo::Real(0.0), echo::Real(0.0), ni, rho_cir);
            const auto ip3 = echo::microphysics::compute_p3_ice_props_3m(qi, echo::Real(0.0), echo::Real(0.0), ni, zi, rho_cir);
            if (!(ip2.vt_mass > vt_prev)) mono_ok = false;
            vt_prev = ip2.vt_mass;
            if (!(ip3.vt_z > ip3.base.vt_mass && ip3.base.vt_mass > ip3.base.vt_num && ip3.base.vt_num >= echo::Real(0.001))) {
                ord_3m_ok = false;
            }
            if (std::abs(d_sol - 15e-6) < 1e-9) vt_15 = ip2.vt_mass;
            if (std::abs(d_sol - 40e-6) < 1e-9) vt_40 = ip2.vt_mass;
            if (d_sol >= 350e-6 - 1e-12) {
                const echo::Real vt_old = echo::Real(11.72) * echo::microphysics::fast_pow_pos(ip2.d_mean, echo::Real(0.41)) * rho_fac;
                const echo::Real vt_hw  = echo::microphysics::p3_vt_snow_hw10(ip2.d_mean, ip2.rho_eff, rho_cir, rho_fac);
                if (vt_hw != vt_old) zero_ulp_350 = false;
            }
        }
        check_law(mono_ok && ord_3m_ok && zero_ulp_350 &&
                      vt_15 > echo::Real(0.005) && vt_15 < echo::Real(0.015) &&
                      vt_40 > echo::Real(0.04) && vt_40 < echo::Real(0.08),
                  "HW10 cirrus fallspeed (<0.1 m/s, monotone), 3M vt_z > vt_m > vt_n >= 0.001, & exact 0-ULP snow >= 350 um",
                  "vt(15um)=" + fmt_fix(vt_15, 4) + ", vt(40um)=" + fmt_fix(vt_40, 4) +
                      " m/s, mono=" + std::to_string(mono_ok) + ", 3M_ord=" + std::to_string(ord_3m_ok) +
                      ", 0ULP_350=" + std::to_string(zero_ulp_350));
    }

    // (c) -20 C-anchored cold-T aggregation & d_sol-gated porosity sublimation taper
    {
        auto run_agg = [](double T_k) {
            SingleCellCol c;
            const double pi_c = 0.75;
            c.pib = static_cast<echo::Real>(pi_c);
            c.thb = static_cast<echo::Real>(T_k / pi_c);
            c.rhob = echo::Real(0.55);
            const double p_pa = static_cast<double>(echo::microphysics::fast_p_from_pi(
                c.pib, static_cast<echo::Real>(echo::phys::p0)));
            const double qs_i = static_cast<double>(echo::microphysics::qsat_from_es(
                echo::microphysics::p3_esat_ice(static_cast<echo::Real>(T_k)), static_cast<echo::Real>(p_pa)));
            c.qv_v = static_cast<echo::Real>(qs_i);  // exact ice saturation -> zero dep/sub, pure aggregation!
            c.qi_v = echo::Real(1.0e-4);
            c.ni_v = echo::Real(2.0e5);
            echo::microphysics::step_p3_column(c, 1, 60.0, true, echo::Real(1.0e8), 1);
            return static_cast<double>(2.0e5 - c.ni_v);
        };
        const double dn_m15 = run_agg(258.15);  // -15 C (above -20 C anchor)
        const double dn_m50 = run_agg(223.15);  // -50 C (30 K below -20 C anchor -> ~11x weaker e_agg)
        // Analytic ratio exp(0.03*35 + 0.08*30) = exp(3.45) = 31.5x vs unanchored exp(1.05) = 2.86x
        const double agg_ratio = dn_m15 / std::max(1.0e-9, dn_m50);

        auto run_sub_ratio = [](double d_sol_m) {
            SingleCellCol c;
            const double T_k = 248.15, pi_c = 0.80, rho = 0.65;
            c.pib = static_cast<echo::Real>(pi_c);
            c.thb = static_cast<echo::Real>(T_k / pi_c);
            c.rhob = static_cast<echo::Real>(rho);
            const double p_pa = static_cast<double>(echo::microphysics::fast_p_from_pi(
                c.pib, static_cast<echo::Real>(echo::phys::p0)));
            const double es_i = static_cast<double>(echo::microphysics::p3_esat_ice(static_cast<echo::Real>(T_k)));
            const double qs_i = static_cast<double>(echo::microphysics::qsat_from_es(
                static_cast<echo::Real>(es_i), static_cast<echo::Real>(p_pa)));
            const double qi0 = 2.0e-5;
            const double m_i = (echo::phys::pi_num / 6.0) * echo::phys::rho_i * d_sol_m * d_sol_m * d_sol_m;
            const double ni0 = qi0 / m_i;
            c.qv_v = static_cast<echo::Real>(0.60 * qs_i);  // RH_i = 60%
            c.qi_v = static_cast<echo::Real>(qi0);
            c.ni_v = static_cast<echo::Real>(ni0);
            echo::microphysics::step_p3_column(c, 1, 1.0, true, echo::Real(1.0e8), 1);
            const double dqi_sub = qi0 - static_cast<double>(c.qi_v);

            // Compare against pure Maxwell (psd_sub == 1.0, ni_sub == ni0)
            const auto ip = echo::microphysics::compute_p3_ice_props(
                static_cast<echo::Real>(qi0), echo::Real(0.0), echo::Real(0.0),
                static_cast<echo::Real>(ni0), static_cast<echo::Real>(rho));
            const double dv_d = 2.11e-5 * std::pow(T_k / echo::phys::T0, 1.94) * (echo::phys::p0 / p_pa);
            const double ka_d = 2.43e-2 * (T_k / echo::phys::T0);
            const double ab_i = (echo::phys::Ls * echo::phys::Ls) / (ka_d * echo::phys::Rv * T_k * T_k) +
                                (echo::phys::Rv * T_k) / (dv_d * es_i);
            const double re_i = rho * static_cast<double>(ip.vt_mass) * static_cast<double>(ip.d_mean) / 1.7e-5;
            const double fv   = 0.78 + 0.31 * std::sqrt(std::max(0.0, re_i));
            const double dqi_maxwell = 2.0 * echo::phys::pi_num * ni0 * static_cast<double>(ip.d_mean) * fv * 0.40 / ab_i;
            return dqi_sub / std::max(1.0e-30, dqi_maxwell);
        };
        const double sub_cirrus = run_sub_ratio(50.0e-6);   // <= 100 um -> pure Maxwell (~1.00)
        const double sub_virga  = run_sub_ratio(400.0e-6);  // >= 250 um -> full 1.80x porosity boost

        // Cold-tropopause nucleation check: 1.10*qs_i still blocked, -70 C with 1e-7 < super_i < 1e-6 nucleates
        SingleCellCol c_rh110, c_trop_nuc;
        c_rh110.pib = echo::Real(0.75); c_rh110.thb = echo::Real(258.15) / c_rh110.pib; c_rh110.rhob = echo::Real(0.7);
        const double p110 = static_cast<double>(echo::microphysics::fast_p_from_pi(c_rh110.pib, static_cast<echo::Real>(echo::phys::p0)));
        const double qs110 = static_cast<double>(echo::microphysics::qsat_from_es(
            echo::microphysics::p3_esat_ice(echo::Real(258.15)), static_cast<echo::Real>(p110)));
        c_rh110.qv_v = static_cast<echo::Real>(1.10 * qs110);
        echo::microphysics::step_p3_column(c_rh110, 1, 60.0, true, echo::Real(1.0e8), 1);

        const double pi_tr = std::pow(20000.0 / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
        c_trop_nuc.pib = static_cast<echo::Real>(pi_tr);
        c_trop_nuc.thb = static_cast<echo::Real>(198.15 / pi_tr);  // -75 C -> qs_i ~ 3.8e-6, super_i(1.20) ~ 7.6e-7 in (1e-7, 1e-6)
        c_trop_nuc.rhob = echo::Real(0.35);
        const double qs_tr = static_cast<double>(echo::microphysics::qsat_from_es(
            echo::microphysics::p3_esat_ice(echo::Real(198.15)), echo::Real(20000.0)));
        c_trop_nuc.qv_v = static_cast<echo::Real>(1.20 * qs_tr);
        echo::microphysics::step_p3_column(c_trop_nuc, 1, 60.0, true, echo::Real(1.0e8), 1);

        check_law(agg_ratio > 12.0 &&
                      std::abs(sub_cirrus - 1.0) < 0.02 && sub_virga > 1.75 &&
                      c_rh110.qi_v == echo::Real(0.0) && c_trop_nuc.qi_v > echo::Real(1.0e-8),
                  "-20 C agg anchor, d_sol porosity taper (1.0x cirrus vs >=1.75x snow virga), & 1.15*qs_i + 1e-7 cold-trop gate",
                  "agg_ratio(-15/-50)=" + fmt_fix(agg_ratio, 1) + "x, sub(50/400um)=(" +
                      fmt_fix(sub_cirrus, 3) + "/" + fmt_fix(sub_virga, 3) + "), qi(1.10)=" +
                      fmt_sci(c_rh110.qi_v) + ", qi(-75C,1.20)=" + fmt_sci(c_trop_nuc.qi_v));
    }
}

void test_rad_da4_cold_snow_parity_and_subcloud_clearing() {
    std::cout << "\n[Test 9] RAD-DA4 3M Cold-Snow Parity & Warm Sub-Cloud False-Rain Clearing\n";

    // 9A. Confirm 3M diagnostic cold-anvil attenuation exp(0.15 * dT_anvil) remains intact in p3_column.hpp
    {
        const echo::Real rho = echo::Real(0.75);
        const echo::Real qi  = echo::Real(2.0e-4);
        const echo::Real ni  = echo::Real(echo::radar_p3::diagnose_p3_ni(2.0e-4, 0.75, 0.0));
        const echo::Real zi  = echo::Real(echo::radar_p3::diagnose_p3_zi(2.0e-4, 0.0, 0.0, static_cast<double>(ni), 0.0));
        const double ze_m10 = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
            rho, qi, echo::Real(0.0), echo::Real(0.0), ni, zi, echo::Real(263.15), echo::Real(0.0));
        const double ze_m23 = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
            rho, qi, echo::Real(0.0), echo::Real(0.0), ni, zi, echo::Real(250.0), echo::Real(0.0));
        const double ratio_anvil = ze_m23 / std::max(1.0e-12, ze_m10);
        const double exp_ratio = std::exp(0.15 * (250.0 - 263.15));
        check_law(std::abs(ratio_anvil - exp_ratio) < 1.0e-5,
                  "p3_column.hpp retains exp(0.15 * dT_anvil) 3M cold-anvil reflectivity attenuation",
                  "ze(-23C)/ze(-10C)=" + fmt_fix(ratio_anvil, 4) + " (exp " + fmt_fix(exp_ratio, 4) + ")");
    }

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    // 9B. RAD-DA4 3M cold-snow parity (T < -10 C stays <= 1.25x direct inversion, preserving warm/rimed cores)
    //     & warm sub-cloud false-rain clearing (z_agl >= 800 m attenuates qc & caps qv<=0.92*qsat, PBL untouched)
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 8; gcfg.ny = 6; gcfg.nz = 16; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_from_profile(
            grid,
            [](double z) { return 288.0 + 0.0032 * z; },
            [](double z) { return 0.008 * std::exp(-z / 3000.0); },
            echo::phys::p0);

        auto h_zs = grid.host_z_s();
        auto h_tb = ref.host_theta_bar();
        auto h_pb = ref.host_pi_bar();
        auto h_rb = ref.host_rho_bar();
        const int ng = gcfg.ng;

        int k_pbl = 0, k_warm = 2, k_rimed = 6, k_cold = 10;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double z = static_cast<double>(h_zs(k, ng, ng));
            const double T = static_cast<double>(h_tb(k, ng, ng) * h_pb(k, ng, ng));
            if (z < 650.0 && T >= 274.0) k_pbl = k;
            if (z >= 1000.0 && z <= 2200.0 && T >= 270.0) k_warm = k;
            if (T >= 264.0 && T <= 269.0) k_rimed = k;
            if (T >= 246.0 && T <= 253.0) k_cold = k;
        }

        const std::string nc_path = "/tmp/echo_test_rad_da4_subcloud.nc";
        {
            int ncid = -1, dz, dy, dx, vz, vla, vlo, vdbz, vbt;
            nc_create(nc_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "z", gcfg.nz, &dz);
            nc_def_dim(ncid, "y", gcfg.ny, &dy);
            nc_def_dim(ncid, "x", gcfg.nx, &dx);
            int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
            nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
            nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
            nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vbt);
            nc_enddef(ncid);

            std::vector<float> zv(gcfg.nz), la(gcfg.ny * gcfg.nx), lo(gcfg.ny * gcfg.nx);
            std::vector<float> bt(gcfg.ny * gcfg.nx, 286.0f);
            std::vector<float> db(gcfg.nz * gcfg.ny * gcfg.nx, -9999.0f);
            for (int k = 0; k < gcfg.nz; ++k) zv[k] = static_cast<float>(h_zs(k, ng, ng));
            auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lat);
            auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lon);
            for (int j = 0; j < gcfg.ny; ++j)
                for (int i = 0; i < gcfg.nx; ++i) {
                    la[j * gcfg.nx + i] = static_cast<float>(h_lat(ng + j, ng + i));
                    lo[j * gcfg.nx + i] = static_cast<float>(h_lon(ng + j, ng + i));
                }
            db[(k_cold * gcfg.ny + 2) * gcfg.nx + 2] = 25.0f;
            db[(k_rimed * gcfg.ny + 2) * gcfg.nx + 3] = 52.0f;
            for (int k = 0; k < gcfg.nz; ++k) db[(k * gcfg.ny + 2) * gcfg.nx + 4] = -99.0f;
            bt[2 * gcfg.nx + 4] = 220.0f;

            nc_put_var_float(ncid, vz, zv.data());
            nc_put_var_float(ncid, vla, la.data());
            nc_put_var_float(ncid, vlo, lo.data());
            nc_put_var_float(ncid, vdbz, db.data());
            nc_put_var_float(ncid, vbt, bt.data());
            nc_close(ncid);
        }

        echo::State st(gcfg);
        st.enable_p3_2cat_storage();
        st.allocate_p3_3mom();
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(286.0f, 286.0f);
        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
        auto qsat_at = [&](int k) {
            const double pk = static_cast<double>(h_pb(k, ng + 2, ng + 4));
            const double Tk = static_cast<double>(h_tb(k, ng + 2, ng + 4)) * pk;
            const double tc = Tk - 273.15;
            const double p_pa = echo::phys::p0 * std::pow(pk, cp_rd);
            const double es = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
            return double(echo::phys::eps_v) * es / std::max(100.0, p_pa - es);
        };
        const double qs_pbl  = qsat_at(k_pbl);
        const double qs_warm = qsat_at(k_warm);
        {
            auto h_qr = Kokkos::create_mirror_view(st.qr);
            auto h_nr = Kokkos::create_mirror_view(st.nr);
            auto h_qc = Kokkos::create_mirror_view(st.qc);
            auto h_nc = Kokkos::create_mirror_view(st.nc);
            auto h_qv = Kokkos::create_mirror_view(st.qv);
            for (int kk : {k_pbl, k_warm}) {
                h_qr(0, kk, ng + 2, ng + 4) = echo::StorageReal(2.5e-4f);
                h_nr(0, kk, ng + 2, ng + 4) = echo::StorageReal(1.0e3f);
                h_qc(0, kk, ng + 2, ng + 4) = echo::StorageReal(4.0e-4f);
                h_nc(0, kk, ng + 2, ng + 4) = echo::StorageReal(1.0e8f);
            }
            h_qv(0, k_pbl,  ng + 2, ng + 4) = static_cast<echo::Real>(0.99 * qs_pbl);
            h_qv(0, k_warm, ng + 2, ng + 4) = static_cast<echo::Real>(0.99 * qs_warm);
            Kokkos::deep_copy(st.qr, h_qr); Kokkos::deep_copy(st.nr, h_nr);
            Kokkos::deep_copy(st.qc, h_qc); Kokkos::deep_copy(st.nc, h_nc);
            Kokkos::deep_copy(st.qv, h_qv);
        }

        // Prepare identical state clone for direct apply_gridded_radar_da verification (Test 9C)
        echo::State st_grid(gcfg);
        st_grid.enable_p3_2cat_storage();
        st_grid.allocate_p3_3mom();
        st_grid.init_moisture_from_ref(ref);
        st_grid.sfc.init_defaults(286.0f, 286.0f);
        Kokkos::deep_copy(st_grid.qr, st.qr); Kokkos::deep_copy(st_grid.nr, st.nr);
        Kokkos::deep_copy(st_grid.qc, st.qc); Kokkos::deep_copy(st_grid.nc, st.nc);
        Kokkos::deep_copy(st_grid.qv, st.qv);

        echo::io::FusedRadarConfig rcfg{};
        rcfg.nudge_weight = 1.0;
        rcfg.clear_air_z_min_m = 800.0;
        const bool ok_rad = echo::io::apply_fused_radar_nudging(nc_path, grid, ref, rcfg, st);

        echo::io::GriddedDAConfig gda_cfg{};
        gda_cfg.p3_nudge_weight = 1.0;
        gda_cfg.clear_air_z_min_m = 800.0;
        const bool ok_gda = echo::io::apply_gridded_radar_da(nc_path, grid, ref, gda_cfg, st_grid);
        std::remove(nc_path.c_str());

        auto h_qi_o  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
        auto h_qi2_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto h_qr_o  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
        auto h_qc_o  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
        auto h_qv_o  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);

        const double rho_c = static_cast<double>(h_rb(k_cold, ng + 2, ng + 2));
        const double T_c   = static_cast<double>(h_tb(k_cold, ng + 2, ng + 2) * h_pb(k_cold, ng + 2, ng + 2));
        double qi_2m = 0.0, ni_2m = 0.0;
        echo::radar_p3::invert_dbz_to_p3_ice(25.0, rho_c, 0.0, qi_2m, ni_2m, 300.0, T_c, 0.0);
        const double qi_cold_out = static_cast<double>(static_cast<float>(h_qi_o(0, k_cold, ng + 2, ng + 2)));
        const double qi_ratio = qi_cold_out / std::max(1.0e-10, qi_2m);
        const double qi2_rimed = static_cast<double>(static_cast<float>(h_qi2_o(0, k_rimed, ng + 2, ng + 3)));

        const double qr_w_out = static_cast<double>(static_cast<float>(h_qr_o(0, k_warm, ng + 2, ng + 4)));
        const double qc_w_out = static_cast<double>(static_cast<float>(h_qc_o(0, k_warm, ng + 2, ng + 4)));
        const double rh_w_out = static_cast<double>(h_qv_o(0, k_warm, ng + 2, ng + 4)) / qs_warm;
        const double qr_p_out = static_cast<double>(static_cast<float>(h_qr_o(0, k_pbl,  ng + 2, ng + 4)));
        const double qc_p_out = static_cast<double>(static_cast<float>(h_qc_o(0, k_pbl,  ng + 2, ng + 4)));
        const double rh_p_out = static_cast<double>(h_qv_o(0, k_pbl,  ng + 2, ng + 4)) / qs_pbl;

        check_law(ok_rad && qi_cold_out > 0.8 * qi_2m && qi_ratio <= 1.26 && qi2_rimed > 5.0e-4,
                  "RAD-DA4 3M cold-snow parity caps T<-10C mass <=1.25x while preserving warm/rimed cores",
                  "T_c=" + fmt_fix(T_c, 1) + "K, qi_3m/qi_2m=" + fmt_fix(qi_ratio, 3) +
                      ", qi2_rimed=" + fmt_fix(qi2_rimed * 1000.0, 2) + " g/kg");
        check_law(qr_w_out == 0.0 && qc_w_out < 2.0e-4 && qc_w_out > 1.0e-4 && rh_w_out <= 0.925 &&
                      qr_p_out == 0.0 && qc_p_out > 3.5e-4 && rh_p_out > 0.98,
                  "Warm sub-cloud false-rain clearing attenuates qc & caps qv<=0.92*qsat for z>=800m while leaving PBL untouched",
                  "z>=800m(qc=" + fmt_fix(qc_w_out * 1e4, 2) + "e-4,RH=" + fmt_fix(rh_w_out, 3) +
                      ") vs PBL(qc=" + fmt_fix(qc_p_out * 1e4, 2) + "e-4,RH=" + fmt_fix(rh_p_out, 3) + ")");

        // 9C. Direct apply_gridded_radar_da verification (RAD-DA4 cold-snow parity + warm sub-cloud clearing)
        auto h_g_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_grid.qi);
        auto h_g_qi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_grid.qi2);
        auto h_g_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_grid.qr);
        auto h_g_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_grid.qc);
        auto h_g_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_grid.qv);
        const double g_qi_ratio = static_cast<double>(static_cast<float>(h_g_qi(0, k_cold, ng + 2, ng + 2))) /
                                  std::max(1.0e-10, qi_2m);
        const double g_qi2_rim  = static_cast<double>(static_cast<float>(h_g_qi2(0, k_rimed, ng + 2, ng + 3)));
        const double g_qr_w     = static_cast<double>(static_cast<float>(h_g_qr(0, k_warm, ng + 2, ng + 4)));
        const double g_qc_w     = static_cast<double>(static_cast<float>(h_g_qc(0, k_warm, ng + 2, ng + 4)));
        const double g_rh_w     = static_cast<double>(h_g_qv(0, k_warm, ng + 2, ng + 4)) / qs_warm;
        const double g_qc_p     = static_cast<double>(static_cast<float>(h_g_qc(0, k_pbl,  ng + 2, ng + 4)));
        const double g_rh_p     = static_cast<double>(h_g_qv(0, k_pbl,  ng + 2, ng + 4)) / qs_pbl;
        check_law(ok_gda && g_qi_ratio > 0.8 && g_qi_ratio <= 1.26 && g_qi2_rim > 5.0e-4 &&
                      g_qr_w == 0.0 && g_qc_w < 2.0e-4 && g_qc_w > 1.0e-4 && g_rh_w <= 0.925 &&
                      g_qc_p > 3.5e-4 && g_rh_p > 0.98,
                  "apply_gridded_radar_da matches RAD-DA4 3M cold-snow parity & warm sub-cloud false-rain clearing",
                  "qi_3m/qi_2m=" + fmt_fix(g_qi_ratio, 3) + ", z>=800m(qc=" + fmt_fix(g_qc_w * 1e4, 2) +
                      "e-4,RH=" + fmt_fix(g_rh_w, 3) + ") vs PBL(RH=" + fmt_fix(g_rh_p, 3) + ")");
    }
#endif
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::cout << "=== ECHO Layer-2 Microphysics, Radar DA & Diagnostics Laws ===\n";
        test_atten_cloud_cell_3m_invariants();
        test_three_way_rime_boost_parity();
        test_radar_roundtrip_and_linear_z_blend();
        test_diagnostics_frzr_gust_slr();
        test_v540_p3_3m_snow_cap_and_aggregation();
        test_v542_exact_dry_density_pwat();
        test_v543_p3_rain_breakup_and_ze_cap();
        test_p3_rain_evap_integral_and_cirrus_physics();
        test_rad_da4_cold_snow_parity_and_subcloud_clearing();
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== Summary: " << g_pass << " PASS, " << g_fail << " FAIL ("
              << fmt_fix(elapsed_s, 3) << " s) ===\n";
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
