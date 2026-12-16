#include "core/grid.hpp"
#include "core/map_projection.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "ensemble/letkf.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/smagorinsky.hpp"

#include <Kokkos_Core.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "  [PASS] " << msg << "\n";
        ++g_pass;
    } else {
        std::cerr << "  [FAIL] " << msg << "\n";
        ++g_fail;
    }
}

// ============================================================================
// 1. Conservative Delta-Eddington SW Radiation (R + T == 1 for omega0 == 1)
// ============================================================================
void test_sw_delta_eddington() {
    std::cout << "\n[Test 1] SW Delta-Eddington Conservative Scattering\n";
    const double taus[] = {0.1, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0};
    const double mus[]  = {0.2, 0.5, 0.85, 1.0};
    const double gs[]   = {0.0, 0.85};

    double max_err = 0.0;
    bool bounds_ok = true;
    for (double tau : taus) {
        for (double mu0 : mus) {
            for (double g : gs) {
                double r = 0.0, t = 0.0;
                echo::radiation::delta_eddington_rt(tau, 1.0, g, mu0, r, t);
                double err = std::abs((r + t) - 1.0);
                max_err = std::max(max_err, err);
                if (r < 0.0 || r > 1.0 || t < 0.0 || t > 1.0) bounds_ok = false;
            }
        }
    }
    std::cout << "  Conservative (omega0=1) max |R + T - 1| = " << std::scientific << max_err
              << std::fixed << "\n";
    check(max_err < 1.0e-6 && bounds_ok,
          "Delta-Eddington guarantees R + T == 1 (<1e-6) for omega0=1 across tau in [0.1, 20]");

    // Verify non-conservative absorption (omega0 = 0.99) has physical 0 < 1 - R - T < 1
    double r_abs = 0.0, t_abs = 0.0;
    echo::radiation::delta_eddington_rt(10.0, 0.99, 0.85, 0.7, r_abs, t_abs);
    double abs_frac = 1.0 - r_abs - t_abs;
    std::cout << "  Cloud absorption (tau=10, w0=0.99, g=0.85, mu0=0.7): R=" << r_abs
              << ", T=" << t_abs << ", A=" << abs_frac << "\n";
    check(abs_frac > 0.01 && abs_frac < 0.25 && r_abs > 0.3 && t_abs > 0.3,
          "Delta-Eddington absorbing cloud produces realistic reflectance, transmittance, and absorption");
}

// ============================================================================
// 2. MYNN-Consistent Neutral Log-Layer PBL & Nonlocal CBL (theta + qv) + Implicit Drag
// ============================================================================
struct StandalonePBLCol {
    int nz;
    std::vector<echo::Real> zs, zw, dzs, dzw;
    std::vector<echo::Real> thb, pib, rhob, u, v, pip_v;
    std::vector<echo::Real> thp_v, qv_v, qc_v, nc_v, tke_v, km_v, kh_v;
    echo::Real hfx_v = 0.0f, lhfx_v = 0.0f, ustar_v = 0.4f, pblh_v = 500.0f;

    echo::Real z_sfc() const { return zw[0]; }
    echo::Real z_s(int k) const { return zs[k]; }
    echo::Real z_w(int k) const { return zw[k]; }
    echo::Real dz_s(int k) const { return dzs[k]; }
    echo::Real dz_w(int k) const { return dzw[k]; }
    echo::Real th_bar(int k) const { return thb[k]; }
    echo::Real pi_bar(int k) const { return pib[k]; }
    echo::Real rho_bar(int k) const { return rhob[k]; }
    echo::Real u_col(int k) const { return u[k]; }
    echo::Real v_col(int k) const { return v[k]; }
    echo::Real pip(int k) const { return pip_v[k]; }
    echo::Real& thp(int k) { return thp_v[k]; }
    echo::Real& qv(int k) { return qv_v[k]; }
    echo::Real& qc(int k) { return qc_v[k]; }
    echo::Real& nc(int k) { return nc_v[k]; }
    echo::Real& tke(int k) { return tke_v[k]; }
    echo::Real& km(int k) { return km_v[k]; }
    echo::Real& kh(int k) { return kh_v[k]; }
    echo::Real hfx() const { return hfx_v; }
    echo::Real lhfx() const { return lhfx_v; }
    echo::Real ustar() const { return ustar_v; }
    echo::Real& pblh() { return pblh_v; }
};

struct StandaloneMomCol {
    const std::vector<echo::Real>& rhob;
    const std::vector<echo::Real>& km_v;
    const std::vector<echo::Real>& dzs;
    const std::vector<echo::Real>& dzw;
    std::vector<echo::Real>& u;

    echo::SolverReal rho(int k) const { return static_cast<echo::SolverReal>(rhob[k]); }
    echo::SolverReal km(int k) const { return static_cast<echo::SolverReal>(km_v[k]); }
    echo::SolverReal dz_s(int k) const { return static_cast<echo::SolverReal>(dzs[k]); }
    echo::SolverReal dz_w(int k) const { return static_cast<echo::SolverReal>(dzw[k]); }
    echo::Real& vel(int k) { return u[k]; }
};

void test_pbl_mynn_and_cbl() {
    std::cout << "\n[Test 2] MYNN Neutral Log-Layer TKE, Nonlocal CBL (theta + qv), & Implicit Surface Drag\n";

    // 2A. Neutral log-layer equilibrium: e / u_*^2 in [2.5, 4.5]
    const int nz = 40;
    const double dz = 30.0;
    const double ustar = 0.45;
    const double z0 = 0.1;

    StandalonePBLCol col;
    col.nz = nz;
    col.zw.resize(nz + 1);
    col.zs.resize(nz);
    col.dzs.assign(nz, static_cast<echo::Real>(dz));
    col.dzw.assign(nz + 1, static_cast<echo::Real>(dz));
    for (int k = 0; k <= nz; ++k) col.zw[k] = static_cast<echo::Real>(k * dz);
    for (int k = 0; k < nz; ++k) col.zs[k] = static_cast<echo::Real>((k + 0.5) * dz);

    col.thb.assign(nz, 290.0f);
    col.pib.assign(nz, 1.0f);
    col.rhob.assign(nz, 1.2f);
    col.u.resize(nz);
    col.v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.thp_v.assign(nz, 0.0f);
    col.qv_v.assign(nz, 0.0f);
    col.qc_v.assign(nz, 0.0f);
    col.nc_v.assign(nz, 0.0f);
    col.tke_v.assign(nz, 0.2f);
    col.km_v.assign(nz, 1.0f);
    col.kh_v.assign(nz, 1.0f);
    col.hfx_v = 0.0f;
    col.lhfx_v = 0.0f;
    col.ustar_v = static_cast<echo::Real>(ustar);

    for (int k = 0; k < nz; ++k) {
        col.u[k] = static_cast<echo::Real>((ustar / 0.4) * std::log(col.zs[k] / z0));
    }

    for (int s = 0; s < 300; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column(col, nz, 10.0, 2000.0f, false, true);
    }
    double e_over_us2 = static_cast<double>(col.tke_v[0]) / (ustar * ustar);
    double e1_over_us2 = static_cast<double>(col.tke_v[1]) / (ustar * ustar);
    std::cout << std::fixed << std::setprecision(3)
              << "  Neutral log-layer equilibrium: e(0)/u*^2 = " << e_over_us2
              << ", e(1)/u*^2 = " << e1_over_us2 << "\n";
    check(e_over_us2 >= 2.5 && e_over_us2 <= 4.5 && e1_over_us2 >= 2.5 && e1_over_us2 <= 4.5,
          "Neutral log-layer TKE equilibrium satisfies e / u_*^2 in [2.5, 4.5]");

    // 2B. Convective CBL nonlocal mixing of BOTH theta' and qv
    StandalonePBLCol cbl = col;
    for (int k = 0; k < nz; ++k) {
        double z = cbl.zs[k];
        // Weakly stable below 900 m, capping inversion above; uniform initial qv so upward moisture
        // transport into mid/upper CBL is strictly isolated from dry-air entrainment!
        cbl.thb[k] = static_cast<echo::Real>((z < 900.0) ? (290.0 + 0.001 * z) : (290.9 + 0.012 * (z - 900.0)));
        cbl.thp_v[k] = 0.0f;
        cbl.qv_v[k] = 0.008f;
        cbl.u[k] = 5.0f;
        cbl.tke_v[k] = 0.1f;
    }
    cbl.hfx_v = 280.0f;
    cbl.lhfx_v = 200.0f;
    cbl.ustar_v = 0.35f;

    double qv_mid_0 = cbl.qv_v[10];  // z = 315 m
    double qv_up_0  = cbl.qv_v[20];  // z = 615 m
    double th_mid_0 = cbl.thp_v[10];
    double water_0 = 0.0;
    for (int k = 0; k < nz; ++k) water_0 += cbl.rhob[k] * cbl.dzs[k] * cbl.qv_v[k];

    const double dt_cbl = 20.0;
    const int nsteps_cbl = 40;
    for (int s = 0; s < nsteps_cbl; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column(cbl, nz, dt_cbl, 2000.0f, true, true);
    }
    double water_1 = 0.0;
    for (int k = 0; k < nz; ++k) water_1 += cbl.rhob[k] * cbl.dzs[k] * cbl.qv_v[k];
    double expected_dw = (cbl.lhfx_v / echo::phys::Lv) * dt_cbl * nsteps_cbl;
    double qv_cons_err = std::abs((water_1 - water_0) - expected_dw) / std::max(1.0e-6, water_0);

    std::cout << "  CBL mid/upper (z=315/615 m): d(theta') = " << (cbl.thp_v[10] - th_mid_0)
              << " K, d(qv_315) = " << (cbl.qv_v[10] - qv_mid_0) * 1000.0
              << " g/kg, d(qv_615) = " << (cbl.qv_v[20] - qv_up_0) * 1000.0
              << " g/kg, pblh = " << cbl.pblh_v << " m, qv_cons_err = " << std::scientific << qv_cons_err
              << std::fixed << "\n";
    check((cbl.thp_v[10] - th_mid_0) > 0.15 && (cbl.qv_v[10] - qv_mid_0) > 2.0e-5 &&
              (cbl.qv_v[20] - qv_up_0) > 1.0e-5 && qv_cons_err < 1.0e-4,
          "Nonlocal CBL mixes BOTH theta' and qv upward through the CBL with exact water conservation");

    // 2C. Implicit surface momentum drag: zero oscillation even for extreme dt / dz0!
    std::vector<echo::Real> u_drag(nz, 15.0f);
    std::vector<echo::Real> dz_thin(nz, 10.0f);
    std::vector<echo::Real> dzw_thin(nz + 1, 10.0f);
    std::vector<echo::Real> km_low(nz, 1.0f);
    StandaloneMomCol mcol{col.rhob, km_low, dz_thin, dzw_thin, u_drag};

    bool monotonic_no_flip = true;
    echo::Real prev_u0 = u_drag[0];
    for (int s = 0; s < 10; ++s) {
        // Explicit drag would have dt * cd * |u| / dz0 = 60 * 0.05 * 15 / 10 = 4.5 >> 1 -> wild sign flip!
        echo::SolverReal rho0 = mcol.rho(0);
        echo::SolverReal cd = 0.05;
        echo::SolverReal sfc_tau = -rho0 * cd * std::abs(u_drag[0]) * u_drag[0];
        echo::turbulence::step_pbl_momentum_column(mcol, nz, 60.0, sfc_tau);
        if (u_drag[0] <= 0.0f || u_drag[0] > prev_u0) monotonic_no_flip = false;
        prev_u0 = u_drag[0];
    }
    check(monotonic_no_flip,
          "Implicit surface momentum drag decays smoothly with zero oscillation on thin dz0=10 m, dt=60 s");
}

// ============================================================================
// 3. P3 Rain Evaporation with Trace qc & Multi-Level Empty-Cell Sedimentation
// ============================================================================
struct StandaloneP3Col {
    int nz;
    std::vector<echo::Real> thp_v, pip_v, w_v;
    std::vector<echo::Real> qv_v, qc_v, nc_v, qr_v, nr_v;
    std::vector<echo::Real> qi_v, qir_v, bir_v, ni_v;
    std::vector<echo::Real> thb, pib, rhob, dzs;
    echo::Real pr_rain = 0.0f, pr_ice = 0.0f;

    echo::Real& thp(int k) { return thp_v[k]; }
    echo::Real  pip(int k) const { return pip_v[k]; }
    echo::Real  w_half(int k) const { return w_v[k]; }
    echo::Real& qv(int k) { return qv_v[k]; }
    echo::Real& qc(int k) { return qc_v[k]; }
    echo::Real& nc(int k) { return nc_v[k]; }
    echo::Real& qr(int k) { return qr_v[k]; }
    echo::Real& nr(int k) { return nr_v[k]; }
    echo::Real& qi(int k) { return qi_v[k]; }
    echo::Real& qir(int k) { return qir_v[k]; }
    echo::Real& bir(int k) { return bir_v[k]; }
    echo::Real& ni(int k) { return ni_v[k]; }
    echo::Real  th_bar(int k) const { return thb[k]; }
    echo::Real  pi_bar(int k) const { return pib[k]; }
    echo::Real  rho_bar(int k) const { return rhob[k]; }
    echo::Real  dz_s(int k) const { return dzs[k]; }
    echo::Real  land_frac() const { return 1.0f; }
    void add_precip_rain(echo::Real dmm) { pr_rain += dmm; }
    void add_precip_ice(echo::Real dmm) { pr_ice += dmm; }
};

void test_p3_cold_pool_and_sedimentation() {
    std::cout << "\n[Test 3] P3 Cold-Pool Rain Evaporation (with trace qc) & Empty-Cell Sedimentation\n";

    // 3A. Subsaturated air (RH ~ 55%) with rain qr=1e-3 AND trace qc=1e-8
    const int nz = 12;
    StandaloneP3Col col;
    col.nz = nz;
    col.thp_v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.w_v.assign(nz + 1, 0.0f);
    col.qv_v.assign(nz, 0.006f);  // T=295 K, p=1e5 Pa -> qs ~ 0.0167 -> RH ~ 36%
    col.qc_v.assign(nz, 0.0f);
    col.nc_v.assign(nz, 0.0f);
    col.qr_v.assign(nz, 0.0f);
    col.nr_v.assign(nz, 0.0f);
    col.qi_v.assign(nz, 0.0f);
    col.qir_v.assign(nz, 0.0f);
    col.bir_v.assign(nz, 0.0f);
    col.ni_v.assign(nz, 0.0f);
    col.thb.assign(nz, 295.0f);
    col.pib.assign(nz, 1.0f);
    col.rhob.assign(nz, 1.15f);
    col.dzs.assign(nz, 250.0f);

    col.qr_v[2] = 0.002f;
    col.nr_v[2] = 5.0e4f;
    col.qc_v[2] = 1.0e-8f;  // Trace cloud water that previously blocked Phase 1C!
    col.nc_v[2] = 1.0e6f;

    echo::microphysics::step_p3_column(col, nz, 10.0, false, 1.0e8f, 1);
    std::cout << std::fixed << std::setprecision(4)
              << "  Trace qc=1e-8 rain evap: d(theta') = " << col.thp_v[2]
              << " K, qv_new = " << col.qv_v[2] << " kg/kg\n";
    check(col.thp_v[2] < -0.02f && col.qv_v[2] > 0.00601f,
          "P3 rain evaporation cools subsaturated air even when trace qc = 1e-8 is present");

    // 3B. Empty-cell multi-level sedimentation (v_t * dt / dz > 1) with exact water conservation
    StandaloneP3Col sed;
    sed.nz = nz;
    sed.thp_v.assign(nz, 0.0f);
    sed.pip_v.assign(nz, 0.0f);
    sed.w_v.assign(nz + 1, 0.0f);
    // Saturated vapor so rain neither evaporates nor condenses -> pure sedimentation test
    echo::Real qs_sat = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(290.0f), 100000.0f);
    sed.qv_v.assign(nz, qs_sat);
    sed.qc_v.assign(nz, 0.0f);
    sed.nc_v.assign(nz, 0.0f);
    sed.qr_v.assign(nz, 0.0f);
    sed.nr_v.assign(nz, 0.0f);
    sed.qi_v.assign(nz, 0.0f);
    sed.qir_v.assign(nz, 0.0f);
    sed.bir_v.assign(nz, 0.0f);
    sed.ni_v.assign(nz, 0.0f);
    sed.thb.assign(nz, 290.0f);
    sed.pib.assign(nz, 1.0f);
    sed.rhob.assign(nz, 1.15f);
    sed.dzs.assign(nz, 25.0f);  // Thin 25 m cells -> heavy rain vt ~ 7 m/s, dt=10 s -> CFL ~ 2.8 > 1!

    sed.qr_v[8] = 0.003f;
    sed.nr_v[8] = 1.0e4f;  // Large drops -> fast fallspeed ~7-8 m/s

    double water0 = 0.0;
    for (int k = 0; k < nz; ++k) water0 += sed.rhob[k] * sed.dzs[k] * (sed.qv_v[k] + sed.qc_v[k] + sed.qr_v[k]);

    echo::microphysics::step_p3_column(sed, nz, 10.0, false, 1.0e8f, 1);

    double water1 = sed.pr_rain;
    for (int k = 0; k < nz; ++k) water1 += sed.rhob[k] * sed.dzs[k] * (sed.qv_v[k] + sed.qc_v[k] + sed.qr_v[k]);
    double rel_cons = std::abs(water1 - water0) / std::max(1.0e-12, water0);

    std::cout << std::scientific << std::setprecision(3)
              << "  Empty-cell sedimentation (1 step, CFL>2): qr[8]=" << sed.qr_v[8]
              << ", qr[7]=" << sed.qr_v[7] << ", qr[6]=" << sed.qr_v[6]
              << ", qr[5]=" << sed.qr_v[5] << ", cons_err=" << rel_cons << std::fixed << "\n";
    check(sed.qr_v[6] > 1.0e-4f && sed.qr_v[5] > 1.0e-5f && rel_cons < 1.0e-5,
          "Empty-cell sedimentation passes rain cleanly through >1 level/step with exact water conservation");

    // 3C. Exponential-PSD rain fallspeed check (vt_m > vt_n >= 0) & Cooper 1.08*qs_i threshold
    echo::Real d_r = 0.0f, vtm = 0.0f, vtn = 0.0f;
    echo::microphysics::compute_rain_fallspeed(0.002f, 2.0e4f, 1.2f, d_r, vtm, vtn);
    check(vtm > 4.0f && vtm < 10.0f && vtn >= 0.0f && vtn < vtm,
          "Exponential-PSD analytical rain fallspeed produces physical vt_m > vt_n >= 0");

    StandaloneP3Col ice_c = col;
    ice_c.thb.assign(nz, 255.0f);
    ice_c.thp_v.assign(nz, 0.0f);
    ice_c.qc_v.assign(nz, 0.0f);
    ice_c.qr_v.assign(nz, 0.0f);
    ice_c.qi_v.assign(nz, 0.0f);
    ice_c.ni_v.assign(nz, 0.0f);
    echo::Real qs_i_255 = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(255.0f), 100000.0f);
    ice_c.qv_v.assign(nz, 0.5f * qs_i_255);
    ice_c.qv_v[4] = 1.02f * qs_i_255;  // Below 1.08*qs_i threshold -> must NOT nucleate
    ice_c.qv_v[6] = 1.12f * qs_i_255;  // Above 1.08*qs_i threshold -> MUST nucleate
    echo::microphysics::step_p3_column(ice_c, nz, 10.0, true, 1.0e8f, 1);
    check(ice_c.qi_v[4] == 0.0f && ice_c.qi_v[6] > 0.0f,
          "Cooper ice nucleation respects 1.08*qs_i supersaturation threshold when qc=0");
}

// ============================================================================
// 4. LCC Earth<->Grid Wind Rotation Round-Trip & Speed Preservation
// ============================================================================
void test_lcc_wind_rotation() {
    std::cout << "\n[Test 4] LCC Earth<->Grid Wind Rotation Invariants\n";
    echo::LambertConformalProjection proj(46.0, -96.0, 25.0, 62.0);

    const double lons[] = {-130.0, -110.0, -96.0, -79.5, -60.0};
    double max_rt_err = 0.0;
    double max_spd_err = 0.0;
    for (double lon : lons) {
        double ue = 17.35, vn = -9.42;
        double ug = 0.0, vg = 0.0;
        double ue2 = 0.0, vn2 = 0.0;
        proj.earth_to_grid_wind(ue, vn, lon, ug, vg);
        proj.grid_to_earth_wind(ug, vg, lon, ue2, vn2);

        double spd_e = std::hypot(ue, vn);
        double spd_g = std::hypot(ug, vg);
        max_rt_err  = std::max(max_rt_err, std::max(std::abs(ue2 - ue), std::abs(vn2 - vn)));
        max_spd_err = std::max(max_spd_err, std::abs(spd_g - spd_e));
    }
    std::cout << std::scientific << std::setprecision(3)
              << "  LCC wind rotation max round-trip err = " << max_rt_err
              << ", max |u| err = " << max_spd_err << std::fixed << "\n";
    check(max_rt_err < 1.0e-12 && max_spd_err < 1.0e-12,
          "LCC earth_to_grid_wind / grid_to_earth_wind round-trip < 1e-12 and preserves |u|");
}

// ============================================================================
// 5. Controlled-dz_min Vertical Stretching on z_top = 32 km, nz = 60
// ============================================================================
void test_vertical_stretching() {
    std::cout << "\n[Test 5] Controlled-dz_min Vertical Stretching\n";
    echo::GridConfig cfg;
    cfg.nx = 8;
    cfg.ny = 1;
    cfg.nz = 60;
    cfg.dx = 6000.0;
    cfg.dy = 6000.0;
    cfg.z_top = 32000.0;
    cfg.dz_stretch = 2.2;

    echo::Grid grid(cfg);
    auto h_dzs = grid.host_dz_s();
    auto h_zw  = grid.host_z_w();

    double dz0 = static_cast<double>(h_dzs(0, cfg.ng, cfg.ng));
    bool monotonic = true;
    for (int k = 0; k < cfg.nz; ++k) {
        if (h_zw(k + 1, cfg.ng, cfg.ng) <= h_zw(k, cfg.ng, cfg.ng)) monotonic = false;
    }
    std::cout << std::fixed << std::setprecision(2)
              << "  32 km / 60-level stretched grid: dz_s(0) = " << dz0
              << " m, z_top = " << h_zw(cfg.nz, cfg.ng, cfg.ng) << " m\n";
    check(dz0 >= 25.0 && dz0 <= 60.0 && monotonic,
          "Controlled stretching guarantees dz_s(0) >= 25 m on z_top=32 km, nz=60");

    // Uniform grid (dz_stretch = 1.0) untouched
    cfg.dz_stretch = 1.0;
    echo::Grid grid_u(cfg);
    auto h_dzu = grid_u.host_dz_s();
    double dz_u0 = static_cast<double>(h_dzu(0, cfg.ng, cfg.ng));
    check(std::abs(dz_u0 - (32000.0 / 60.0)) < 1.0e-2,
          "Uniform vertical grid (dz_stretch = 1.0) remains exact uniform");
}

// ============================================================================
// 6. Surface hfx pi1 Scaling & Live lw_net Updates
// ============================================================================
struct StandaloneSurfaceCol {
    echo::Real dz0_v = 40.0f, u1_v = 6.0f, v1_v = 0.0f;
    echo::Real pi1_v = 0.90f, rho1_v = 1.05f, th1_v = 290.0f, qv1_v = 0.005f;
    echo::Real lm_v = 1.0f, z0l_v = 0.15f, eml_v = 0.96f, sa_v = 0.45f, qs0_v = 0.28f;
    echo::Real sst_v = 285.0f, ice_v = 0.0f;
    echo::Real swn_v = 0.0f, lwd_v = 300.0f, lwn_v = 0.0f;
    echo::Real tsoil[4] = {295.0f, 294.0f, 293.0f, 292.0f};
    echo::Real swe_v = 0.0f, tice_v = 268.0f, tskin_v = 295.0f;
    echo::Real hfx_v = 0.0f, lhfx_v = 0.0f, us_v = 0.25f, tx_v = 0.0f, ty_v = 0.0f;
    echo::Real t2_v = 290.0f, q2_v = 0.005f, u10_v = 5.0f, v10_v = 0.0f;

    echo::Real dz0() const { return dz0_v; }
    echo::Real u1() const { return u1_v; }
    echo::Real v1() const { return v1_v; }
    echo::Real pi1() const { return pi1_v; }
    echo::Real rho1() const { return rho1_v; }
    echo::Real th1() const { return th1_v; }
    echo::Real qv1() const { return qv1_v; }
    echo::Real land_mask() const { return lm_v; }
    echo::Real z0_land() const { return z0l_v; }
    echo::Real emiss_land() const { return eml_v; }
    echo::Real soil_avail() const { return sa_v; }
    echo::Real q_soil0() const { return qs0_v; }
    echo::Real sst() const { return sst_v; }
    echo::Real ice_frac() const { return ice_v; }
    echo::Real sw_net() const { return swn_v; }
    echo::Real lw_down() const { return lwd_v; }
    echo::Real& lw_net() { return lwn_v; }
    echo::Real& t_soil(int l) { return tsoil[l]; }
    echo::Real& snow_swe() { return swe_v; }
    echo::Real& t_ice() { return tice_v; }
    echo::Real& t_skin() { return tskin_v; }
    echo::Real& hfx() { return hfx_v; }
    echo::Real& lhfx() { return lhfx_v; }
    echo::Real& ustar() { return us_v; }
    echo::Real& taux() { return tx_v; }
    echo::Real& tauy() { return ty_v; }
    echo::Real& t2m() { return t2_v; }
    echo::Real& q2m() { return q2_v; }
    echo::Real& u10m() { return u10_v; }
    echo::Real& v10m() { return v10_v; }
};

void test_surface_pi1_and_live_lw() {
    std::cout << "\n[Test 6] Surface hfx pi1 Scaling, Live lw_net, & Snow Accumulation\n";

    // Dry air (qv=0, beta=0) with identical (th_sfc - th1) at pi1 = 1.0 vs pi1 = 0.85 -> hfx ratio == 0.85!
    auto tf1 = echo::surface::compute_most_tile(
        20.0f, 8.0f, 290.0f, 290.0f, 0.0f, 1.0f, 100000.0f, 1.00f,
        295.0f * 1.00f, 0.1f, 0.01f, 0.0f, false);
    auto tf2 = echo::surface::compute_most_tile(
        20.0f, 8.0f, 290.0f, 290.0f, 0.0f, 1.0f, 100000.0f, 0.85f,
        295.0f * 0.85f, 0.1f, 0.01f, 0.0f, false);
    double hfx_ratio = static_cast<double>(tf2.hfx) / static_cast<double>(tf1.hfx);
    std::cout << std::fixed << std::setprecision(4)
              << "  hfx(pi=0.85) / hfx(pi=1.00) = " << hfx_ratio << " (exact = 0.8500)\n";
    check(std::abs(hfx_ratio - 0.85) < 1.0e-4,
          "Surface sensible heat flux hfx includes exact pi1 scaling");

    // Live lw_net recomputed from cached lw_down and updated T_skin every step
    StandaloneSurfaceCol scol;
    scol.lwn_v = 999.0f;  // Stale cached value that must be overwritten!
    scol.lwd_v = 310.0f;
    scol.tsoil[0] = 300.0f;
    echo::surface::step_surface_column(scol, 10.0, 2.5f);
    double expected_lw = 310.0 - 0.96 * 5.670374419e-8 * std::pow(static_cast<double>(scol.tskin_v), 4.0);
    std::cout << std::setprecision(2)
              << "  Live lw_net = " << scol.lwn_v << " W/m^2 (expected " << expected_lw
              << " W/m^2), snow_swe = " << scol.swe_v << " mm\n";
    check(std::abs(static_cast<double>(scol.lwn_v) - expected_lw) < 0.05 && scol.swe_v >= 0.0f,
          "Surface step updates lw_net live from lw_down - em*sigma*T_skin^4");
}

// ============================================================================
// 7. 6th-Order Monotonic Filter & Synoptic Pressure Preservation in Rebalance
// ============================================================================
void test_diff6_and_synoptic_rebalance() {
    std::cout << "\n[Test 7] 6th-Order Monotonic Filter & Synoptic Pressure Preservation\n";

    // 2*dx sawtooth damped by exact factor (0.12), while 6*dx wave damped by <= 0.25%
    echo::Real d_2dx = echo::turbulence::diff_6th_monotonic(
        -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 0.12f);
    double k6 = 2.0 * echo::phys::pi_num / 6.0;
    auto w6 = [&](int m) { return static_cast<echo::Real>(std::cos(k6 * m)); };
    echo::Real d_6dx = echo::turbulence::diff_6th_monotonic(
        w6(-3), w6(-2), w6(-1), w6(0), w6(1), w6(2), w6(3), 0.12f);

    std::cout << std::fixed << std::setprecision(5)
              << "  diff_6th_monotonic(factor=0.12): 2dx damping=" << -d_2dx
              << " (exact 0.12000), 6dx damping=" << -d_6dx << "\n";
    check(std::abs(-d_2dx - 0.12f) < 1.0e-5f && std::abs(d_6dx) < 0.0025f,
          "6th-order monotonic filter damps 2dx noise by 12% while leaving 6dx wave untouched (<0.25%)");

    // Synoptic surface low anchor preserved through hydrostatic_rebalance
    echo::GridConfig cfg;
    cfg.nx = 6; cfg.ny = 6; cfg.nz = 20;
    cfg.dx = 4000.0; cfg.dy = 4000.0; cfg.z_top = 16000.0;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 288.0, 0.01);
    echo::State state(cfg);
    Kokkos::deep_copy(state.pi_p, -0.0045f);  // Synoptic low (~-16 hPa)
    echo::da::hydrostatic_rebalance(grid, ref, state);
    auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
    double pi0_after = static_cast<double>(h_pip(0, 0, cfg.ng + 2, cfg.ng + 2));
    std::cout << "  hydrostatic_rebalance synoptic anchor: pi_p(0) = " << pi0_after << " (expected -0.00450)\n";
    check(std::abs(pi0_after - (-0.0045)) < 1.0e-6,
          "hydrostatic_rebalance preserves nonzero synoptic surface pressure anchor");
}

// ============================================================================
// 8. Mount Logan k=0 Extreme Cold P3 & Hurricane Surface-Flux Stress Test
// ============================================================================
void test_mount_logan_k0_p3_and_surface_stress() {
    std::cout << "\n[Test 8] Mount Logan k=0 Extreme Cold P3 & Hurricane Surface-Flux Stability\n";

    // 8A. Mount Logan k=0 P3 stress: p ~ 500 hPa (pi ~ 0.82), heavy orographic snow/rain/cloud
    //     + adversarial sub-zero-Kelvin anomalies (T = 215 K, 50 K, 0 K, -30 K) -> ZERO NaN/Inf!
    const int nz = 8;
    StandaloneP3Col col;
    col.nz = nz;
    col.thp_v.assign(nz, 0.0f);
    col.pip_v.assign(nz, 0.0f);
    col.w_v.assign(nz + 1, 25.0f);  // Strong orographic updraft
    col.qv_v.assign(nz, 0.001f);
    col.qc_v.assign(nz, 0.005f);
    col.nc_v.assign(nz, 2.0e8f);
    col.qr_v.assign(nz, 0.005f);
    col.nr_v.assign(nz, 5.0e4f);
    col.qi_v.assign(nz, 0.010f);    // Heavy 10 g/kg orographic snow/graupel
    col.qir_v.assign(nz, 0.002f);
    col.bir_v.assign(nz, 0.002f / 300.0f);
    col.ni_v.assign(nz, 5.0e3f);
    col.thb.assign(nz, 262.0f);     // 262 * 0.82 ~ 215 K at 500 hPa
    col.pib.assign(nz, 0.82f);
    col.rhob.assign(nz, 0.72f);
    col.dzs.assign(nz, 50.0f);

    // Adversarial cold anomalies on k=0..3 covering T = 215 K, 50 K, 0 K, -30 K (dry & moist)
    col.qv_v[0]  = 0.0f;            // Dry sublimation at T = 215 K
    col.thp_v[1] = -201.0f;         // T ~ 50 K
    col.thp_v[2] = -262.0f;         // T = 0 K
    col.thp_v[3] = -298.6f;         // T ~ -30 K (previously triggered __powf(neg, 1.94) = NaN!)
    col.qv_v[3]  = 0.0f;

    double w0 = 0.0;
    for (int k = 0; k < nz; ++k) {
        w0 += col.rhob[k] * col.dzs[k] * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
    }
    echo::microphysics::step_p3_column(col, nz, 60.0, true, 2.5e8f, 2);

    bool all_finite = std::isfinite(col.pr_rain) && std::isfinite(col.pr_ice);
    double w1 = col.pr_rain + col.pr_ice;
    for (int k = 0; k < nz; ++k) {
        all_finite = all_finite && std::isfinite(col.thp_v[k]) &&
                     std::isfinite(col.qv_v[k]) && std::isfinite(col.qc_v[k]) &&
                     std::isfinite(col.qr_v[k]) && std::isfinite(col.qi_v[k]) &&
                     std::isfinite(col.ni_v[k]);
        w1 += col.rhob[k] * col.dzs[k] * (col.qv_v[k] + col.qc_v[k] + col.qr_v[k] + col.qi_v[k]);
    }
    double rel_w_err = std::abs(w1 - w0) / std::max(1.0e-12, w0);
    std::cout << std::scientific << std::setprecision(3)
              << "  Mount Logan P3 stress (T=215/50/0/-30 K, qi=10 g/kg): all_finite=" << all_finite
              << ", water_cons_err=" << rel_w_err << std::fixed << "\n";
    check(all_finite && rel_w_err < 1.0e-4,
          "Mount Logan k=0 P3 stress (incl. T<=0 K adversarial inputs) stays 100% finite & conserves water");

    // 8B. Coupled surface-air flux stability under hurricane winds (120 m/s) over rough Mount Logan
    //     terrain (z0=2.0 m, dz0=50 m, dt=60 s) -> implicit 1/(1+alpha_sfc) prevents 2*dt oscillation!
    StandaloneSurfaceCol mlog;
    mlog.dz0_v   = 50.0f;
    mlog.u1_v    = 120.0f;
    mlog.v1_v    = 0.0f;
    mlog.pi1_v   = 0.82f;
    mlog.rho1_v  = 0.72f;
    mlog.th1_v   = 323.0f;   // T_air ~ 265 K
    mlog.qv1_v   = 0.001f;
    mlog.lm_v    = 1.0f;
    mlog.z0l_v   = 2.0f;     // Steep orographic roughness
    mlog.swe_v   = 150.0f;   // Snowpack
    mlog.tskin_v = 225.0f;   // Cold snowpack skin (40 K colder than air!)
    for (int l = 0; l < 4; ++l) mlog.tsoil[l] = 240.0f;
    mlog.lwd_v = 180.0f;
    mlog.swn_v = 0.0f;

    echo::Real min_T_air = 1.0e9f, max_T_air = -1.0e9f;
    bool surf_finite = true;
    const double dt = 60.0;
    for (int step = 0; step < 20; ++step) {
        echo::surface::step_surface_column(mlog, dt, 0.0f);
        // Apply exact explicit k=0 PBL sensible-heat update from step_pbl_scalar_column
        double dth = dt * (static_cast<double>(mlog.hfx_v) / (echo::phys::cp * mlog.pi1_v)) /
                     (static_cast<double>(mlog.rho1_v) * static_cast<double>(mlog.dz0_v));
        mlog.th1_v += static_cast<echo::Real>(dth);
        echo::Real T_air = mlog.th1_v * mlog.pi1_v;
        if (!std::isfinite(T_air) || !std::isfinite(mlog.tskin_v)) surf_finite = false;
        min_T_air = std::min(min_T_air, T_air);
        max_T_air = std::max(max_T_air, T_air);
    }
    std::cout << std::fixed << std::setprecision(2)
              << "  Mount Logan hurricane surface flux (120 m/s, 20x60s): T_air in ["
              << min_T_air << ", " << max_T_air << "] K, final T_skin=" << mlog.tskin_v << " K\n";
    check(surf_finite && min_T_air >= 215.0f && max_T_air <= 270.0f,
          "Implicit surface-exchange relaxation eliminates 2*dt thermal blowup at 120 m/s over Mount Logan");

    // 8C. Mount Logan C-grid lee-rotor staggered surface-drag regression (z0=2.5 m, Cd=0.06, dt=60 s, dz0=50 m):
    //     Windward cell u=+35 m/s -> large negative taux; leeward rotor face u=-2 m/s (SAME sign as averaged taux!).
    //     Old explicit else-branch accelerated u from -2 -> -42.5 m/s in ONE step; fixed implicit conductance must
    //     strictly damp |u| with zero kinetic-energy injection!
    struct RotorMomCol {
        int nz;
        std::vector<echo::Real> vel_v, km_v, rho_v, dzs_v, dzw_v;
        echo::SolverReal rho(int k) const  { return rho_v[k]; }
        echo::SolverReal km(int k) const   { return km_v[k]; }
        echo::SolverReal dz_s(int k) const { return dzs_v[k]; }
        echo::SolverReal dz_w(int k) const { return dzw_v[k]; }
        echo::Real& vel(int k)             { return vel_v[k]; }
    };
    RotorMomCol rcol;
    rcol.nz = 6;
    rcol.vel_v.assign(6, -2.0f);
    rcol.km_v.assign(6, 0.2f);
    rcol.rho_v.assign(6, 0.72f);
    rcol.dzs_v.assign(6, 50.0f);
    rcol.dzw_v.assign(7, 50.0f);
    // 1) Co-directional averaged sfc_tau=-24.3 N/m^2 (same sign as u=-2 m/s) must NEVER accelerate u!
    echo::turbulence::step_pbl_momentum_column(rcol, 6, 60.0, -24.3, 0.0);
    echo::Real u_after_codir = rcol.vel_v[0];
    // 2) Non-negative implicit scalar conductance c_drag = 0.5*(rho*Cd*35 + rho*Cd*10) = 0.972 kg/(m^2 s)
    //    must strictly damp u=-2.0 m/s toward 0 without sign flip!
    rcol.vel_v.assign(6, -2.0f);
    echo::turbulence::step_pbl_momentum_column(rcol, 6, 60.0, 0.0, 0.972);
    echo::Real u_after_cdrag = rcol.vel_v[0];
    std::cout << std::fixed << std::setprecision(3)
              << "  Mount Logan rotor face drag (u0=-2.0 m/s): co-dir tau -> " << u_after_codir
              << " m/s, implicit c_drag -> " << u_after_cdrag << " m/s\n";
    check(std::abs(u_after_codir) <= 2.001f && u_after_cdrag < 0.0f && std::abs(u_after_cdrag) < 1.2f,
          "Staggered C-grid surface drag is strictly dissipative across steep-mountain lee-rotor reversals");

    // 8D. 30-degree Mount Logan cliff: step_pbl_tke() MUST brake upslope (u, w) together with
    //     exact Delta(omega) == 0 (zero phantom vertical vacuum at k=0..1!)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 4; gcfg.nz = 12;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.dz_stretch = 1.6;
        echo::Grid sgrid(gcfg);
        auto h_ht = Kokkos::create_mirror_view(sgrid.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                // Smooth 30-degree (~1150 m / 2000 m) Mount Logan ramp across interior x
                int ii = std::max(0, std::min(gcfg.nx - 1, i - gcfg.ng));
                h_ht(j, i) = static_cast<echo::Real>(std::min(4800.0, 1150.0 * ii));
            }
        }
        sgrid.set_terrain(h_ht);

        echo::ReferenceState sref(sgrid);
        sref.init_constant_N(sgrid, 270.0, 0.01);
        echo::State sstate(gcfg);
        Kokkos::deep_copy(sstate.u, echo::Real(35.0));
        Kokkos::deep_copy(sstate.v, echo::Real(0.0));
        Kokkos::deep_copy(sstate.tke, echo::Real(0.5));
        // Strong surface drag stress (z0=2.5 m -> Cd ~ 0.05 -> taux ~ -0.72 * 0.05 * 35^2 = -44.1 N/m^2)
        Kokkos::deep_copy(sstate.sfc.taux, echo::Real(-44.1));
        Kokkos::deep_copy(sstate.sfc.tauy, echo::Real(0.0));
        Kokkos::deep_copy(sstate.sfc.ustar, echo::Real(3.5));

        // Initialize exact terrain-following w = m * u_bar * gx_w (so omega == 0 everywhere!)
        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.u);
        auto h_w   = Kokkos::create_mirror_view(sstate.w);
        auto h_gxw = sgrid.host_gx_w();
        auto h_msf = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sgrid.msf);
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                double mc = static_cast<double>(h_msf(j, i));
                h_w(0, 0, j, i) = static_cast<echo::Real>(mc * 35.0 * static_cast<double>(h_gxw(0, j, i)));
                for (int k = 1; k < gcfg.nz; ++k) {
                    h_w(0, k, j, i) = static_cast<echo::Real>(mc * 35.0 * static_cast<double>(h_gxw(k, j, i)));
                }
                h_w(0, gcfg.nz, j, i) = echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(sstate.w, h_w);

        echo::ModelConfig smcfg;
        smcfg.enable_pbl_tke = true;
        smcfg.enable_surface = true;
        smcfg.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(sgrid, sref, smcfg, sstate, 60.0);

        auto h_u2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.u);
        auto h_w2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sstate.w);
        double max_abs_omega = 0.0;
        double u0_after = 0.0;
        double w1_after = 0.0;
        const int jc = gcfg.ng + 1;
        const int ic = gcfg.ng + 2;  // Mid-cliff cell (gxw ~ 0.575!)
        u0_after = 0.5 * (static_cast<double>(h_u2(0, 0, jc, ic)) + static_cast<double>(h_u2(0, 0, jc, ic + 1)));
        w1_after = static_cast<double>(h_w2(0, 1, jc, ic));
        for (int k = 1; k < gcfg.nz; ++k) {
            double mc   = static_cast<double>(h_msf(jc, ic));
            double u_lo = 0.5 * (static_cast<double>(h_u2(0, k - 1, jc, ic)) + static_cast<double>(h_u2(0, k - 1, jc, ic + 1)));
            double u_hi = 0.5 * (static_cast<double>(h_u2(0, k,     jc, ic)) + static_cast<double>(h_u2(0, k,     jc, ic + 1)));
            double om_k = static_cast<double>(h_w2(0, k, jc, ic)) - mc * 0.5 * (u_lo + u_hi) * static_cast<double>(h_gxw(k, jc, ic));
            max_abs_omega = std::max(max_abs_omega, std::abs(om_k));
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  30-deg Mount Logan cliff PBL drag: u0 35 -> " << std::fixed << std::setprecision(2) << u0_after
                  << " m/s, w1 -> " << w1_after << " m/s, max|Delta omega| = "
                  << std::scientific << std::setprecision(3) << max_abs_omega << " m/s\n" << std::fixed;
        check(u0_after < 28.0 && w1_after < 18.0 && max_abs_omega < 1.0e-4,
              "PBL drag + TOFD on 30-deg Mount Logan cliff preserves Delta(omega) == 0 (<1e-4 m/s)");
    }

    // 8E. Exact #260 flat Arctic sea-ice column (j=2552, i=1934: ice_frac=0.967, t_skin=271.93 K,
    //     theta=258.83 K -> +13.1 K unstable EDMF, |V|=12.95 m/s, p_sfc=99120 Pa) over 40x60s steps
    {
        echo::GridConfig icfg;
        icfg.nx = 4; icfg.ny = 4; icfg.nz = 60;
        icfg.dx = 2000.0; icfg.dy = 2000.0; icfg.z_top = 32000.0;
        icfg.dz_stretch = 2.2;
        echo::Grid igrid(icfg);
        echo::ReferenceState iref(igrid);
        iref.init_constant_N(igrid, 258.83, 0.01);
        echo::State istate(icfg);
        Kokkos::deep_copy(istate.u, echo::Real(6.5));
        Kokkos::deep_copy(istate.v, echo::Real(-11.2));
        Kokkos::deep_copy(istate.qv, echo::Real(8.97e-4));
        Kokkos::deep_copy(istate.pi_p, echo::Real(-0.002586));
        Kokkos::deep_copy(istate.tke, echo::Real(0.25));
        Kokkos::deep_copy(istate.sfc.land_mask, echo::Real(0.0));
        Kokkos::deep_copy(istate.sfc.ice_frac, echo::Real(0.967035));
        Kokkos::deep_copy(istate.sfc.sst, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.t_ice, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.t_skin, echo::Real(271.9335));
        Kokkos::deep_copy(istate.sfc.z0_land, echo::Real(0.001));
        Kokkos::deep_copy(istate.sfc.lw_down, echo::Real(190.0));
        Kokkos::deep_copy(istate.sfc.sw_net, echo::Real(0.0));

        echo::ModelConfig imcfg;
        imcfg.enable_surface = true;
        imcfg.enable_pbl_tke = true;
        imcfg.enable_microphysics = true;

        bool seaice_ok = true;
        for (int step = 0; step < 40; ++step) {
            echo::surface::step_surface(igrid, iref, imcfg, istate, 60.0);
            echo::turbulence::step_pbl_tke(igrid, iref, imcfg, istate, 60.0);
        }
        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, istate.theta_p);
        auto h_thb = iref.host_theta_bar();
        const int jc = icfg.ng + 1, ic = icfg.ng + 1;
        for (int k = 0; k < icfg.nz; ++k) {
            if (!std::isfinite(static_cast<double>(h_thp(0, k, jc, ic)))) seaice_ok = false;
        }
        double th0_fin = static_cast<double>(h_thb(0, jc, ic) + h_thp(0, 0, jc, ic));
        std::cout << std::fixed << std::setprecision(2)
                  << "  Flat sea-ice unstable EDMF (40x60s, nz=60): finite=" << seaice_ok
                  << ", final theta(0)=" << th0_fin << " K\n";
        check(seaice_ok && th0_fin > 255.0 && th0_fin < 280.0,
              "Flat Arctic sea-ice +13.1 K unstable EDMF column stays 100% finite over 40x60s steps");
    }

    // 8F. Snow-skin <= 273.15 K (0 C) melt-point cap & latent snowmelt SWE deduction under strong midday sun
    {
        StandaloneSurfaceCol snowc;
        snowc.lm_v    = 1.0f;
        snowc.swe_v   = 60.0f;       // Established 60 mm winter snowpack (f_snow = 1.0)
        snowc.tskin_v = 272.5f;      // Just below freezing
        snowc.th1_v   = 276.0f;      // Warm +3 C advection aloft
        snowc.pi1_v   = 1.0f;
        snowc.u1_v    = 6.0f;
        snowc.swn_v   = 350.0f;      // Strong midday solar heating!
        snowc.lwd_v   = 320.0f;
        for (int l = 0; l < 4; ++l) snowc.tsoil[l] = 271.0f;

        echo::Real max_tskin = 0.0f;
        const echo::Real swe0 = snowc.swe_v;
        for (int step = 0; step < 30; ++step) {
            echo::surface::step_surface_column(snowc, 60.0, 0.0f);
            max_tskin = std::max(max_tskin, snowc.tskin_v);
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "  Midday snowpack melt-cap (30x60s, SW_net=350 W/m^2): max T_skin="
                  << max_tskin << " K (<= 273.150), SWE " << swe0 << " -> " << snowc.swe_v << " mm\n";
        check(max_tskin <= 273.155f && snowc.swe_v < swe0 && snowc.swe_v > 0.0f,
              "Snow-covered skin strictly respects <= 273.15 K melt cap and deducts melted SWE cleanly");
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "============================================================\n";
        std::cout << "  ECHO Physics, Turbulence, Radiation, & IO Invariants Suite\n";
        std::cout << "============================================================\n";
        test_sw_delta_eddington();
        test_pbl_mynn_and_cbl();
        test_p3_cold_pool_and_sedimentation();
        test_lcc_wind_rotation();
        test_vertical_stretching();
        test_surface_pi1_and_live_lw();
        test_diff6_and_synoptic_rebalance();
        test_mount_logan_k0_p3_and_surface_stress();
        std::cout << "\n============================================================\n";
        std::cout << "  Summary: " << g_pass << " PASSED, " << g_fail << " FAILED\n";
        std::cout << "============================================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
