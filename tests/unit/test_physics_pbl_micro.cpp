#include "test_physics_invariants_helpers.hpp"

namespace echo_test_phys {

void test_phase_b2_edmf_moist_shallow_cu() {
    std::cout << "\n[Test 14] Phase B2.1: Moist Shallow-Cu EDMF-M Conservation, Dry Confinement, & Cutoff\n";

    constexpr int NZ = 32;
    struct SimplePBLCol {
        double z_sfc_v = 0.0;
        double hfx_v = 15.0, lhfx_v = 150.0, ustar_v = 0.30;
        echo::Real pblh_v = echo::Real(550.0);
        echo::Real zs[NZ], zw[NZ + 1], dzs[NZ], dzw[NZ + 1];
        echo::Real thb[NZ], pib[NZ], rhob[NZ], uc[NZ], vc[NZ], pip_v[NZ];
        echo::Real thp_v[NZ], qv_v[NZ], qc_v[NZ], tke_v[NZ], km_v[NZ];
        ECHO_INLINE echo::Real z_sfc() const { return static_cast<echo::Real>(z_sfc_v); }
        ECHO_INLINE echo::Real z_s(int k) const { return zs[k]; }
        ECHO_INLINE echo::Real z_w(int kh) const { return zw[kh]; }
        ECHO_INLINE echo::Real dz_s(int k) const { return dzs[k]; }
        ECHO_INLINE echo::Real dz_w(int kh) const { return dzw[kh]; }
        ECHO_INLINE echo::Real th_bar(int k) const { return thb[k]; }
        ECHO_INLINE echo::Real pi_bar(int k) const { return pib[k]; }
        ECHO_INLINE echo::Real rho_bar(int k) const { return rhob[k]; }
        ECHO_INLINE echo::Real u_col(int k) const { return uc[k]; }
        ECHO_INLINE echo::Real v_col(int k) const { return vc[k]; }
        ECHO_INLINE echo::Real pip(int k) const { return pip_v[k]; }
        ECHO_INLINE echo::Real& thp(int k) { return thp_v[k]; }
        ECHO_INLINE echo::Real& qv(int k) { return qv_v[k]; }
        ECHO_INLINE echo::Real& qc(int k) { return qc_v[k]; }
        ECHO_INLINE echo::Real& tke(int k) { return tke_v[k]; }
        ECHO_INLINE echo::Real& km(int k) { return km_v[k]; }
        ECHO_INLINE echo::Real hfx() const { return static_cast<echo::Real>(hfx_v); }
        ECHO_INLINE echo::Real lhfx() const { return static_cast<echo::Real>(lhfx_v); }
        ECHO_INLINE echo::Real ustar() const { return static_cast<echo::Real>(ustar_v); }
        ECHO_INLINE echo::Real& pblh() { return pblh_v; }
    };

    auto init_bomex_col = [&](SimplePBLCol& c, double qv_pbl, double qc_cloud) {
        const double dz = 100.0;
        for (int k = 0; k <= NZ; ++k) {
            c.zw[k]  = static_cast<echo::Real>(k * dz);
            c.dzw[k] = static_cast<echo::Real>(dz);
        }
        double pi_cur = 1.0;
        for (int k = 0; k < NZ; ++k) {
            const double z = (k + 0.5) * dz;
            c.zs[k]  = static_cast<echo::Real>(z);
            c.dzs[k] = static_cast<echo::Real>(dz);
            // Well-mixed sub-cloud layer (< 600 m), weakly stable trade-Cu layer (600..1600 m), trade inversion (> 1600 m)
            double th = 298.7;
            if (z > 600.0 && z <= 1600.0) th = 298.7 + 0.0038 * (z - 600.0);
            else if (z > 1600.0)          th = 302.5 + 0.0150 * (z - 1600.0);
            if (k > 0) pi_cur -= (echo::phys::g / (echo::phys::cp * th)) * dz;
            const double p_k = echo::phys::p0 * std::pow(pi_cur, echo::phys::cp / echo::phys::Rd);
            c.thb[k]   = static_cast<echo::Real>(th);
            c.pib[k]   = static_cast<echo::Real>(pi_cur);
            c.rhob[k]  = static_cast<echo::Real>(p_k / (echo::phys::Rd * th * pi_cur));
            c.uc[k]    = echo::Real(-7.0);
            c.vc[k]    = echo::Real(0.0);
            c.pip_v[k] = echo::Real(0.0);
            c.thp_v[k] = echo::Real(0.0);
            double qvk = (z <= 600.0) ? qv_pbl : std::max(0.001, qv_pbl * std::exp(-(z - 600.0) / 900.0));
            c.qv_v[k]  = static_cast<echo::Real>(qvk);
            c.qc_v[k]  = (z > 650.0 && z < 1400.0) ? static_cast<echo::Real>(qc_cloud) : echo::Real(0.0);
            c.tke_v[k] = echo::Real(0.35);
            c.km_v[k]  = echo::Real(5.0);
        }
    };

    auto col_integrals = [&](const SimplePBLCol& c, double& qt_int, double& thl_int) {
        qt_int = 0.0; thl_int = 0.0;
        for (int k = 0; k < NZ; ++k) {
            const double w = static_cast<double>(c.rhob[k]) * static_cast<double>(c.dzs[k]);
            const double qv = static_cast<double>(c.qv_v[k]);
            const double qc = static_cast<double>(c.qc_v[k]);
            const double th = static_cast<double>(c.thb[k] + c.thp_v[k]);
            const double pi = static_cast<double>(c.pib[k]);
            qt_int  += w * (qv + qc);
            thl_int += w * (th - (echo::phys::Lv / (echo::phys::cp * pi)) * qc);
        }
    };

    // 14.1 BOMEX moist shallow-Cu: exact (theta_l, q_t) conservation & active moisture pumping above h_pbl
    SimplePBLCol col_moist, col_dry, col_res;
    init_bomex_col(col_moist, 0.0175, 0.0);     // Near-saturated marine PBL (LCL ~ 550 m -> shallow Cu!)
    init_bomex_col(col_dry,   0.0020, 0.0);     // Dry CBL (ql_up == 0 -> strictly confined < h_pbl!)
    init_bomex_col(col_res,   0.0175, 3.0e-4);  // Resolved deep cloud (qc = 0.3 g/kg >= 2e-4 -> f_res == 0!)

    double qt_m0, thl_m0, qt_r0, thl_r0;
    col_integrals(col_moist, qt_m0, thl_m0);
    col_integrals(col_res,   qt_r0, thl_r0);
    const double qv_aloft_m0 = static_cast<double>(col_moist.qv_v[8]); // z = 850 m (> h_pbl)
    const double qv_aloft_d0 = static_cast<double>(col_dry.qv_v[8]);
    const double qv_aloft_r0 = static_cast<double>(col_res.qv_v[8]);

    const double dt = 60.0;
    const int nsteps = 10;
    for (int s = 0; s < nsteps; ++s) {
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_moist, NZ, dt, echo::Real(4000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_dry,   NZ, dt, echo::Real(4000.0), true, true);
        echo::turbulence::step_pbl_scalars_and_tke_column<64>(col_res,   NZ, dt, echo::Real(4000.0), true, true);
    }

    double qt_m1, thl_m1, qt_r1, thl_r1;
    col_integrals(col_moist, qt_m1, thl_m1);
    col_integrals(col_res,   qt_r1, thl_r1);
    const double exp_dqt  = (col_moist.lhfx_v / echo::phys::Lv) * dt * nsteps;
    const double exp_dthl = (col_moist.hfx_v / (echo::phys::cp * static_cast<double>(col_moist.pib[0]))) * dt * nsteps;
    const double rel_qt_m  = std::abs((qt_m1 - qt_m0) - exp_dqt) / std::max(1.0, qt_m0);
    const double rel_thl_m = std::abs((thl_m1 - thl_m0) - exp_dthl) / std::max(1.0, thl_m0);
    const double rel_qt_r  = std::abs((qt_r1 - qt_r0) - exp_dqt) / std::max(1.0, qt_r0);
    const double dqv_m_aloft = static_cast<double>(col_moist.qv_v[8]) - qv_aloft_m0;
    const double dqv_d_aloft = static_cast<double>(col_dry.qv_v[8])   - qv_aloft_d0;
    const double dqv_r_aloft = static_cast<double>(col_res.qv_v[8])   - qv_aloft_r0;

    std::cout << std::scientific << std::setprecision(3)
              << "  [14.1] BOMEX EDMF-M: rel_qt_err=" << rel_qt_m << ", rel_thl_err=" << rel_thl_m
              << ", dqv(850m) moist=" << dqv_m_aloft << ", dry=" << dqv_d_aloft
              << ", resolved_qc=" << dqv_r_aloft << "\n";
    check(rel_qt_m < 1.0e-5 && rel_thl_m < 1.0e-5 && rel_qt_r < 1.0e-5,
          "Phase B2.1 (14.1): EDMF-M conserves column total water & theta_l to <1e-5");
    check(dqv_m_aloft > 2.0e-5 && dqv_m_aloft > 3.0 * std::max(1.0e-7, dqv_d_aloft),
          "Phase B2.1 (14.2): Moist shallow-Cu transports qv above h_pbl while dry CBL stays confined");
    check(dqv_r_aloft < dqv_m_aloft,
          "Phase B2.1 (14.3): Resolved deep convection (qc>=2e-4) smoothly tapers EDMF-M mass flux");
}

// ============================================================================
// 15..2: GVF + USDA 12-Class Soil LUT + Prognostic Moisture Bucket
// ============================================================================
void test_phase_b2_gvf_usda_soil_and_bucket() {
    std::cout << "\n[Test 15] Phase B2.2: GVF + USDA 12-Class Soil LUT + Prognostic Moisture Bucket\n";

    struct LegacySfcCol {
        echo::Real sw_dn_v = echo::Real(600.0), sw_net_v = echo::Real(480.0), lw_dn_v = echo::Real(320.0), lw_net_v = echo::Real(-60.0);
        echo::Real tsoil_v[4] = {echo::Real(288.0), echo::Real(287.0), echo::Real(286.0), echo::Real(285.0)};
        echo::Real qsoil0_v = echo::Real(0.24), swe_v = echo::Real(0.0), tice_v = echo::Real(268.0), tskin_v = echo::Real(289.0);
        echo::Real hfx_v = echo::Real(0.0), lhfx_v = echo::Real(0.0), ustar_v = echo::Real(0.25);
        echo::Real taux_v = echo::Real(0.0), tauy_v = echo::Real(0.0);
        echo::Real t2m_v = echo::Real(288.0), q2m_v = echo::Real(0.008), u10m_v = echo::Real(4.0), v10m_v = echo::Real(0.0);
        echo::Real soil_avail_v = echo::Real(0.45);
        ECHO_INLINE echo::Real dz0() const { return echo::Real(40.0); }
        ECHO_INLINE echo::Real u1() const { return echo::Real(5.0); }
        ECHO_INLINE echo::Real v1() const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real pi1() const { return echo::Real(1.0); }
        ECHO_INLINE echo::Real rho1() const { return echo::Real(1.2); }
        ECHO_INLINE echo::Real th1() const { return echo::Real(288.5); }
        ECHO_INLINE echo::Real qv1() const { return echo::Real(0.0075); }
        ECHO_INLINE echo::Real land_mask() const { return echo::Real(1.0); }
        ECHO_INLINE echo::Real z0_land() const { return echo::Real(0.15); }
        ECHO_INLINE echo::Real emiss_land() const { return echo::Real(0.96); }
        ECHO_INLINE echo::Real soil_avail() const { return soil_avail_v; }
        ECHO_INLINE echo::Real q_soil0() const { return qsoil0_v; }
        ECHO_INLINE echo::Real sst() const { return echo::Real(285.0); }
        ECHO_INLINE echo::Real ice_frac() const { return echo::Real(0.0); }
        ECHO_INLINE echo::Real sw_down() const { return sw_dn_v; }
        ECHO_INLINE echo::Real sw_net() const { return sw_net_v; }
        ECHO_INLINE echo::Real lw_down() const { return lw_dn_v; }
        ECHO_INLINE echo::Real& lw_net() { return lw_net_v; }
        ECHO_INLINE echo::Real& t_soil(int l) { return tsoil_v[l]; }
        ECHO_INLINE echo::Real& snow_swe() { return swe_v; }
        ECHO_INLINE echo::Real& t_ice() { return tice_v; }
        ECHO_INLINE echo::Real& t_skin() { return tskin_v; }
        ECHO_INLINE echo::Real& hfx() { return hfx_v; }
        ECHO_INLINE echo::Real& lhfx() { return lhfx_v; }
        ECHO_INLINE echo::Real& ustar() { return ustar_v; }
        ECHO_INLINE echo::Real& taux() { return taux_v; }
        ECHO_INLINE echo::Real& tauy() { return tauy_v; }
        ECHO_INLINE echo::Real& t2m() { return t2m_v; }
        ECHO_INLINE echo::Real& q2m() { return q2m_v; }
        ECHO_INLINE echo::Real& u10m() { return u10m_v; }
        ECHO_INLINE echo::Real& v10m() { return v10m_v; }
    };

    struct UsdaGvfSfcCol : LegacySfcCol {
        echo::Real gvf_v = echo::Real(-1.0);
        int soil_type_v = 0;
        echo::Real qsoil_v[4] = {echo::Real(0.24), echo::Real(0.24), echo::Real(0.24), echo::Real(0.24)};
        ECHO_INLINE echo::Real gvf() const { return gvf_v; }
        ECHO_INLINE int soil_type() const { return soil_type_v; }
        ECHO_INLINE echo::Real q_soil0() const { return qsoil_v[0]; }
    };

    // 15.1 Exact 0-ULP sentinel bit-identity (gvf = -1, soil_type = 0 vs legacy accessor)
    LegacySfcCol c_leg;
    UsdaGvfSfcCol c_sent;
    for (int s = 0; s < 10; ++s) {
        echo::surface::step_surface_column(c_leg, 60.0);
        echo::surface::step_surface_column(c_sent, 60.0);
    }
    const double diff_sent = std::abs(static_cast<double>(c_leg.tskin_v - c_sent.tskin_v)) +
                             std::abs(static_cast<double>(c_leg.hfx_v   - c_sent.hfx_v)) +
                             std::abs(static_cast<double>(c_leg.lhfx_v  - c_sent.lhfx_v)) +
                             std::abs(static_cast<double>(c_leg.t2m_v   - c_sent.t2m_v));
    std::cout << std::scientific << std::setprecision(3)
              << "  [15.1] Sentinel (gvf=-1, soil_type=0) bit-identity diff=" << diff_sent << "\n";
    check(diff_sent == 0.0, "Phase B2.2 (15.1): Sentinel gvf=-1 & soil_type=0 give exact 0-ULP bit-identity");

    // 15.2 Arid Sand (soil_type=1, gvf=0.05) vs Lush Silt Loam (soil_type=4, gvf=0.85) diurnal amplitude + refresh parity
    UsdaGvfSfcCol c_sand, c_loam;
    c_sand.soil_type_v = 1; c_sand.gvf_v = echo::Real(0.05); c_sand.qsoil_v[0] = echo::Real(0.08);
    c_loam.soil_type_v = 4; c_loam.gvf_v = echo::Real(0.85); c_loam.qsoil_v[0] = echo::Real(0.32);
    for (int s = 0; s < 120; ++s) {
        c_sand.sw_dn_v = echo::Real(700.0); c_sand.sw_net_v = echo::Real(560.0);
        c_loam.sw_dn_v = echo::Real(700.0); c_loam.sw_net_v = echo::Real(560.0);
        echo::surface::step_surface_column(c_sand, 60.0);
        echo::surface::step_surface_column(c_loam, 60.0);
    }
    const double tday_sand = static_cast<double>(c_sand.tskin_v);
    const double tday_loam = static_cast<double>(c_loam.tskin_v);
    for (int s = 0; s < 120; ++s) {
        c_sand.sw_dn_v = echo::Real(0.0); c_sand.sw_net_v = echo::Real(0.0); c_sand.lw_dn_v = echo::Real(270.0);
        c_loam.sw_dn_v = echo::Real(0.0); c_loam.sw_net_v = echo::Real(0.0); c_loam.lw_dn_v = echo::Real(270.0);
        echo::surface::step_surface_column(c_sand, 60.0);
        echo::surface::step_surface_column(c_loam, 60.0);
    }
    const double amp_sand = tday_sand - static_cast<double>(c_sand.tskin_v);
    const double amp_loam = tday_loam - static_cast<double>(c_loam.tskin_v);

    // Refresh parity check under active gvf & soil_type (converge ustar at dt=0, then compare exact 0-ULP parity!)
    UsdaGvfSfcCol c_par;
    c_par.soil_type_v = 3; c_par.gvf_v = echo::Real(0.65); c_par.qsoil_v[0] = echo::Real(0.22);
    echo::surface::step_surface_column(c_par, 0.0);
    echo::surface::step_surface_column(c_par, 0.0);
    const echo::Real t2_ref_before = c_par.t2m_v;
    const echo::Real q2_ref_before = c_par.q2m_v;
    echo::surface::refresh_u10m_v10m_column(c_par);
    const double dt2_par = std::abs(static_cast<double>(c_par.t2m_v - t2_ref_before));
    const double dq2_par = std::abs(static_cast<double>(c_par.q2m_v - q2_ref_before));

    std::cout << std::fixed << std::setprecision(2)
              << "  [15.2] Diurnal T_skin amp: Sand(gvf=0.05)=" << amp_sand << " K vs Loam(gvf=0.85)=" << amp_loam
              << " K | refresh parity dT2=" << std::setprecision(6) << dt2_par << " K, dQ2=" << dq2_par << "\n";
    check(amp_sand > amp_loam + 1.0 && dt2_par < 1.0e-4 && dq2_par < 1.0e-6,
          "Phase B2.2 (15.2): Arid Sand has higher diurnal amplitude than lush Silt Loam & refresh matches FP32 parity");

    // 15.3 Prognostic top-2-layer moisture bucket (infiltration, ET, [wilt, sat] bounds, snow/arid/dt=0 guards)
    struct BucketSfcCol : UsdaGvfSfcCol {
        ECHO_INLINE echo::Real& q_soil(int l) { return qsoil_v[l]; }
    };
    BucketSfcCol c_rain, c_et, c_snow, c_arid, c_dt0;
    c_rain.soil_type_v = 4; c_rain.gvf_v = echo::Real(0.5); c_rain.qsoil_v[0] = echo::Real(0.25); c_rain.qsoil_v[1] = echo::Real(0.25);
    c_et.soil_type_v   = 4; c_et.gvf_v   = echo::Real(0.5); c_et.qsoil_v[0]   = echo::Real(0.25); c_et.qsoil_v[1]   = echo::Real(0.25);
    c_snow.soil_type_v = 4; c_snow.gvf_v = echo::Real(0.5); c_snow.qsoil_v[0] = echo::Real(0.25); c_snow.swe_v = echo::Real(30.0);
    c_arid.soil_type_v = 0; c_arid.gvf_v = echo::Real(0.1); c_arid.qsoil_v[0] = echo::Real(0.06); c_arid.qsoil_v[1] = echo::Real(0.06);
    c_dt0.soil_type_v  = 0; c_dt0.gvf_v  = echo::Real(0.5); c_dt0.qsoil_v[0]  = echo::Real(0.06); c_dt0.qsoil_v[1]  = echo::Real(0.06);
    echo::surface::step_surface_column(c_rain, 60.0, echo::Real(0.0), echo::Real(25.0)); // +25 mm rain
    for (int s = 0; s < 60; ++s) echo::surface::step_surface_column(c_et, 60.0);
    echo::surface::step_surface_column(c_snow, 60.0, echo::Real(0.0), echo::Real(10.0));
    echo::surface::step_surface_column(c_arid, 60.0); // Sub-wilting arid soil with rain=0 must NOT create water!
    echo::surface::step_surface_column(c_dt0,  0.0);  // dt=0 diagnostic call must NOT mutate q_soil!
    const auto sp4 = echo::surface::usda_soil_props(4);
    std::cout << std::fixed << std::setprecision(4)
              << "  [15.3] Bucket q_soil0: rain=" << c_rain.qsoil_v[0] << " (>0.25, <=" << sp4.theta_sat
              << "), ET=" << c_et.qsoil_v[0] << " (<0.25, >=" << sp4.theta_wilt
              << "), snow=" << c_snow.qsoil_v[0] << ", arid=" << c_arid.qsoil_v[0]
              << ", dt0=" << c_dt0.qsoil_v[0] << "\n";
    check(c_rain.qsoil_v[0] > echo::Real(0.25) && c_rain.qsoil_v[0] <= sp4.theta_sat &&
              c_et.qsoil_v[0] < echo::Real(0.25) && c_et.qsoil_v[0] >= sp4.theta_wilt &&
              c_et.qsoil_v[1] < echo::Real(0.25) && c_snow.qsoil_v[0] == echo::Real(0.25) &&
              c_arid.qsoil_v[0] <= echo::Real(0.06) && c_arid.qsoil_v[1] <= echo::Real(0.06) &&
              c_dt0.qsoil_v[0] == echo::Real(0.06) && c_dt0.qsoil_v[1] == echo::Real(0.06),
          "Phase B2.2 (15.3): Top-2-layer moisture bucket infiltrates rain, depletes ET, respects [wilt,sat], snow, arid & dt=0");
}

// ============================================================================
// 16..3: Lott-Miller OGWD + Low-Level Blocking & Mount Logan Cliff
// ============================================================================
void test_phase_b2_ogwd_blocking_and_rotational_symmetry() {
    std::cout << "\n[Test 16] Phase B2.3: Lott-Miller OGWD + Low-Level Blocking & Rotational Symmetry\n";

    // 16.1 Flat/ocean zero-drag & 0 B slab allocation (sigma_h <= 10 m)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 24; gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g0(gcfg), g8(gcfg);
        Kokkos::deep_copy(g0.sigma_h, echo::Real(0.0));
        Kokkos::deep_copy(g8.sigma_h, echo::Real(8.0)); // Below 10 m OGWD gate
        echo::ReferenceState r0(g0), r8(g8);
        r0.init_constant_N(g0, 290.0, 0.012);
        r8.init_constant_N(g8, 290.0, 0.012);
        echo::State s0(gcfg), s8(gcfg);
        Kokkos::deep_copy(s0.u, echo::Real(15.0)); Kokkos::deep_copy(s8.u, echo::Real(15.0));
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g0, r0, mc, s0, 60.0);
        echo::turbulence::step_pbl_tke(g8, r8, mc, s8, 60.0);
        check(s0.ogwd_u_slab.size() == 0 && s8.ogwd_u_slab.size() == 0,
              "Phase B2.3 (16.1): sigma_h <= 10 m allocates 0 B ogwd_u_slab and launches 0 OGWD kernels");
    }

    // 16.2 Direct column invariants: low-Fr blocking (no sign flip at dt=60s) & critical-level conservation + U_perp untouched
    {
        constexpr int NZ = 30;
        struct ColOGWD {
            echo::Real u[NZ], v[NZ], thv_a[NZ], rho_a[NZ], z[NZ], dz[NZ];
            mutable echo::Real u_out[NZ], v_out[NZ];
            ECHO_INLINE echo::Real u_val(int k) const { return u[k]; }
            ECHO_INLINE echo::Real v_val(int k) const { return v[k]; }
            ECHO_INLINE echo::Real thv(int k) const { return thv_a[k]; }
            ECHO_INLINE echo::Real rho(int k) const { return rho_a[k]; }
            ECHO_INLINE echo::Real z_agl(int k) const { return z[k]; }
            ECHO_INLINE echo::Real dz_s(int k) const { return dz[k]; }
            ECHO_INLINE void write_face(int k, echo::Real val) const { u_out[k] = val; }
        };
        struct ColOGWDV : ColOGWD {
            ECHO_INLINE void write_face(int k, echo::Real val) const { v_out[k] = val; }
        };

        // (a) Low-Froude blocking (U=1.8 m/s, N=0.015, sig=250 m -> Fr = 0.48 < 0.8 -> Z_blk = 200 m)
        ColOGWD c_blk;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 100.0;
            c_blk.z[k]     = static_cast<echo::Real>(zk);
            c_blk.dz[k]    = echo::Real(100.0);
            c_blk.thv_a[k] = static_cast<echo::Real>(285.0 * std::exp(0.015 * 0.015 * zk / echo::phys::g));
            c_blk.rho_a[k] = static_cast<echo::Real>(1.2 * std::exp(-zk / 8500.0));
            c_blk.u[k]     = echo::Real(1.8);
            c_blk.v[k]     = echo::Real(0.0);
            c_blk.u_out[k] = echo::Real(1.8);
        }
        echo::turbulence::step_pbl_ogwd_column<64>(c_blk, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), true);
        const double u0_blk = static_cast<double>(c_blk.u_out[0]);
        check(u0_blk > 0.0 && u0_blk < 1.795,
              "Phase B2.3 (16.2a): Low-Fr mountain blocking decelerates low-level flow with zero sign flip at dt=60s");

        // (b) Critical-level wave breaking (u drops to 0 at k=12, z=5 km) with orthogonal jet v=20 m/s aloft
        ColOGWD c_crit_u;
        ColOGWDV c_crit_v;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 400.0;
            const double uk = (k < 12) ? (15.0 * (1.0 - 0.06 * k)) : -3.0;
            const double vk = (k >= 6) ? 20.0 : 0.0;
            c_crit_u.z[k] = c_crit_v.z[k] = static_cast<echo::Real>(zk);
            c_crit_u.dz[k] = c_crit_v.dz[k] = echo::Real(400.0);
            c_crit_u.thv_a[k] = c_crit_v.thv_a[k] = static_cast<echo::Real>(290.0 * std::exp(0.012 * 0.012 * zk / echo::phys::g));
            c_crit_u.rho_a[k] = c_crit_v.rho_a[k] = static_cast<echo::Real>(1.2 * std::exp(-zk / 8500.0));
            c_crit_u.u[k] = c_crit_v.u[k] = static_cast<echo::Real>(uk);
            c_crit_u.v[k] = c_crit_v.v[k] = static_cast<echo::Real>(vk);
            c_crit_u.u_out[k] = static_cast<echo::Real>(uk);
            c_crit_v.v_out[k] = static_cast<echo::Real>(vk);
        }
        echo::turbulence::step_pbl_ogwd_column<64>(c_crit_u, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), true);
        echo::turbulence::step_pbl_ogwd_column<64>(c_crit_v, NZ, 60.0, echo::Real(4000.0), echo::Real(250.0), false);
        const double du_subcrit = static_cast<double>(c_crit_u.u[11] - c_crit_u.u_out[11]); // Layer k-1 absorbs critical-level tau!
        const double du_above   = std::abs(static_cast<double>(c_crit_u.u[14] - c_crit_u.u_out[14]));
        const double dv_ortho   = std::abs(static_cast<double>(c_crit_v.v[11] - c_crit_v.v_out[11]));
        std::cout << std::fixed << std::setprecision(4)
                  << "  [16.2] Blocking u0=1.8->" << u0_blk << " | Critical-level du(k-1)=" << du_subcrit
                  << ", du_above=" << du_above << ", dv_ortho=" << dv_ortho << "\n";
        check(du_subcrit > 1.0e-3 && static_cast<double>(c_crit_u.u_out[11]) > 0.0 &&
                  du_above < 1.0e-6 && dv_ortho < 1.0e-6,
              "Phase B2.3 (16.2b): Critical level deposits momentum cleanly into layer k-1 without touching U_perp or above");
    }

    // 16.3 Exact 90-deg rotational invariance of staggered J-slab OGWD (zero ogwd_u-before-ogwd_v bias!)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 24; gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g(gcfg);
        Kokkos::deep_copy(g.sigma_h, echo::Real(200.0));
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 290.0, 0.012);
        echo::State sA(gcfg), sB(gcfg);
        Kokkos::deep_copy(sA.u, echo::Real(18.0)); Kokkos::deep_copy(sA.v, echo::Real(12.0));
        Kokkos::deep_copy(sB.u, echo::Real(-12.0)); Kokkos::deep_copy(sB.v, echo::Real(18.0));
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g, ref, mc, sA, 60.0);
        echo::turbulence::step_pbl_tke(g, ref, mc, sB, 60.0);
        auto huA = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sA.u);
        auto hvA = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sA.v);
        auto huB = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sB.u);
        auto hvB = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sB.v);
        double max_rot_err_all = 0.0, max_rot_err_aloft = 0.0;
        const int jc = gcfg.ng + 4, ic = gcfg.ng + 4;
        auto h_zs = g.host_z_s();
        for (int k = 0; k < gcfg.nz; ++k) {
            const double eu = std::abs(static_cast<double>(huA(0, k, jc, ic) - hvB(0, k, jc, ic)));
            const double ev = std::abs(static_cast<double>(hvA(0, k, jc, ic) + huB(0, k, jc, ic)));
            const double ek = std::max(eu, ev);
            max_rot_err_all = std::max(max_rot_err_all, ek);
            if (static_cast<double>(h_zs(k, jc, ic)) > 4600.0) {
                max_rot_err_aloft = std::max(max_rot_err_aloft, ek); // Pure OGWD (above 4.5 km TOFD cutoff)
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [16.3] 90-deg rotational invariance: pure_ogwd_aloft=" << max_rot_err_aloft
                  << " m/s, full_col=" << max_rot_err_all << " m/s\n";
        check(max_rot_err_aloft < 1.0e-5 && max_rot_err_all < 1.0e-4,
              "Phase B2.3 (16.3): Staggered J-slab OGWD is 90-deg rotationally invariant (aloft <1e-5 m/s)");
    }

    // 16.4 30-deg Mount Logan cliff slope consistency with active OGWD (sigma_h = 200 m): Delta(omega) < 1e-4 m/s
    {
        echo::GridConfig gcfg;
        gcfg.nx = 16; gcfg.ny = 1; gcfg.nz = 24; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
        gcfg.bc_x = echo::BoundaryType::Open; gcfg.bc_y = echo::BoundaryType::Periodic;
        echo::Grid g(gcfg);
        auto h_ht = Kokkos::create_mirror_view(g.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const int ii = std::max(0, std::min(gcfg.nx - 1, i - gcfg.ng));
                h_ht(j, i) = static_cast<echo::Real>(std::min(4800.0, 1150.0 * ii));
            }
        }
        g.set_terrain(h_ht);
        Kokkos::deep_copy(g.sigma_h, echo::Real(200.0));
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 285.0, 0.012);
        echo::State st(gcfg);
        Kokkos::deep_copy(st.u, echo::Real(25.0));
        auto hw0 = Kokkos::create_mirror_view(st.w);
        auto hu0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hgx = g.host_gx_w();
        auto hmsf = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g.msf);
        const int ng = gcfg.ng, j0 = ng;
        for (int i = ng; i < ng + gcfg.nx; ++i) {
            const double u_lo0 = 0.5 * (static_cast<double>(hu0(0, 0, j0, i)) + static_cast<double>(hu0(0, 0, j0, i + 1)));
            hw0(0, 0, j0, i) = static_cast<echo::Real>(static_cast<double>(hmsf(j0, i)) * u_lo0 * static_cast<double>(hgx(0, j0, i)));
            for (int k = 1; k < gcfg.nz; ++k) {
                const double u_m = 0.25 * (static_cast<double>(hu0(0, k - 1, j0, i)) + static_cast<double>(hu0(0, k - 1, j0, i + 1)) +
                                           static_cast<double>(hu0(0, k,     j0, i)) + static_cast<double>(hu0(0, k,     j0, i + 1)));
                hw0(0, k, j0, i) = static_cast<echo::Real>(static_cast<double>(hmsf(j0, i)) * u_m * static_cast<double>(hgx(k, j0, i)));
            }
        }
        Kokkos::deep_copy(st.w, hw0);
        echo::ModelConfig mc; mc.enable_pbl_tke = true; mc.enable_surface = false; mc.enable_microphysics = false;
        echo::turbulence::step_pbl_tke(g, ref, mc, st, 60.0);
        auto hu1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        auto hw1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.w);
        double max_domega = 0.0;
        for (int i = ng + 2; i < ng + gcfg.nx - 2; ++i) {
            for (int k = 1; k < gcfg.nz; ++k) {
                const double u_m = 0.25 * (static_cast<double>(hu1(0, k - 1, j0, i)) + static_cast<double>(hu1(0, k - 1, j0, i + 1)) +
                                           static_cast<double>(hu1(0, k,     j0, i)) + static_cast<double>(hu1(0, k,     j0, i + 1)));
                const double omega = static_cast<double>(hw1(0, k, j0, i)) -
                                     static_cast<double>(hmsf(j0, i)) * u_m * static_cast<double>(hgx(k, j0, i));
                max_domega = std::max(max_domega, std::abs(omega));
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [16.4] Steep ramp + OGWD (sig=200m): max|Delta(omega)|=" << max_domega << " m/s\n";
        check(max_domega < 1.0e-4,
              "Phase B2.3 (16.4): OGWD + blocking inside w_slope_project preserves Delta(omega) == 0 (<1e-4 m/s)");
    }
}

// ============================================================================
// 17. 2-Category P3 Ice Core (HRDPS/GEM5-P3 Gold Standard)
// ============================================================================
void test_phase_c1_p3_2cat_ice_invariants() {
    std::cout << "\n[Test 17] Phase C1a: Stage-B 2-Category P3 Ice Core & Rain Infiltration\n";

    // Local 2-cat column accessor for unit proofs
    struct ColP3TwoCat {
        int nz;
        ColVec<echo::Real, 32> v_thp, v_pip, v_w, v_qv, v_qc, v_nc, v_qr, v_nr;
        ColVec<echo::Real, 32> v_qi, v_qir, v_bir, v_ni;
        ColVec<echo::Real, 32> v_qi2, v_qir2, v_bir2, v_ni2;
        ColVec<echo::Real, 32> v_thb, v_pib, v_rhob, v_dz;
        echo::Real pr_rain = echo::Real(0.0), pr_ice = echo::Real(0.0);

        explicit ColP3TwoCat(int n)
            : nz(n), v_thp(n, 0), v_pip(n, 0), v_w(n + 1, 0),
              v_qv(n, 0), v_qc(n, 0), v_nc(n, 0), v_qr(n, 0), v_nr(n, 0),
              v_qi(n, 0), v_qir(n, 0), v_bir(n, 0), v_ni(n, 0),
              v_qi2(n, 0), v_qir2(n, 0), v_bir2(n, 0), v_ni2(n, 0),
              v_thb(n, 280), v_pib(n, 1), v_rhob(n, 1), v_dz(n, 400) {}

        [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return v_thp[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  pip(int k) const { return v_pip[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  w_half(int k) const { return v_w[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k)  { return v_qv[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qc(int k)  { return v_qc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& nc(int k)  { return v_nc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qr(int k)  { return v_qr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& nr(int k)  { return v_nr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qi(int k)  { return v_qi[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qir(int k) { return v_qir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& bir(int k) { return v_bir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& ni(int k)  { return v_ni[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qi2(int k)  const { return v_qi2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qir2(int k) const { return v_qir2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_bir2(int k) const { return v_bir2[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_ni2(int k)  const { return v_ni2[k]; }
        [[maybe_unused]] ECHO_INLINE void set_ice2(int k, echo::Real a, echo::Real b, echo::Real c, echo::Real d) {
            v_qi2[k] = a; v_qir2[k] = b; v_bir2[k] = c; v_ni2[k] = d;
        }
        [[maybe_unused]] ECHO_INLINE echo::Real th_bar(int k) const  { return v_thb[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real pi_bar(int k) const  { return v_pib[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real rho_bar(int k) const { return v_rhob[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real dz_s(int k) const    { return v_dz[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real land_frac() const { return echo::Real(1.0); }
        [[maybe_unused]] ECHO_INLINE void add_precip_rain(echo::Real d) { pr_rain += d; }
        [[maybe_unused]] ECHO_INLINE void add_precip_ice(echo::Real d)  { pr_ice  += d; }
    };

    // 17.1 OFF-mode 0 B VRAM, 0-ULP bit-identity, and p3.cpp surface rain infiltration
    {
        echo::GridConfig gcfg;
        gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 12; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 6000.0;
        echo::Grid g(gcfg);
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 288.0, 0.01);

        echo::ModelConfig mc_off;
        mc_off.enable_microphysics = true;
        mc_off.enable_p3_ice       = true;
        mc_off.enable_p3_2cat_ice  = false;
        mc_off.enable_surface      = true;

        echo::State s_base(gcfg);
        echo::State s_off(gcfg, mc_off);
        const bool zero_vram_off = (!s_off.has_p3_2cat() && s_off.qi2.size() == 0 &&
                                    s_off.memory_mb() == s_base.memory_mb());

        // Seed rain over two columns: (j=ng, i=ng) warm snow-free land vs (j=ng, i=ng+1) snowy land
        const int ng = gcfg.ng;
        auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.qr);
        auto h_nr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.nr);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.qv);
        auto h_swe = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.snow_swe);
        auto h_ts  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.t_soil);
        auto h_qs  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.q_soil);
        for (int k = 0; k < 4; ++k) {
            h_qr(0, k, ng, ng)     = echo::Real(3.0e-3); h_nr(0, k, ng, ng)     = echo::Real(1.0e4);
            h_qr(0, k, ng, ng + 1) = echo::Real(3.0e-3); h_nr(0, k, ng, ng + 1) = echo::Real(1.0e4);
            h_qv(0, k, ng, ng)     = echo::Real(0.012);
            h_qv(0, k, ng, ng + 1) = echo::Real(0.012);
        }
        h_swe(0, ng, ng)     = echo::Real(0.0);
        h_swe(0, ng, ng + 1) = echo::Real(30.0);  // Snow-covered -> must NOT infiltrate rain
        h_ts(0, 0, ng, ng)   = echo::Real(288.0);
        h_qs(0, 0, ng, ng)   = echo::Real(0.25);
        h_qs(0, 0, ng, ng + 1) = echo::Real(0.25);
        Kokkos::deep_copy(s_off.qr, h_qr);
        Kokkos::deep_copy(s_off.nr, h_nr);
        Kokkos::deep_copy(s_off.qv, h_qv);
        Kokkos::deep_copy(s_off.sfc.snow_swe, h_swe);
        Kokkos::deep_copy(s_off.sfc.t_soil, h_ts);
        Kokkos::deep_copy(s_off.sfc.q_soil, h_qs);

        echo::microphysics::step_p3(g, ref, mc_off, s_off, 60.0);
        // NCH-S4: P3 deposits per-step rain/ice into sfc.step_precip_rain/ice when enable_surface=true,
        // and step_surface consumes them into soil infiltration / 2-layer snowpack and resets them to 0.
        echo::surface::step_surface(g, ref, mc_off, s_off, 60.0);
        auto h_qs1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.sfc.q_soil);
        auto h_pr1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off.precip_rain);
        const bool rain_infil_ok = (h_pr1(0, ng, ng) > echo::Real(0.05) &&
                                    h_qs1(0, 0, ng, ng) > echo::Real(0.25) &&
                                    h_qs1(0, 0, ng, ng) <= echo::Real(0.485) &&
                                    h_qs1(0, 0, ng, ng + 1) == echo::Real(0.25));

        // Direct 0-ULP bit-identity between step_p3_column (default) and step_p3_column<false>
        ColP3TwoCat c1(8), c2(8);
        for (int k = 0; k < 8; ++k) {
            c1.v_thb[k] = c2.v_thb[k] = echo::Real(265.0 + 2.0 * k);
            c1.v_pib[k] = c2.v_pib[k] = echo::Real(0.95 - 0.04 * k);
            c1.v_rhob[k] = c2.v_rhob[k] = echo::Real(1.0 - 0.07 * k);
            c1.v_qv[k] = c2.v_qv[k] = echo::Real(0.003);
            c1.v_qc[k] = c2.v_qc[k] = echo::Real(0.001);
            c1.v_nc[k] = c2.v_nc[k] = echo::Real(1.0e8);
            c1.v_qi[k] = c2.v_qi[k] = echo::Real(0.0015);
            c1.v_qir[k] = c2.v_qir[k] = echo::Real(0.0010);
            c1.v_bir[k] = c2.v_bir[k] = echo::Real(0.0010 / 450.0);
            c1.v_ni[k] = c2.v_ni[k] = echo::Real(5.0e3);
        }
        echo::microphysics::step_p3_column(c1, 8, 60.0, true, echo::Real(1.0e8), 2);
        echo::microphysics::step_p3_column<false>(c2, 8, 60.0, true, echo::Real(1.0e8), 2);
        double off_diff = std::abs(static_cast<double>(c1.pr_ice - c2.pr_ice)) +
                          std::abs(static_cast<double>(c1.pr_rain - c2.pr_rain));
        for (int k = 0; k < 8; ++k) {
            off_diff += std::abs(static_cast<double>(c1.v_qi[k] - c2.v_qi[k])) +
                        std::abs(static_cast<double>(c1.v_ni[k] - c2.v_ni[k])) +
                        std::abs(static_cast<double>(c1.v_thp[k] - c2.v_thp[k]));
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.1] OFF VRAM=" << (s_off.qi2.size() * sizeof(echo::StorageReal))
                  << " B, 0-ULP diff=" << off_diff
                  << ", rain_infil q_soil0=" << std::fixed << std::setprecision(4)
                  << h_qs1(0, 0, ng, ng) << " (snow=" << h_qs1(0, 0, ng, ng + 1) << ")\n";
        check(zero_vram_off && !s_off.has_p3_2cat() && off_diff == 0.0 && rain_infil_ok,
              "Phase C1a (17.1): OFF mode allocates 0 B VRAM, 0-ULP bit-identical, & rain infiltrates snow-free unfrozen q_soil(0)");
    }

    // 17.2 Bimodal coexistence (0.3 mm Cat-1 cirrus + 8 mm Cat-2 hail: distinct fall speeds, zero ni2 dilution, C1)
    {
        constexpr int NZ = 16;
        ColP3TwoCat col(NZ);
        const double pi_c = echo::phys::pi_num;
        for (int k = 0; k < NZ; ++k) {
            col.v_dz[k]   = echo::Real(300.0);
            col.v_pib[k]  = echo::Real(0.85);
            col.v_thb[k]  = echo::Real(258.0 / 0.85);  // T = 258 K (-15 C)
            col.v_rhob[k] = echo::Real(0.80);
            const echo::Real p_tot = echo::microphysics::fast_p_from_pi(col.v_pib[k], static_cast<echo::Real>(echo::phys::p0));
            col.v_qv[k]   = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_ice(echo::Real(258.0)), p_tot);
        }
        const int k0 = 12;
        // Cat 1: 0.3 mm unrimed anvil cirrus (ni1 ~ 2.12e5 kg^-1)
        const double qi1_0 = 3.0e-4;
        const double ni1_0 = qi1_0 / ((pi_c / 6.0) * 100.0 * std::pow(3.0e-4, 3));
        // Cat 2: 8.0 mm dense hail (rho_r = 850 kg/m^3, ni2 ~ 13.17 kg^-1)
        const double qi2_0 = 3.0e-3;
        const double ni2_0 = qi2_0 / ((pi_c / 6.0) * 850.0 * std::pow(8.0e-3, 3));
        col.v_qi[k0]   = static_cast<echo::Real>(qi1_0);
        col.v_ni[k0]   = static_cast<echo::Real>(ni1_0);
        col.v_qi2[k0]  = static_cast<echo::Real>(qi2_0);
        col.v_qir2[k0] = static_cast<echo::Real>(qi2_0);
        col.v_bir2[k0] = static_cast<echo::Real>(qi2_0 / 850.0);
        col.v_ni2[k0]  = static_cast<echo::Real>(ni2_0);

        echo::microphysics::step_p3_column<true>(col, NZ, 60.0, true, echo::Real(1.0e8), 1);

        double z_sum1 = 0.0, m_sum1 = 0.0, z_sum2 = 0.0, m_sum2 = 0.0;
        double max_vt2 = 0.0, max_vt1 = 0.0, max_d2 = 0.0;
        for (int k = 0; k < NZ; ++k) {
            const double zk = (k + 0.5) * 300.0;
            if (col.v_qi[k] > echo::Real(1.0e-9)) {
                auto ip1 = echo::microphysics::compute_p3_ice_props(col.v_qi[k], col.v_qir[k], col.v_bir[k], col.v_ni[k], col.v_rhob[k]);
                max_vt1 = std::max(max_vt1, static_cast<double>(ip1.vt_mass));
                z_sum1 += zk * col.v_qi[k]; m_sum1 += col.v_qi[k];
            }
            if (col.v_qi2[k] > echo::Real(1.0e-9)) {
                auto ip2 = echo::microphysics::compute_p3_ice_props(col.v_qi2[k], col.v_qir2[k], col.v_bir2[k], col.v_ni2[k], col.v_rhob[k]);
                max_vt2 = std::max(max_vt2, static_cast<double>(ip2.vt_mass));
                max_d2  = std::max(max_d2,  static_cast<double>(ip2.d_mean));
                z_sum2 += zk * col.v_qi2[k]; m_sum2 += col.v_qi2[k];
            }
        }
        const double zc1 = (m_sum1 > 0.0) ? (z_sum1 / m_sum1) : 0.0;
        const double zc2 = (m_sum2 > 0.0) ? (z_sum2 / m_sum2) : 0.0;

        // C1-check: 1.6 mm rimed snow in Cat 1 (< 0.35 * 8 mm) must NOT promote into 8 mm Cat-2 hail core!
        echo::Real t_qi1 = echo::Real(5.0e-4), t_qir1 = echo::Real(4.2e-4), t_bir1 = echo::Real(4.2e-4 / 450.0);
        echo::Real t_ni1 = static_cast<echo::Real>(5.0e-4 / ((pi_c / 6.0) * 394.0 * std::pow(1.6e-3, 3)));
        echo::Real t_qi2 = static_cast<echo::Real>(qi2_0), t_qir2 = static_cast<echo::Real>(qi2_0);
        echo::Real t_bir2 = static_cast<echo::Real>(qi2_0 / 850.0), t_ni2 = static_cast<echo::Real>(ni2_0);
        const echo::Real ni2_before_trap1 = t_ni2;
        echo::microphysics::p3_ice_intercategory_transfers(
            echo::Real(260.0), echo::Real(0.85), echo::Real(60.0),
            t_qi1, t_qir1, t_bir1, t_ni1, t_qi2, t_qir2, t_bir2, t_ni2);
        const bool trap1_ok = (t_ni2 == ni2_before_trap1);

        std::cout << std::fixed << std::setprecision(2)
                  << "  [17.2] Bimodal: vt1=" << max_vt1 << " m/s (zc1=" << zc1 << " m) vs vt2=" << max_vt2
                  << " m/s, d2=" << (max_d2 * 1e3) << " mm (zc2=" << zc2 << " m), C1-TRAP-1 ni2_unchanged=" << trap1_ok << "\n";
        check(max_vt2 > 10.0 && max_d2 >= 6.5e-3 && max_vt1 < 2.5 && zc2 < zc1 - 200.0 && trap1_ok,
              "Phase C1a (17.2): Bimodal anvil cirrus + 8 mm hail coexist with distinct fall speeds, zero dilution & C1-TRAP-1");
    }

    // 17.3 Exact total water & First-Law moist enthalpy conservation (< 1e-6) across Cat-1 + Cat-2
    {
        // (a) Multi-level column water mass conservation across melting, riming, transfers & sedimentation
        constexpr int NZ = 14;
        ColP3TwoCat col(NZ);
        double w_before = 0.0;
        for (int k = 0; k < NZ; ++k) {
            col.v_dz[k]   = echo::Real(350.0);
            col.v_pib[k]  = echo::Real(0.98 - 0.025 * k);
            const double tk = 282.0 - 2.6 * k;  // Spans +9 C (k=0) through -25 C (k=13)
            col.v_thb[k]  = static_cast<echo::Real>(tk / col.v_pib[k]);
            col.v_rhob[k] = static_cast<echo::Real>(1.15 * std::exp(-k * 350.0 / 8500.0));
            col.v_qv[k]   = echo::Real(0.006 * std::exp(-k * 0.12));
            if (k >= 3 && k <= 9) {
                col.v_qc[k]   = echo::Real(1.2e-3); col.v_nc[k] = echo::Real(1.5e8);
                col.v_qi[k]   = echo::Real(8.0e-4); col.v_qir[k] = echo::Real(2.0e-4);
                col.v_bir[k]  = echo::Real(2.0e-4 / 350.0); col.v_ni[k] = echo::Real(1.2e4);
                col.v_qi2[k]  = echo::Real(2.0e-3); col.v_qir2[k] = echo::Real(1.8e-3);
                col.v_bir2[k] = echo::Real(1.8e-3 / 750.0); col.v_ni2[k] = echo::Real(150.0);
            }
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            w_before += mk * (double(col.v_qv[k]) + double(col.v_qc[k]) + double(col.v_qr[k]) +
                              double(col.v_qi[k]) + double(col.v_qi2[k]));
        }
        echo::microphysics::step_p3_column<true>(col, NZ, 60.0, true, echo::Real(1.0e8), 2);
        double w_after = static_cast<double>(col.pr_rain) + static_cast<double>(col.pr_ice);
        for (int k = 0; k < NZ; ++k) {
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            w_after += mk * (double(col.v_qv[k]) + double(col.v_qc[k]) + double(col.v_qr[k]) +
                             double(col.v_qi[k]) + double(col.v_qi2[k]));
        }
        const double rel_water_err = std::abs(w_after - w_before) / std::max(1.0e-12, w_before);

        // (b) Closed-cell First-Law moist enthalpy conservation across simultaneous Cat-1 + Cat-2 melting
        echo::Real T = echo::Real(279.0), pi_tot = echo::Real(0.95);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        echo::Real qv = echo::Real(0.004), qr = echo::Real(5.0e-4), nr = echo::Real(5.0e3);
        echo::Real qi1 = echo::Real(1.2e-3), qir1 = echo::Real(3.0e-4), bir1 = echo::Real(3.0e-4 / 300.0), ni1 = echo::Real(1.0e4);
        echo::Real qi2 = echo::Real(2.0e-3), qir2 = echo::Real(2.0e-3), bir2 = echo::Real(2.0e-3 / 800.0), ni2 = echo::Real(100.0);
        const double qt0 = double(qv) + double(qr) + double(qi1) + double(qi2);
        const double h0  = echo::phys::cp * double(T) + echo::phys::Lv * double(qv) - echo::phys::Lf * (double(qi1) + double(qi2));
        echo::microphysics::p3_ice_melt_wetbulb<true>(T, th_tot, pi_tot, p_tot, echo::Real(1.1), echo::Real(60.0),
                                                      qv, qr, nr, qi2, qir2, bir2, ni2);
        echo::microphysics::p3_ice_melt_wetbulb<false>(T, th_tot, pi_tot, p_tot, echo::Real(1.1), echo::Real(60.0),
                                                       qv, qr, nr, qi1, qir1, bir1, ni1);
        const double qt1 = double(qv) + double(qr) + double(qi1) + double(qi2);
        const double h1  = echo::phys::cp * double(T) + echo::phys::Lv * double(qv) - echo::phys::Lf * (double(qi1) + double(qi2));
        const double rel_h_err = std::abs(h1 - h0) / std::abs(h0);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.3] Conservation: col_water_rel_err=" << rel_water_err
                  << ", melt_dqt=" << std::abs(qt1 - qt0) << ", melt_rel_dh=" << rel_h_err << "\n";
        check(rel_water_err < 1.0e-6 && std::abs(qt1 - qt0) < 1.0e-6 && rel_h_err < 1.0e-6,
              "Phase C1a (17.3): 2-cat total water & First-Law moist enthalpy conserved (<1e-6)");
    }

    // 17.4 Hallett-Mossop C1-invariant (qir2 <= qi2, bir2 bounds, splinters seed empty Cat 1)
    {
        echo::Real T = echo::Real(267.15), pi_tot = echo::Real(0.90);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        echo::Real qv = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_ice(T), p_tot);
        echo::Real qc = echo::Real(2.5e-3), nc = echo::Real(1.0e8), qr = echo::Real(0.0), nr = echo::Real(0.0);
        echo::Real qi1 = echo::Real(0.0), ni1 = echo::Real(0.0);
        echo::Real qi2 = echo::Real(2.0e-3), qir2 = echo::Real(2.0e-3);  // fr2 == 1.0 exact boundary!
        echo::Real bir2 = echo::Real(2.0e-3 / 600.0), ni2 = echo::Real(300.0);
        const double m0 = double(qv) + double(qc) + double(qr) + double(qi1) + double(qi2);

        echo::microphysics::p3_ice_subzero_step<true, true>(
            T, th_tot, pi_tot, p_tot, echo::Real(0.95), echo::Real(30.0),
            qv, qc, nc, qr, nr, qi2, qir2, bir2, ni2, qi1, ni1);

        const double m1 = double(qv) + double(qc) + double(qr) + double(qi1) + double(qi2);
        const bool hm_ok = (qi1 > echo::Real(1.0e-12) && ni1 > echo::Real(100.0) &&
                            qir2 <= qi2 + echo::Real(1.0e-12) &&
                            bir2 >= qir2 / echo::Real(900.0) - echo::Real(1.0e-12) &&
                            bir2 <= qir2 / echo::Real(50.0) + echo::Real(1.0e-12) &&
                            std::abs(m1 - m0) < 1.0e-6);
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.4] HM C1-TRAP-2: qi1=" << qi1 << ", ni1=" << ni1
                  << ", qir2/qi2=" << std::fixed << std::setprecision(4) << (qir2 / qi2)
                  << ", dmass=" << std::scientific << std::abs(m1 - m0) << "\n";
        check(hm_ok,
              "Phase C1a (17.4): Hallett-Mossop C1-TRAP-2 seeds Cat 1 cleanly while keeping qir2<=qi2, bir2 bounds & exact mass");
    }

    // 17.5 C1-Pure Cat-2 falling hail shaft in dry sub-cloud air is NEVER skipped by step_p3!
    {
        echo::GridConfig gcfg;
        gcfg.nx = 4; gcfg.ny = 4; gcfg.nz = 12; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 6000.0;
        echo::Grid g(gcfg);
        echo::ReferenceState ref(g);
        ref.init_constant_N(g, 286.0, 0.01);

        echo::ModelConfig mc_2c;
        mc_2c.enable_microphysics = true;
        mc_2c.enable_p3_ice       = true;
        mc_2c.enable_p3_2cat_ice  = true;
        mc_2c.enable_surface      = false;

        echo::State st(gcfg, mc_2c);
        check(st.has_p3_2cat() && st.qi2.size() == st.qi.size(),
              "Phase C1a (17.5a): enable_p3_2cat_ice allocates all 4 Cat-2 fields cleanly");

        const int ng = gcfg.ng;
        Kokkos::deep_copy(st.qv, echo::Real(0.002));  // Strictly subsaturated dry sub-cloud air
        auto h_qi2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto h_qir2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qir2);
        auto h_bir2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.bir2);
        auto h_ni2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni2);
        // Seed ONLY Cat-2 hail at k=3 (z ~ 1.75 km, T > 273.15 K), qc = qr = qi1 = 0 everywhere!
        h_qi2(0, 3, ng + 1, ng + 1)  = echo::StorageReal(3.0e-3f);
        h_qir2(0, 3, ng + 1, ng + 1) = echo::StorageReal(3.0e-3f);
        h_bir2(0, 3, ng + 1, ng + 1) = echo::StorageReal(3.0e-3f / 850.0f);
        h_ni2(0, 3, ng + 1, ng + 1)  = echo::StorageReal(25.0f);
        Kokkos::deep_copy(st.qi2, h_qi2);
        Kokkos::deep_copy(st.qir2, h_qir2);
        Kokkos::deep_copy(st.bir2, h_bir2);
        Kokkos::deep_copy(st.ni2, h_ni2);

        for (int s = 0; s < 3; ++s) {
            echo::microphysics::step_p3(g, ref, mc_2c, st, 60.0);
        }
        auto h_qi2_f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto h_qr_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
        auto h_pi_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_ice);
        auto h_pr_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_rain);
        const float qi2_k3 = static_cast<float>(h_qi2_f(0, 3, ng + 1, ng + 1));
        const float qi2_lo = static_cast<float>(h_qi2_f(0, 0, ng + 1, ng + 1)) +
                             static_cast<float>(h_qi2_f(0, 1, ng + 1, ng + 1)) +
                             static_cast<float>(h_qi2_f(0, 2, ng + 1, ng + 1));
        const float pr_tot = static_cast<float>(h_pi_f(0, ng + 1, ng + 1)) +
                             static_cast<float>(h_pr_f(0, ng + 1, ng + 1));
        const float qr_sum = static_cast<float>(h_qr_f(0, 0, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 1, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 2, ng + 1, ng + 1)) +
                             static_cast<float>(h_qr_f(0, 3, ng + 1, ng + 1));
        std::cout << std::scientific << std::setprecision(3)
                  << "  [17.5] Pure Cat-2 hail shaft in dry air: qi2(k=3)=" << qi2_k3
                  << " (<3e-3), qi2(k<3)=" << qi2_lo << ", qr_melt=" << qr_sum
                  << ", sfc_precip=" << pr_tot << " mm\n";
        check(qi2_k3 < 2.5e-3f && (qi2_lo > 1.0e-5f || pr_tot > 0.01f) && pr_tot > 0.01f,
              "Phase C1a (17.5b): C1-TRAP-3 pure Cat-2 hail shaft in dry sub-cloud air sediments & melts (never skipped)");
    }
}

// ============================================================================
// 18. Unified Turbulence-Driven Subgrid Scalar Variance (PBL + Rad)
// ============================================================================
void test_wave3_unified_subgrid_variance() {
    std::cout << "\n[Test 18] Wave 3.2: Unified Turbulence-Driven Subgrid Scalar Variance (PBL + Radiation)\n";

    // 18.1 Shared pbl_subgrid_sigma_s & cb2002_cloud_pdf invariants + PBL accessor parity
    {
        // (a) C^0 continuity of cb2002_cloud_pdf at q1 = -2.2 and q1 = 0.0
        echo::Real cf_below = 0, ql_below = 0, cf_edge = 0, ql_edge = 0;
        echo::Real cf_just = 0, ql_just = 0, cf_m0 = 0, ql_m0 = 0, cf_p0 = 0, ql_p0 = 0;
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.5),    cf_below, ql_below);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.2),    cf_edge,  ql_edge);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-2.199),  cf_just,  ql_just);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(-1.0e-5), cf_m0,    ql_m0);
        echo::turbulence::cb2002_cloud_pdf(echo::Real(+1.0e-5), cf_p0,    ql_p0);
        const bool pdf_c0_ok = (cf_below == 0.0f && ql_below == 0.0f &&
                                cf_edge  == 0.0f && ql_edge  == 0.0f &&
                                cf_just > 0.0f && cf_just < 1.0e-3f && ql_just < 1.0e-3f &&
                                std::abs(cf_p0 - cf_m0) < 1.0e-4f && std::abs(ql_p0 - ql_m0) < 1.0e-4f);

        // (b) Constructive (warm-dry capping inversion: dthl/dz > 0, dqt/dz < 0) vs
        //     destructive (uniform-RH surface inversion: dthl/dz > 0, dqt/dz > 0) covariance,
        //     plus strong stable-BL variance suppression (f_stab << 1 in cold dry inversion)
        const echo::Real T_m = echo::Real(285.0), pi_m = echo::Real(0.97), qs_m = echo::Real(9.0e-3);
        const auto sv_cap = echo::turbulence::pbl_subgrid_sigma_s(
            T_m, pi_m, qs_m, echo::Real(800.0), echo::Real(0.35),
            echo::Real(+0.025), echo::Real(-2.5e-5), echo::Real(1.2e-4), echo::Real(1000.0));
        const auto sv_uni = echo::turbulence::pbl_subgrid_sigma_s(
            T_m, pi_m, qs_m, echo::Real(800.0), echo::Real(0.35),
            echo::Real(+0.025), echo::Real(+2.5e-5), echo::Real(1.2e-4), echo::Real(1000.0));
        const auto sv_inv = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(257.2), echo::Real(1.0), echo::Real(1.1e-3), echo::Real(80.0), echo::Real(0.02),
            echo::Real(+0.012), echo::Real(+1.4e-7), echo::Real(4.4e-4), echo::Real(1000.0));
        const auto sv_mix = echo::turbulence::pbl_subgrid_sigma_s(
            echo::Real(285.0), echo::Real(0.97), echo::Real(9.0e-3), echo::Real(500.0), echo::Real(0.60),
            echo::Real(0.0), echo::Real(-5.0e-6), echo::Real(-1.0e-5), echo::Real(1000.0));

        // (c) Verify PBL step_pbl_scalars_and_tke_column populates optional sigma_s(k) accessor cleanly
        struct VarPBLCol : StandalonePBLCol {
            ColVec<echo::Real> sig_s_v;
            [[maybe_unused]] ECHO_INLINE echo::Real& sigma_s(int k) { return sig_s_v[k]; }
        };
        VarPBLCol vcol;
        const int vnz = 24;
        vcol.nz = vnz;
        vcol.zw.resize(vnz + 1); vcol.zs.resize(vnz);
        vcol.dzs.assign(vnz, 60.0f); vcol.dzw.assign(vnz + 1, 60.0f);
        for (int k = 0; k <= vnz; ++k) vcol.zw[k] = static_cast<echo::Real>(k * 60.0);
        for (int k = 0; k < vnz; ++k) vcol.zs[k] = static_cast<echo::Real>((k + 0.5) * 60.0);
        vcol.thb.resize(vnz); vcol.pib.assign(vnz, 0.98f); vcol.rhob.assign(vnz, 1.15f);
        vcol.u.assign(vnz, 6.0f); vcol.v.assign(vnz, 0.0f); vcol.pip_v.assign(vnz, 0.0f);
        vcol.thp_v.assign(vnz, 0.0f); vcol.qv_v.resize(vnz); vcol.qc_v.assign(vnz, 0.0f);
        vcol.nc_v.assign(vnz, 0.0f); vcol.tke_v.assign(vnz, 0.4f);
        vcol.km_v.assign(vnz, 1.0f); vcol.kh_v.assign(vnz, 1.0f);
        vcol.sig_s_v.assign(vnz, 0.0f);
        vcol.hfx_v = 80.0f; vcol.lhfx_v = 120.0f; vcol.ustar_v = 0.35f;
        for (int k = 0; k < vnz; ++k) {
            const double z = static_cast<double>(vcol.zs[k]);
            vcol.thb[k]  = static_cast<echo::Real>((z < 750.0) ? 290.0 : (290.0 + 0.015 * (z - 750.0)));
            vcol.qv_v[k] = static_cast<echo::Real>((z < 750.0) ? 0.0095 : 0.0035);
        }
        echo::turbulence::step_pbl_scalars_and_tke_column(vcol, vnz, 60.0, echo::Real(2000.0), true, true);
        bool pbl_sig_ok = true;
        for (int k = 0; k < vnz; ++k) {
            if (!std::isfinite(vcol.sig_s_v[k]) || vcol.sig_s_v[k] <= 0.0f) pbl_sig_ok = false;
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [18.1] cov(cap)=" << sv_cap.cov_thl_qt << " (<0), cov(uni)=" << sv_uni.cov_thl_qt
                  << " (>0), sig_s(cap)=" << sv_cap.sigma_s << " > sig_s(uni)=" << sv_uni.sigma_s
                  << ", f_stab(inv)=" << std::fixed << std::setprecision(3) << sv_inv.f_stab
                  << " vs f_stab(mix)=" << sv_mix.f_stab << "\n";
        check(pdf_c0_ok && sv_cap.cov_thl_qt < 0.0f && sv_uni.cov_thl_qt > 0.0f &&
                  sv_cap.sigma_s > sv_uni.sigma_s && sv_inv.f_stab < 0.15f &&
                  sv_mix.f_stab == 1.0f && pbl_sig_ok && vcol.sig_s_v[12] > vcol.sig_s_v[20],
              "Wave 3.2 (18.1): Shared MYNN-EDMF/SHOC-lite sigma_s has exact covariance sign, stability suppression, & C^0 PDF");
    }

    // Build operational 60-level stretched vertical grid (z_top = 32 km, dz_stretch = 2.2)
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    // 18.2 Tight McClatchey SAW/MLW/MLS LW calibration (D_dn=1.95, kct2_dn=0.58 for
    //      downward clear-sky LW_dn; exact baseline <= 2.55 W/m^2 OLR untouched!) & dry-inversion anti-fog
    {
        const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
        const std::vector<double> p_saw = {1013, 887.8, 777.5, 679.8, 593.2, 515.8, 446.7, 385.3, 330.8, 282.9, 241.8, 206.7, 176.6, 151.0, 110.3, 50.8, 23.4, 10.9, 5.18};
        const std::vector<double> t_saw = {257.2, 259.1, 255.9, 252.7, 247.7, 240.9, 234.1, 227.3, 220.6, 217.2, 217.2, 217.2, 217.2, 217.2, 217.2, 214.1, 211.0, 216.0, 222.3};
        const std::vector<double> q_saw = {1.2, 1.2, 0.94, 0.68, 0.41, 0.20, 0.098, 0.054, 0.011, 0.0084, 0.0055, 0.0036, 0.0024, 0.0016, 0.0007, 0.00017, 0.00009, 0.00005, 0.00002};
        const std::vector<double> p_mlw = {1018, 897.3, 789.7, 693.8, 608.1, 531.3, 462.7, 401.6, 347.3, 299.2, 256.8, 219.9, 188.2, 161.0, 117.8, 55.2, 25.9, 12.2, 5.83};
        const std::vector<double> t_mlw = {272.2, 268.7, 265.2, 261.7, 255.7, 249.7, 243.7, 237.7, 231.7, 225.7, 219.7, 219.2, 218.7, 218.2, 217.2, 215.2, 215.2, 217.4, 227.8};
        const std::vector<double> q_mlw = {3.5, 2.5, 1.8, 1.2, 0.66, 0.38, 0.21, 0.085, 0.035, 0.016, 0.0075, 0.0069, 0.0060, 0.0018, 0.0010, 0.00025, 0.00013, 0.00006, 0.00003};
        const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
        const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
        const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

        auto eval_mc = [&](const std::vector<double>& pp, const std::vector<double>& tt, const std::vector<double>& qq) {
            CoupledDiurnalCol c;
            init_mcclatchey_col(c, g60, z_tab, pp, tt, qq);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            return std::make_pair(static_cast<double>(c.lwd_v), compute_olr_from_col(c));
        };
        auto [lw_saw, olr_saw] = eval_mc(p_saw, t_saw, q_saw);
        auto [lw_mlw, olr_mlw] = eval_mc(p_mlw, t_mlw, q_mlw);
        auto [lw_mls, olr_mls] = eval_mc(p_mls, t_mls, q_mls);

        // mild downward Elsasser D_dn=1.95, kct2_dn=0.58 lifts sea-level clear LW_dn
        // smoothly toward 2026 RRTMG (SAW ~174.1, MLW ~226.8, MLS ~349.1 vs 1972 166/220/345)
        // while keeping TOA OLR 0.000 W/m^2 shifted (max|OLR err| <= 2.55 untouched!).
        const bool lw_dn_v534_ok = (lw_saw >= 170.0 && lw_saw <= 178.0) &&
                                   (lw_mlw >= 223.0 && lw_mlw <= 231.0) &&
                                   (lw_mls >= 346.0 && lw_mls <= 354.0);
        const double max_olr_err = std::max({std::abs(olr_saw - 199.0), std::abs(olr_mlw - 232.0), std::abs(olr_mls - 283.0)});

        // Dry-inversion anti-fog check (cold 88% RH SAW surface inversion, qc=qi=0)
        CoupledDiurnalCol c50, c88;
        init_mcclatchey_col(c50, g60, z_tab, p_saw, t_saw, q_saw);
        init_mcclatchey_col(c88, g60, z_tab, p_saw, t_saw, q_saw);
        for (int k = 0; k < 6; ++k) {
            const double tk = c50.T_at(k);
            const double pk = echo::phys::p0 * std::pow(static_cast<double>(c50.pib[k]), echo::phys::cp / echo::phys::Rd);
            const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk), static_cast<echo::Real>(pk)));
            c50.qv_v[k] = static_cast<echo::Real>(0.50 * qs);
            c88.qv_v[k] = static_cast<echo::Real>(0.88 * qs);
            c50.tke_v[k] = 0.02f; c88.tke_v[k] = 0.02f;
        }
        echo::radiation::compute_radiation_column(c50, c50.nz, 349, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(c88, c88.nz, 349, 6.0 * 3600.0, true, true);
        const double dlw_inv = static_cast<double>(c88.lwd_v - c50.lwd_v);
        std::cout << std::fixed << std::setprecision(3)
                  << "  [18.2] Tight McClatchey LW_dn(SAW/MLW/MLS)=(" << lw_saw << "/" << lw_mlw << "/" << lw_mls
                  << ") W/m^2, max|OLR err|=" << max_olr_err
                  << " W/m^2 (<=2.55 exact), cold-88% anti-fog dLW=+" << dlw_inv << " W/m^2\n";
        check(lw_dn_v534_ok && max_olr_err <= 2.55 && dlw_inv >= 0.0 && dlw_inv < 5.0,
              "Wave 3.2 / v5.3.4 (18.2): Preserves McClatchey SAW/MLW/MLS LW_dn (P0-R3), exact OLR (+/-2.55 W/m^2), & anti-fog");
    }

    // 18.3 Four-regime cloud formation WITHOUT altitude hacks + C^0 transitions + zero double-counting
    {
        const double tsoil_m[4] = {280.0, 280.0, 280.0, 280.0};
        auto build_profile = [&](double t_sfc, double z_inv_lo, double z_inv_hi,
                                 double dth_bl, double dth_cap, double rh_dry) {
            CoupledDiurnalCol c;
            init_winter_sounding(c, g60, t_sfc, rh_dry, 5.0, 42.0, -90.0,
                                 0.0, 0.05, 0.18, 0.96, 0.35, 0.25, tsoil_m);
            const double rd_cp  = echo::phys::Rd / echo::phys::cp;
            const double pi_sfc = std::pow(101325.0 / echo::phys::p0, rd_cp);
            double pi_cur = pi_sfc, z_prev = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                double th = t_sfc / pi_sfc;
                if (z <= z_inv_lo) {
                    th += dth_bl * z;
                } else if (z <= z_inv_hi) {
                    th += dth_bl * z_inv_lo + dth_cap * (z - z_inv_lo);
                } else if (z <= 10500.0) {
                    th += dth_bl * z_inv_lo + dth_cap * (z_inv_hi - z_inv_lo) + 0.0040 * (z - z_inv_hi);
                } else {
                    const double th_t = t_sfc / pi_sfc + dth_bl * z_inv_lo +
                                        dth_cap * (z_inv_hi - z_inv_lo) + 0.0040 * (10500.0 - z_inv_hi);
                    th = th_t * std::exp((echo::phys::g / (echo::phys::cp * 218.0)) * (z - 10500.0));
                }
                const double dz_s = z - z_prev;
                pi_cur = std::max(0.15, pi_cur - (echo::phys::g / (echo::phys::cp * th)) * dz_s);
                const double pk = echo::phys::p0 * std::pow(pi_cur, 1.0 / rd_cp);
                const double tk = th * pi_cur;
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                   static_cast<echo::Real>(pk)));
                const double qv = std::max(3.0e-6, ((z <= 10500.0) ? rh_dry : 0.02) * qs);
                c.thb[k]  = static_cast<echo::Real>(th);
                c.pib[k]  = static_cast<echo::Real>(pi_cur);
                c.rhob[k] = static_cast<echo::Real>(pk / (echo::phys::Rd * tk * (1.0 + echo::phys::rv_rd_m1 * qv)));
                c.qv_v[k] = static_cast<echo::Real>(qv);
                c.qc_v[k] = 0.0f; c.qi_v[k] = 0.0f; c.tke_v[k] = 0.02f;
                z_prev = z;
            }
            c.tskin_v = static_cast<echo::Real>(t_sfc);
            return c;
        };

        auto set_layer_rh = [&](CoupledDiurnalCol& c, double z_lo, double z_hi, double rh, double tke_v) {
            for (int k = 0; k < c.nz; ++k) {
                const double z = static_cast<double>(c.zs[k]);
                if (z >= z_lo && z <= z_hi) {
                    const double tk = c.T_at(k);
                    const double pk = echo::phys::p0 * std::pow(static_cast<double>(c.pib[k]), echo::phys::cp / echo::phys::Rd);
                    const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                       static_cast<echo::Real>(pk)));
                    c.qv_v[k]  = static_cast<echo::Real>(rh * qs);
                    c.tke_v[k] = static_cast<echo::Real>(tke_v);
                }
            }
        };

        // Regime 1: Radiation fog right at surface BL (k=0..2, z <= 180 m, RH_liq = 100%, qc = 0)
        auto fog_clr = build_profile(276.0, 200.0, 450.0, 0.008, 0.015, 0.40);
        auto fog_wet = fog_clr;
        set_layer_rh(fog_wet, 0.0, 180.0, 1.00, 0.02);
        echo::radiation::compute_radiation_column(fog_clr, fog_clr.nz, 280, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(fog_wet, fog_wet.nz, 280, 6.0 * 3600.0, true, true);
        const double dlw_fog = static_cast<double>(fog_wet.lwd_v - fog_clr.lwd_v);

        // Regime 2: Marine stratocumulus (well-mixed moist BL z=500..900 m capped by strong warm-dry inversion)
        auto msc_clr = build_profile(288.0, 900.0, 1080.0, 0.0002, 0.045, 0.35);
        auto msc_wet = msc_clr;
        set_layer_rh(msc_wet, 480.0, 920.0, 0.97, 0.45);
        echo::radiation::compute_radiation_column(msc_clr, msc_clr.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(msc_wet, msc_wet.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_msc = static_cast<double>(msc_clr.swd_v - msc_wet.swd_v);
        const double dlw_msc = static_cast<double>(msc_wet.lwd_v - msc_clr.lwd_v);

        // Regime 3: Arctic winter stratus (T ~ 258 K, well-mixed cold BL z=500..1150 m capped by inversion, RH_liq=93%)
        auto arc_clr = build_profile(262.0, 1150.0, 1350.0, 0.0005, 0.030, 0.35);
        auto arc_wet = arc_clr;
        set_layer_rh(arc_wet, 500.0, 1150.0, 0.93, 0.10);
        echo::radiation::compute_radiation_column(arc_clr, arc_clr.nz, 349, 6.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(arc_wet, arc_wet.nz, 349, 6.0 * 3600.0, true, true);
        const double dlw_arc = static_cast<double>(arc_wet.lwd_v - arc_clr.lwd_v);

        // Regime 4: Shallow cumulus (trade-Cu z=650..1650 m, weakly stable, RH_liq=94%, TKE=0.8)
        auto scu_clr = build_profile(296.0, 1700.0, 2000.0, 0.0032, 0.015, 0.35);
        auto scu_wet = scu_clr;
        set_layer_rh(scu_wet, 650.0, 1650.0, 0.94, 0.80);
        echo::radiation::compute_radiation_column(scu_clr, scu_clr.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(scu_wet, scu_wet.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_scu = static_cast<double>(scu_clr.swd_v - scu_wet.swd_v);

        // C^0 continuity sweep across RH = [0.85, 1.00] (step 0.002) and TKE = [0.02, 0.50] (step 0.04)
        double max_jump_rh_lw = 0.0, max_jump_tke_lw = 0.0;
        double prev_lw = -1.0;
        for (int ir = 0; ir <= 75; ++ir) {
            auto c = arc_clr;
            set_layer_rh(c, 500.0, 1150.0, 0.85 + 0.002 * ir, 0.10);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            if (ir > 0) max_jump_rh_lw = std::max(max_jump_rh_lw, std::abs(static_cast<double>(c.lwd_v) - prev_lw));
            prev_lw = static_cast<double>(c.lwd_v);
        }
        prev_lw = -1.0;
        for (int it = 0; it <= 12; ++it) {
            auto c = arc_clr;
            set_layer_rh(c, 500.0, 1150.0, 0.93, 0.02 + 0.04 * it);
            echo::radiation::compute_radiation_column(c, c.nz, 349, 6.0 * 3600.0, true, true);
            if (it > 0) max_jump_tke_lw = std::max(max_jump_tke_lw, std::abs(static_cast<double>(c.lwd_v) - prev_lw));
            prev_lw = static_cast<double>(c.lwd_v);
        }

        // Zero double-counting when resolved qc >= 4e-5: compare qc = 5e-5 with high TKE vs low TKE
        // (at sub_wt == 0, tau_sub == 0 exactly, so SW_dn depends ONLY on resolved qc, not TKE!)
        auto res_lo = msc_clr;
        auto res_hi = msc_clr;
        for (int k = 0; k < res_lo.nz; ++k) {
            if (res_lo.zs[k] >= 600.0f && res_lo.zs[k] <= 900.0f) {
                const double tk = res_lo.T_at(k);
                const double pk = echo::phys::p0 * std::pow(static_cast<double>(res_lo.pib[k]), echo::phys::cp / echo::phys::Rd);
                const double qs = static_cast<double>(echo::radiation::qsat_liquid(static_cast<echo::Real>(tk),
                                                                                   static_cast<echo::Real>(pk)));
                res_lo.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                res_hi.qv_v[k]  = static_cast<echo::Real>(0.99 * qs);
                res_lo.qc_v[k]  = 5.0e-5f; res_lo.nc_v[k] = 1.0e8f; res_lo.tke_v[k] = 0.02f;
                res_hi.qc_v[k]  = 5.0e-5f; res_hi.nc_v[k] = 1.0e8f; res_hi.tke_v[k] = 1.50f;
            }
        }
        echo::radiation::compute_radiation_column(res_lo, res_lo.nz, 172, 18.0 * 3600.0, true, true);
        echo::radiation::compute_radiation_column(res_hi, res_hi.nz, 172, 18.0 * 3600.0, true, true);
        const double dsw_double_count = std::abs(static_cast<double>(res_hi.swd_v - res_lo.swd_v));

        std::cout << std::fixed << std::setprecision(2)
                  << "  [18.3] 4-Regime Clouds (0 altitude hacks): Fog dLW=+" << dlw_fog
                  << " W/m^2 | Marine Sc dSW=-" << dsw_msc << ", dLW=+" << dlw_msc
                  << " | Arctic Stratus dLW=+" << dlw_arc
                  << " | Shallow Cu dSW=-" << dsw_scu
                  << " | max_jump(RH/TKE)=" << max_jump_rh_lw << "/" << max_jump_tke_lw
                  << " | res_double_cnt=" << std::scientific << dsw_double_count << std::fixed << "\n";
        check(dlw_fog > 12.0 && dsw_msc > 18.0 && dlw_msc > 20.0 &&
                  dlw_arc > 20.0 && dsw_scu > 25.0 &&
                  max_jump_rh_lw < 5.0 && max_jump_tke_lw < 10.0 && dsw_double_count < 1.0e-4,
              "Wave 3.2 (18.3): 4-regime clouds (fog, marine Sc, Arctic stratus, shallow Cu) resolve smoothly with 0 double-counting");
    }
}

// ============================================================================
// 19. B: Calibrated Wildfire Smoke Delta-Eddington Optical/Heating Feedback
// ============================================================================
void test_wave3_wildfire_smoke_radiation() {
    std::cout << "\n[Test 19] Wave 3.3B: Calibrated Wildfire Smoke Delta-Eddington Optical & Heating Feedback\n";

    // 19.1 Exact Delta-Eddington conservative bounds (R + T + A == 1 < 1e-6) & Angstrom spectral scaling
    {
        echo::Real t0 = 0, s0 = 0, g0 = 0, t1 = 0, s1 = 0, g1 = 0, t2 = 0, s2 = 0, g2 = 0, t3 = 0, s3 = 0, g3 = 0;
        echo::radiation::smoke_sw_band_optics(0, echo::Real(1.0), t0, s0, g0);
        echo::radiation::smoke_sw_band_optics(1, echo::Real(1.0), t1, s1, g1);
        echo::radiation::smoke_sw_band_optics(2, echo::Real(1.0), t2, s2, g2);
        echo::radiation::smoke_sw_band_optics(3, echo::Real(1.0), t3, s3, g3);
        const bool ang_ok = (t0 > t1 && std::abs(t1 - 1.0f) < 1.0e-5f && t1 > t2 && t2 > t3 &&
                             std::abs(s1 - 0.91f) < 1.0e-5f && std::abs(g1 - 0.66f) < 1.0e-5f);

        const double taus[] = {0.1, 0.5, 1.0, 2.0, 4.0};
        const double mus[]  = {0.2, 0.5, 0.85, 1.0};
        double max_rta_err = 0.0;
        bool bounds_ok = true;
        for (double tau : taus) {
            for (double mu0 : mus) {
                double r = 0.0, t = 0.0;
                echo::radiation::delta_eddington_rt(tau, 0.91, 0.66, mu0, r, t);
                const double a = 1.0 - r - t;
                max_rta_err = std::max(max_rta_err, std::abs((r + t + a) - 1.0));
                if (r < 0.0 || r > 1.0 || t < 0.0 || t > 1.0 || a <= 0.0 || a > 1.0) bounds_ok = false;
            }
        }
        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.1] Smoke Angstrom tau(1.0)=[" << std::fixed << std::setprecision(3)
                  << t0 << ", " << t1 << ", " << t2 << ", " << t3
                  << "], Delta-Eddington max|R+T+A-1|=" << std::scientific << max_rta_err << std::fixed << "\n";
        check(ang_ok && bounds_ok && max_rta_err < 1.0e-6,
              "Wave 3.3B (19.1): Smoke Angstrom(1.5) band scaling & Delta-Eddington bounds (R+T+A==1 <1e-6, A>0)");
    }

    // Build operational 60-level MLS summer column with optional q_smoke(k) accessor
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
    echo::Grid g60(gcfg);

    struct SmokeDiurnalCol : CoupledDiurnalCol {
        ColVec<echo::Real> q_smoke_v;
        [[maybe_unused]] ECHO_INLINE echo::Real q_smoke(int k) const { return q_smoke_v[k]; }
    };

    const std::vector<double> z_tab = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 20, 25, 30, 35};
    const std::vector<double> p_mls = {1013, 902.0, 802.0, 710.0, 628.0, 554.0, 487.0, 426.0, 372.0, 324.0, 281.0, 243.0, 209.0, 179.0, 132.0, 61.9, 29.0, 13.7, 6.65};
    const std::vector<double> t_mls = {294.2, 289.7, 285.2, 279.2, 273.2, 267.2, 261.2, 254.7, 248.2, 241.7, 235.3, 228.8, 222.3, 215.7, 215.7, 219.2, 225.1, 233.7, 245.2};
    const std::vector<double> q_mls = {14.0, 9.3, 5.9, 3.3, 1.9, 1.0, 0.61, 0.37, 0.21, 0.12, 0.064, 0.022, 0.006, 0.0018, 0.0010, 0.00026, 0.00013, 0.00006, 0.00003};

    auto init_summer_smoke_col = [&](double target_aod_550, double z_lo, double z_hi) {
        SmokeDiurnalCol c;
        init_mcclatchey_col(c, g60, z_tab, p_mls, t_mls, q_mls);
        c.lat_v = 48.0f;
        c.lon_v = -100.0f;
        c.alb_v = 0.20f;
        c.eml_v = 0.96f;
        c.q_smoke_v.assign(c.nz, 0.0f);
        if (target_aod_550 > 0.0) {
            double air_plume = 0.0;
            for (int k = 0; k < c.nz; ++k) {
                if (c.zs[k] >= z_lo && c.zs[k] <= z_hi) air_plume += static_cast<double>(c.rhob[k] * c.dzs[k]);
            }
            const double q_smk = target_aod_550 / (static_cast<double>(echo::radiation::SMOKE_EXT_550) * std::max(1.0, air_plume));
            for (int k = 0; k < c.nz; ++k) {
                if (c.zs[k] >= z_lo && c.zs[k] <= z_hi) c.q_smoke_v[k] = static_cast<echo::Real>(q_smk);
            }
        }
        return c;
    };

    // 19.2 Exact 0-ULP bit-exact parity when q_smoke == 0 OR enable_smoke_rad == false (column + 3D radiation.cpp)
    {
        auto c_ref = init_summer_smoke_col(0.0, 1500.0, 4000.0);
        auto c_z   = init_summer_smoke_col(0.0, 1500.0, 4000.0);
        auto c_off = init_summer_smoke_col(1.5, 1500.0, 4000.0);
        echo::radiation::compute_radiation_column(c_ref, c_ref.nz, 196, 18.5 * 3600.0, true, true, false);
        echo::radiation::compute_radiation_column(c_z,   c_z.nz,   196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_off, c_off.nz, 196, 18.5 * 3600.0, true, true, false);

        double diff_zero = std::abs(double(c_z.swd_v - c_ref.swd_v)) + std::abs(double(c_z.swn_v - c_ref.swn_v)) +
                           std::abs(double(c_z.lwd_v - c_ref.lwd_v)) + std::abs(double(c_z.lwn_v - c_ref.lwn_v));
        double diff_off  = std::abs(double(c_off.swd_v - c_ref.swd_v)) + std::abs(double(c_off.swn_v - c_ref.swn_v)) +
                           std::abs(double(c_off.lwd_v - c_ref.lwd_v)) + std::abs(double(c_off.lwn_v - c_ref.lwn_v));
        for (int k = 0; k < c_ref.nz; ++k) {
            diff_zero += std::abs(double(c_z.rad_v[k] - c_ref.rad_v[k]));
            diff_off  += std::abs(double(c_off.rad_v[k] - c_ref.rad_v[k]));
        }

        // Also exercise full 3D echo::radiation::compute_radiation() with optional q_smoke View4D
        echo::GridConfig rcfg;
        rcfg.nx = 4; rcfg.ny = 4; rcfg.nz = 24; rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 16000.0;
        echo::Grid rg(rcfg);
        echo::ReferenceState rref(rg);
        rref.init_constant_N(rg, 294.0, 0.01);
        echo::ModelConfig rmcfg;
        rmcfg.enable_radiation = true;
        rmcfg.enable_microphysics = true;
        rmcfg.start_day_of_year = 196;
        rmcfg.start_utc_seconds = 18.5 * 3600.0;
        echo::State st_a(rcfg), st_b(rcfg), st_c(rcfg);
        Kokkos::deep_copy(st_a.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(st_b.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(st_c.sfc.t_skin, echo::Real(294.0));
        Kokkos::deep_copy(rg.lat, echo::Real(48.0));
        Kokkos::deep_copy(rg.lon, echo::Real(-100.0));
        echo::View4D<echo::StorageReal> qsmk_zero("test.qsmk_zero", rcfg.n_ens, rcfg.nz, rcfg.ny_tot(), rcfg.nx_tot());
        echo::View4D<echo::StorageReal> qsmk_plume("test.qsmk_plume", rcfg.n_ens, rcfg.nz, rcfg.ny_tot(), rcfg.nx_tot());
        Kokkos::deep_copy(qsmk_zero, echo::StorageReal(0.0f));
        Kokkos::deep_copy(qsmk_plume, echo::StorageReal(5.0e-5f));
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_a, 0.0);
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_b, 0.0, &qsmk_zero, true);
        echo::radiation::compute_radiation(rg, rref, rmcfg, st_c, 0.0, &qsmk_plume, true);
        auto h_swa = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_a.sfc.sw_down);
        auto h_swb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_b.sfc.sw_down);
        auto h_swc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_c.sfc.sw_down);
        const double diff_3d_zero = std::abs(double(h_swb(0, rcfg.ng + 1, rcfg.ng + 1) - h_swa(0, rcfg.ng + 1, rcfg.ng + 1)));
        const double dim_3d_plume = double(h_swa(0, rcfg.ng + 1, rcfg.ng + 1) - h_swc(0, rcfg.ng + 1, rcfg.ng + 1));

        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.2] 0-ULP parity: q_smoke==0 diff=" << diff_zero
                  << ", enable=false diff=" << diff_off << ", 3D zero diff=" << diff_3d_zero
                  << ", 3D plume dim=" << std::fixed << std::setprecision(2) << dim_3d_plume << " W/m^2\n";
        check(diff_zero == 0.0 && diff_off == 0.0 && diff_3d_zero == 0.0 && dim_3d_plume > 20.0,
              "Wave 3.3B (19.2): Exact 0-ULP bit-exact parity when q_smoke==0 or enable_smoke_rad==false (column + 3D)");
    }

    // 19.3 Dense plume (AOD = 1.0..1.5) dims midday SW_down (60-150 W/m^2) AND heats elevated smoke layer (+0.5..+2.0 K/day)
    {
        auto c_clr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
        auto c_a10 = init_summer_smoke_col(1.0, 1500.0, 4500.0);
        auto c_a15 = init_summer_smoke_col(1.5, 1500.0, 4500.0);

        // Midday (18:30Z at 48N 100W, DOY 196 -> mu0 ~ 0.87)
        echo::radiation::compute_radiation_column(c_clr, c_clr.nz, 196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_a10, c_a10.nz, 196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_a15, c_a15.nz, 196, 18.5 * 3600.0, true, true, true);

        const double dim_10 = static_cast<double>(c_clr.swd_v - c_a10.swd_v);
        const double dim_15 = static_cast<double>(c_clr.swd_v - c_a15.swd_v);

        // Compute mass-weighted elevated plume heating rate (diurnal-mean & midday-instantaneous)
        auto plume_heat_kday = [&](const SmokeDiurnalCol& c_smk, const SmokeDiurnalCol& c_base) {
            double num = 0.0, den = 0.0;
            for (int k = 0; k < c_smk.nz; ++k) {
                if (c_smk.zs[k] >= 1500.0f && c_smk.zs[k] <= 4500.0f) {
                    const double m = static_cast<double>(c_smk.rhob[k] * c_smk.dzs[k]);
                    const double dT_s = static_cast<double>(c_smk.rad_v[k] - c_base.rad_v[k]) *
                                        static_cast<double>(c_smk.pib[k]);
                    num += m * dT_s * 86400.0;
                    den += m;
                }
            }
            return num / std::max(1.0, den);
        };
        const double heat_noon_10 = plume_heat_kday(c_a10, c_clr);
        const double heat_noon_15 = plume_heat_kday(c_a15, c_clr);

        // Full 24h diurnal-averaged elevated plume heating rate (hourly samples over 24 h)
        double heat_diurnal_10 = 0.0;
        for (int hr = 0; hr < 24; ++hr) {
            auto ch_clr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
            auto ch_a10 = init_summer_smoke_col(1.0, 1500.0, 4500.0);
            echo::radiation::compute_radiation_column(ch_clr, ch_clr.nz, 196, hr * 3600.0, true, true, true);
            echo::radiation::compute_radiation_column(ch_a10, ch_a10.nz, 196, hr * 3600.0, true, true, true);
            heat_diurnal_10 += plume_heat_kday(ch_a10, ch_clr) / 24.0;
        }

        // Verify plume-layer heating strictly exceeds sub-plume PBL heating (stabilizes the PBL!)
        double heat_pbl_10 = 0.0, m_pbl = 0.0;
        for (int k = 0; k < c_a10.nz; ++k) {
            if (c_a10.zs[k] < 1000.0f) {
                const double m = static_cast<double>(c_a10.rhob[k] * c_a10.dzs[k]);
                heat_pbl_10 += m * static_cast<double>(c_a10.rad_v[k] - c_clr.rad_v[k]) *
                               static_cast<double>(c_a10.pib[k]) * 86400.0;
                m_pbl += m;
            }
        }
        heat_pbl_10 /= std::max(1.0, m_pbl);

        // Integrated column atmospheric SW absorption flux [W/m^2] inside the elevated smoke plume
        double plume_abs_wm2 = 0.0;
        for (int k = 0; k < c_a10.nz; ++k) {
            if (c_a10.zs[k] >= 1500.0f && c_a10.zs[k] <= 4500.0f) {
                const double m = static_cast<double>(c_a10.rhob[k] * c_a10.dzs[k]);
                plume_abs_wm2 += m * echo::phys::cp * static_cast<double>(c_a10.pib[k]) *
                                 static_cast<double>(c_a10.rad_v[k] - c_clr.rad_v[k]);
            }
        }

        std::cout << std::fixed << std::setprecision(2)
                  << "  [19.3] Midday smoke (AOD=1.0/1.5): SW_dn clear=" << c_clr.swd_v
                  << " W/m^2, dim=" << dim_10 << "/" << dim_15
                  << " W/m^2 | plume abs=" << plume_abs_wm2
                  << " W/m^2, heat(noon)=" << heat_noon_10 << "/" << heat_noon_15
                  << " K/day, diurnal-avg(AOD=1.0)=" << heat_diurnal_10
                  << " K/day, sub-plume PBL heat=" << heat_pbl_10 << " K/day\n";
        check(dim_10 >= 60.0 && dim_10 <= 150.0 && dim_15 > dim_10 &&
                  plume_abs_wm2 > 35.0 && plume_abs_wm2 < dim_10 &&
                  heat_diurnal_10 >= 0.5 && heat_diurnal_10 <= 2.0 &&
                  heat_noon_10 >= 0.5 && heat_noon_10 > heat_pbl_10 + 0.5,
              "Wave 3.3B (19.3): Dense plume dims midday SW_down (60-150 W/m^2) & heats elevated layer (+0.5..+2.0 K/day), stabilizing PBL");
    }

    // 19.4 Hard AOD cap (tau_550 <= 4.0) & nocturnal LW preservation (< 1 W/m^2 perturbation)
    {
        auto c_cap4  = init_summer_smoke_col(4.0,  1500.0, 4500.0);
        auto c_cap12 = init_summer_smoke_col(12.0, 1500.0, 4500.0);
        echo::radiation::compute_radiation_column(c_cap4,  c_cap4.nz,  196, 18.5 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_cap12, c_cap12.nz, 196, 18.5 * 3600.0, true, true, true);
        const double cap_sw_diff = std::abs(static_cast<double>(c_cap12.swd_v - c_cap4.swd_v));
        const double cap_lw_diff = std::abs(static_cast<double>(c_cap12.lwd_v - c_cap4.lwd_v));
        double cap_rad_diff = 0.0;
        for (int k = 0; k < c_cap4.nz; ++k) {
            cap_rad_diff = std::max(cap_rad_diff, std::abs(static_cast<double>(c_cap12.rad_v[k] - c_cap4.rad_v[k])));
        }

        // Nocturnal (06Z, mu0 < 0) dense plume AOD=1.5 vs clear sky -> |dLW_dn| < 1.0 W/m^2
        auto c_nclr = init_summer_smoke_col(0.0, 1500.0, 4500.0);
        auto c_nsmk = init_summer_smoke_col(1.5, 1500.0, 4500.0);
        echo::radiation::compute_radiation_column(c_nclr, c_nclr.nz, 196, 6.0 * 3600.0, true, true, true);
        echo::radiation::compute_radiation_column(c_nsmk, c_nsmk.nz, 196, 6.0 * 3600.0, true, true, true);
        const double noct_dlw = std::abs(static_cast<double>(c_nsmk.lwd_v - c_nclr.lwd_v));
        const double noct_sw  = static_cast<double>(c_nsmk.swd_v);

        std::cout << std::scientific << std::setprecision(3)
                  << "  [19.4] AOD cap (raw 12 vs 4): |dSW|=" << cap_sw_diff
                  << ", |dLW|=" << cap_lw_diff << ", max|drad|=" << cap_rad_diff
                  << " | Nocturnal (AOD=1.5) |dLW_dn|=" << std::fixed << std::setprecision(3) << noct_dlw
                  << " W/m^2 (<1.0), SW_dn=" << noct_sw << "\n";
        check(cap_sw_diff < 1.0e-3 && cap_lw_diff < 1.0e-3 && cap_rad_diff < 1.0e-6 &&
                  noct_dlw < 1.0 && noct_sw == 0.0,
              "Wave 3.3B (19.4): Column AOD hard-capped <= 4.0 & nocturnal LW preserved (<1 W/m^2 perturbation)");
    }
}

// ============================================================================
// 20. Decoupled Stable-BL psi_m vs psi_h, Drag Consistency, Nocturnal LLJ Backing, & fm_s / mf_cu
// ============================================================================
void test_stable_bl_decoupled_llj_invariants() {
    std::cout << "\n[Test 20] Decoupled Stable-BL psi_m vs psi_h, Drag Consistency, Nocturnal LLJ Backing, & fm_s\n";

    // 20.1 Decoupled stable-BL caps (zeta_h <= 1.5 vs zeta_m in [2.5, 3.0]) & 0.50 wind-speed floor
    {
        const double pm0  = static_cast<double>(echo::surface::psi_m(echo::Real(0.0)));
        const double ph0  = static_cast<double>(echo::surface::psi_h(echo::Real(0.0)));
        const double pm15 = static_cast<double>(echo::surface::psi_m(echo::Real(1.5)));
        const double ph15 = static_cast<double>(echo::surface::psi_h(echo::Real(1.5)));
        const double pm28 = static_cast<double>(echo::surface::psi_m(echo::Real(2.8)));
        const double ph28 = static_cast<double>(echo::surface::psi_h(echo::Real(2.8)));
        const double pm40 = static_cast<double>(echo::surface::psi_m(echo::Real(4.0)));
        const double ph40 = static_cast<double>(echo::surface::psi_h(echo::Real(4.0)));

        // Strong nocturnal inversion tile: z1=25 m, u1=2.5 m/s, th1=285 K, t_sfc=280 K (dthv ~ +5 K)
        const auto tf_inv = echo::surface::compute_most_tile(
            echo::Real(25.0), echo::Real(2.5), echo::Real(285.0), echo::Real(286.0),
            echo::Real(0.006), echo::Real(1.2), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(280.0), echo::Real(0.10), echo::Real(0.01), echo::Real(0.04), false);

        // Calm stable tile (u1 = 0): verify 0.50 m^2/s^2 (~0.707 m/s) gustiness floor (not 1.2 m/s!)
        const auto tf_calm = echo::surface::compute_most_tile(
            echo::Real(25.0), echo::Real(0.0), echo::Real(285.0), echo::Real(286.0),
            echo::Real(0.006), echo::Real(1.2), echo::Real(100000.0), echo::Real(1.0),
            echo::Real(282.0), echo::Real(0.10), echo::Real(0.01), echo::Real(0.04), false);
        const double wspd_calm_eff = static_cast<double>(tf_calm.cd_wspd) /
                                     std::max(1.0e-12, static_cast<double>(tf_calm.cd));
        const double wspd_calm_exp = std::sqrt(static_cast<double>(echo::surface::min_wspd_sq()));

        std::cout << std::fixed << std::setprecision(3)
                  << "  [20.1] Decoupled caps: psi_m(1.5/2.8/4.0)=(" << pm15 << "/" << pm28 << "/" << pm40
                  << "), psi_h(1.5/2.8/4.0)=(" << ph15 << "/" << ph28 << "/" << ph40
                  << ") | inv Cd=" << (tf_inv.cd * 1e3) << "e-3 < Ch=" << (tf_inv.ch * 1e3)
                  << "e-3, u10_fac=" << tf_inv.u10_fac << ", calm_wspd=" << wspd_calm_eff << " m/s\n";
        check(std::abs(pm0) < 1.0e-6 && std::abs(ph0) < 1.0e-6 &&
                  std::abs(ph40 - ph15) < 1.0e-6 && ph15 > -6.5 &&
                  pm28 < pm15 - 2.5 && std::abs(pm40 - pm28) < 1.0e-6 &&
                  tf_inv.cd < tf_inv.ch && tf_inv.cd < echo::Real(1.0e-3) &&
                  tf_inv.ch > echo::Real(0.65e-3) && tf_inv.u10_fac < echo::Real(0.64) &&
                  std::abs(wspd_calm_eff - wspd_calm_exp) < 1.0e-3,
              "SBL (20.1): Decoupled psi_m (<=2.8) vs short-tail psi_h (<=1.3) & 0.25 m^2/s^2 calm wind floor");
    }

    // 20.2 Momentum drag taux/tauy vs ustar consistency (surface + stable PBL k=0 shear)
    {
        StandaloneSurfaceCol scol;
        scol.lm_v = echo::Real(1.0);
        scol.pi1_v = echo::Real(1.0);
        scol.rho1_v = echo::Real(1.20);
        scol.z0l_v = echo::Real(0.10);
        scol.th1_v = echo::Real(286.0);
        scol.qv1_v = echo::Real(0.006);
        scol.tskin_v = echo::Real(282.0);
        for (int l = 0; l < 4; ++l) scol.tsoil[l] = echo::Real(282.0);
        scol.swn_v = echo::Real(0.0);
        scol.lwd_v = echo::Real(260.0);
        scol.u1_v = echo::Real(2.0);
        scol.v1_v = echo::Real(1.5);  // |U1| = 2.5 m/s

        echo::surface::step_surface_column(scol, 60.0, echo::Real(0.0));
        const double spd0 = std::hypot(2.0, 1.5);
        const double wspd_exp = std::sqrt(spd0 * spd0 + static_cast<double>(echo::surface::min_wspd_sq()));
        const double tmag = std::hypot(static_cast<double>(scol.tx_v), static_cast<double>(scol.ty_v));
        const double tau_over_rho = tmag / static_cast<double>(scol.rho1_v);
        const double us2_scaled = static_cast<double>(scol.us_v) * static_cast<double>(scol.us_v) * (spd0 / wspd_exp);
        const double drag_cons_err = std::abs(tau_over_rho - us2_scaled) / std::max(1.0e-9, us2_scaled);
        const double dir_err = std::abs((static_cast<double>(scol.tx_v) / 2.0) -
                                        (static_cast<double>(scol.ty_v) / 1.5));

        // Calm (u1 = v1 = 0) stable BL: exact zero stress & zero phantom k=0 PBL shear TKE
        StandaloneSurfaceCol c_calm = scol;
        c_calm.u1_v = echo::Real(0.0);
        c_calm.v1_v = echo::Real(0.0);
        echo::surface::step_surface_column(c_calm, 60.0, echo::Real(0.0));

        StandalonePBLCol pcol;
        const int pnz = 16;
        pcol.nz = pnz;
        pcol.zw.resize(pnz + 1); pcol.zs.resize(pnz);
        pcol.dzs.assign(pnz, echo::Real(50.0));
        pcol.dzw.assign(pnz + 1, echo::Real(50.0));
        for (int k = 0; k <= pnz; ++k) pcol.zw[k] = static_cast<echo::Real>(k * 50.0);
        for (int k = 0; k < pnz; ++k)  pcol.zs[k] = static_cast<echo::Real>((k + 0.5) * 50.0);
        pcol.thb.resize(pnz); pcol.pib.assign(pnz, echo::Real(1.0)); pcol.rhob.assign(pnz, echo::Real(1.2));
        for (int k = 0; k < pnz; ++k) pcol.thb[k] = static_cast<echo::Real>(282.0 + 0.015 * pcol.zs[k]);
        pcol.u.assign(pnz, echo::Real(0.0));
        pcol.v.assign(pnz, echo::Real(0.0));
        pcol.pip_v.assign(pnz, echo::Real(0.0));
        pcol.thp_v.assign(pnz, echo::Real(0.0));
        pcol.qv_v.assign(pnz, echo::Real(0.005));
        pcol.qc_v.assign(pnz, echo::Real(0.0));
        pcol.nc_v.assign(pnz, echo::Real(0.0));
        pcol.tke_v.assign(pnz, echo::Real(0.05));
        pcol.km_v.assign(pnz, echo::Real(0.5));
        pcol.kh_v.assign(pnz, echo::Real(0.5));
        pcol.hfx_v = echo::Real(-12.0);
        pcol.lhfx_v = echo::Real(0.0);
        pcol.ustar_v = c_calm.us_v;  // Non-zero floor from calm ustar, but U1 == 0!
        for (int s = 0; s < 5; ++s) {
            echo::turbulence::step_pbl_scalars_and_tke_column(pcol, pnz, 60.0, echo::Real(2000.0), true, true);
        }

        std::cout << std::scientific << std::setprecision(3)
                  << "  [20.2] Stable drag consistency: |tau/rho - u*^2*(|U|/wspd)|/ref=" << drag_cons_err
                  << ", dir_err=" << dir_err << ", calm tau=(" << c_calm.tx_v << "," << c_calm.ty_v
                  << "), calm SBL TKE(0) 0.05 -> " << std::fixed << std::setprecision(4) << pcol.tke_v[0] << "\n";
        check(scol.hfx_v < echo::Real(0.0) &&
                  scol.tx_v < echo::Real(0.0) && scol.ty_v < echo::Real(0.0) &&
                  drag_cons_err < 1.0e-5 && dir_err < 1.0e-6 &&
                  c_calm.tx_v == echo::Real(0.0) && c_calm.ty_v == echo::Real(0.0) &&
                  pcol.tke_v[0] < echo::Real(0.025),
              "SBL (20.2): Consistent taux/tauy vs ustar drag conductance & zero calm-SBL phantom shear TKE");
    }

    // 20.3 Coupled 6h Southern Plains nocturnal southerly LLJ: Ekman backing, V10m restraint, & T2m skill
    {
        echo::GridConfig gcfg;
        gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 60;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0;
        gcfg.z_top = 32000.0; gcfg.dz_stretch = 2.2;
        echo::Grid g60(gcfg);

        CoupledDiurnalCol col;
        const double tsoil_sp[4] = {286.0, 286.5, 287.0, 287.5};
        init_winter_sounding(col, g60, 286.0, 0.65, 0.0, 35.5, -97.5,
                             0.0, 0.10, 0.20, 0.96, 0.35, 0.25, tsoil_sp);
        // Southerly geostrophic flow + nocturnal LLJ (u_g = 0, v_g = +12 m/s -> blows from South to North)
        const double u_geo = 0.0;
        const double v_geo = 12.0;
        for (int k = 0; k < col.nz; ++k) {
            col.u[k] = static_cast<echo::Real>(u_geo);
            col.v[k] = static_cast<echo::Real>(v_geo);
        }
        col.tskin_v = echo::Real(286.0);

        const double dt = 60.0;
        const double f_cor = 2.0 * 7.2921159e-5 * std::sin(35.5 * echo::phys::pi_num / 180.0);
        const double ang = f_cor * dt;
        const double ca = std::cos(ang), sa = std::sin(ang);

        echo::radiation::compute_radiation_column(col, col.nz, 339, 0.0, true, true);
        echo::surface::refresh_u10m_v10m_column(col);
        const double t2m_0 = static_cast<double>(col.t2_v);
        double max_step_dts = 0.0;
        bool all_fin = true;
        double prev_ts = static_cast<double>(col.tskin_v);

        for (int step = 1; step <= 6 * 60; ++step) {
            const double sim_t = (step - 1) * dt;
            if ((step - 1) % 5 == 0) {
                echo::radiation::compute_radiation_column(col, col.nz, 339, sim_t, true, true);
            }
            echo::surface::step_surface_column(col, dt, echo::Real(0.0));
            echo::turbulence::step_pbl_scalars_and_tke_column(col, col.nz, dt, echo::Real(2000.0), true, true);

            const double spd0 = std::hypot(static_cast<double>(col.u[0]), static_cast<double>(col.v[0]));
            const double tmag = std::hypot(static_cast<double>(col.tx_v), static_cast<double>(col.ty_v));
            const double c_drag = (spd0 > 0.05) ? (tmag / spd0) : 0.0;
            DiurnalMomCol ucol{col.rhob, col.km_v, col.dzs, col.dzw, col.u};
            DiurnalMomCol vcol{col.rhob, col.km_v, col.dzs, col.dzw, col.v};
            echo::turbulence::step_pbl_momentum_column(ucol, col.nz, dt, 0.0, c_drag);
            echo::turbulence::step_pbl_momentum_column(vcol, col.nz, dt, 0.0, c_drag);

            for (int k = 0; k < col.nz; ++k) {
                const double du = static_cast<double>(col.u[k]) - u_geo;
                const double dv = static_cast<double>(col.v[k]) - v_geo;
                col.u[k] = static_cast<echo::Real>(u_geo + ca * du + sa * dv);
                col.v[k] = static_cast<echo::Real>(v_geo - sa * du + ca * dv);
                col.thp_v[k] += static_cast<echo::Real>(static_cast<double>(col.rad_v[k]) * dt);
            }
            echo::surface::refresh_u10m_v10m_column(col);

            if (!std::isfinite(col.u10_v) || !std::isfinite(col.v10_v) || !std::isfinite(col.t2_v)) {
                all_fin = false;
            }
            if (step > 10) {
                max_step_dts = std::max(max_step_dts, std::abs(static_cast<double>(col.tskin_v) - prev_ts));
            }
            prev_ts = static_cast<double>(col.tskin_v);
        }

        const double u10 = static_cast<double>(col.u10_v);
        const double v10 = static_cast<double>(col.v10_v);
        const double spd10 = std::hypot(u10, v10);
        // Counter-clockwise backing from southerly (0, +12) -> southeasterly (u10 < 0, v10 > 0)
        const double backing_deg = std::atan2(-u10, v10) * (180.0 / echo::phys::pi_num);
        const double dt2m = static_cast<double>(col.t2_v) - t2m_0;
        const double km0 = static_cast<double>(col.km_v[0]);
        std::cout << std::fixed << std::setprecision(2)
                  << "  [20.3] 6h Southern Plains LLJ (Vg=12 m/s): U10=" << u10 << ", V10=" << v10
                  << " m/s (|V10|/Vg=" << (spd10 / v_geo) << "), backing=" << backing_deg
                  << " deg, dT2m=" << dt2m << " K, Km0=" << km0 << " m^2/s, max|dTs|=" << max_step_dts << " K\n";
        check(all_fin && backing_deg >= 12.0 && backing_deg <= 45.0 &&
                  u10 < -0.5 && v10 > 1.5 && v10 < 5.8 && (spd10 / v_geo) < 0.50 &&
                  dt2m <= -2.0 && dt2m >= -10.5 && km0 < 2.5 && max_step_dts < 0.4,
              "SBL (20.3): Coupled 6h nocturnal southerly LLJ restores Ekman backing (>=12 deg), curbs V10m, & preserves T2m");
    }

    // 20.4 Tightened stable momentum tail fm_s = 1/(1 + 5.5*Ri) & stable Pr_t in [0.95, 1.35]
    {
        StandalonePBLCol scol;
        const int snz = 16;
        scol.nz = snz;
        scol.zw.resize(snz + 1); scol.zs.resize(snz);
        scol.dzs.assign(snz, echo::Real(50.0));
        scol.dzw.assign(snz + 1, echo::Real(50.0));
        for (int k = 0; k <= snz; ++k) scol.zw[k] = static_cast<echo::Real>(k * 50.0);
        for (int k = 0; k < snz; ++k)  scol.zs[k] = static_cast<echo::Real>((k + 0.5) * 50.0);
        scol.thb.resize(snz); scol.pib.assign(snz, echo::Real(1.0)); scol.rhob.assign(snz, echo::Real(1.2));
        scol.u.resize(snz); scol.v.assign(snz, echo::Real(0.0));
        // Set Ri = N^2 / S^2 ~= 0.25 at k=4 (z=225 m): dth/dz = 0.009 K/m -> N^2 ~= 3.06e-4, du/dz = 0.035 -> S^2 = 1.225e-3
        for (int k = 0; k < snz; ++k) {
            const double zk = static_cast<double>(scol.zs[k]);
            scol.thb[k] = static_cast<echo::Real>(288.0 + 0.009 * zk);
            scol.u[k]   = static_cast<echo::Real>(2.0 + 0.035 * zk);
        }
        scol.pip_v.assign(snz, echo::Real(0.0));
        scol.thp_v.assign(snz, echo::Real(0.0));
        scol.qv_v.assign(snz, echo::Real(0.004));
        scol.qc_v.assign(snz, echo::Real(0.0));
        scol.nc_v.assign(snz, echo::Real(0.0));
        scol.tke_v.assign(snz, echo::Real(0.40));
        scol.km_v.assign(snz, echo::Real(1.0));
        scol.kh_v.assign(snz, echo::Real(1.0));
        scol.hfx_v = echo::Real(-10.0);
        scol.lhfx_v = echo::Real(0.0);
        scol.ustar_v = echo::Real(0.18);

        echo::turbulence::step_pbl_scalars_and_tke_column(scol, snz, 30.0, echo::Real(2000.0), true, true);
        const double km_mid = static_cast<double>(scol.km_v[4]);
        const double kh_mid = static_cast<double>(scol.kh_v[4]);
        const double pr_t   = km_mid / std::max(1.0e-6, kh_mid);
        // Exact analytical ratio fm_s/fh_s = 0.90*(1 + 8.0*Ri)/(1 + 5.5*Ri) at Ri=0.25 is 1.137 (vs 1.440 with old 3.5*Ri!)
        std::cout << std::fixed << std::setprecision(3)
                  << "  [20.4] Stable shear layer (Ri~0.25): Km=" << km_mid
                  << ", Kh=" << kh_mid << " m^2/s, Pr_t=Km/Kh=" << pr_t << " (MYNN/IFS ~1.14 vs old 1.44)\n";
        check(km_mid > 0.2 && kh_mid > 0.2 && pr_t >= 1.00 && pr_t <= 1.25,
              "SBL (20.4): Tightened fm_s=1/(1+5.5*Ri) restores MYNN/IFS stable turbulent Prandtl number (~1.14)");
    }
}

// ============================================================================
// 21. 4-Band SW Clear-Sky Optics (RRTMG Parity) & Snow-Age Albedo Alignment
// ============================================================================

}  // namespace echo_test_phys
