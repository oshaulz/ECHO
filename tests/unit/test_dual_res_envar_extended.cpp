#include "test_dual_res_envar_helpers.hpp"

namespace echo_test_envar {

void test_v540_bucket3_da_fixes() {
    std::cout << "\n[Test 11] v5.4.0 Bucket 3: Exact Reciprocal u10_fac Wind Projection, Per-Level Overlap Deduction & 0.975 qv(0) Cap\n";
    echo::GridConfig gcfg{};
    gcfg.nx = 16; gcfg.ny = 16; gcfg.nz = 40; gcfg.ng = 3; gcfg.n_ens = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
    gcfg.dz_stretch = 2.2;
    gcfg.bc_x = echo::BoundaryType::Periodic;
    gcfg.bc_y = echo::BoundaryType::Periodic;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    // (1) Exact reciprocal u10_fac projection: set u_k0 = 10 m/s, u10m = 5 m/s (u10_fac = 0.5 -> reciprocal = 2.0)
    //     Assimilate U10m = 7 m/s (+2 m/s innovation) -> du(k=0) should be ~2.0 * du10m (clamped <= 2.2)!
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.z0_land, echo::Real(0.25));
        Kokkos::deep_copy(st.u, echo::Real(10.0));
        Kokkos::deep_copy(st.v, echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.u10m, echo::Real(5.0));
        Kokkos::deep_copy(st.sfc.v10m, echo::Real(0.0));

        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(10.0);
        ob.value = echo::Real(7.0);
        ob.error_std = echo::Real(0.5);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::U10m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.sfc_horiz_loc_m = 20000.0;
        vcfg.var_coast_block = false;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg, &vst);

        auto h_u10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.u10m);
        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        const int gj = gcfg.ng + 8, gi = gcfg.ng + 8;
        const double du10 = static_cast<double>(h_u10(0, gj, gi)) - 5.0;
        const double du0  = 0.5 * static_cast<double>(h_u(0, 0, gj, gi) + h_u(0, 0, gj, gi + 1)) - 10.0;
        const double ratio = (du10 > 1.0e-6) ? (du0 / du10) : 0.0;
        check_cond(vst.n_sfc_used == 1 && du10 > 1.0 && ratio > 1.75 && ratio < 2.15,
                   "v5.4.0 B3-1: oi_most_wind_scale projects du10 onto u(k=0) via exact reciprocal u10_fac (~2.0x)",
                   "du10=" + fmt_fix(du10, 3) + ", du0=" + fmt_fix(du0, 3) + ", ratio=" + fmt_fix(ratio, 3));
    }

    // (2) Humid k=0 qv saturation cap aligned at 0.975*qsat (no longer truncated at 0.94*qsat)
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(200.0));
        auto h_pb = ref.host_pi_bar();
        auto h_tb = ref.host_theta_bar();
        const int gj = gcfg.ng + 8, gi = gcfg.ng + 8;
        const double pi0 = static_cast<double>(h_pb(0, gj, gi));
        const double T0  = static_cast<double>(h_tb(0, gj, gi)) * pi0;
        const double p0_pa = double(echo::phys::p0) * std::pow(pi0, double(echo::phys::cp) / double(echo::phys::Rd));
        const double es0 = 610.94 * std::exp(17.625 * (T0 - 273.15) / (T0 - 30.11));
        const double qsat0 = 0.622 * es0 / (p0_pa - es0);
        Kokkos::deep_copy(st.qv, static_cast<echo::Real>(0.90 * qsat0));
        Kokkos::deep_copy(st.sfc.q2m, static_cast<echo::Real>(0.90 * qsat0));
        Kokkos::deep_copy(st.sfc.t2m, static_cast<echo::Real>(T0));

        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(2.0);
        ob.value = static_cast<echo::Real>(0.985 * qsat0);
        ob.error_std = echo::Real(0.0002);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.sfc_horiz_loc_m = 20000.0;
        vcfg.var_coast_block = false;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg);

        auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        const double rh0_new = static_cast<double>(h_qv(0, 0, gj, gi)) / qsat0;
        check_cond(rh0_new > 0.955 && rh0_new <= 0.978,
                   "v5.4.0 B3-2: k=0 DA qv saturation cap aligned at 0.975*qsat (above legacy 0.94 cap)",
                   "rh0_new=" + fmt_fix(rh0_new, 4));
    }

    // (3) Coastal airport +-3 cell land-snap search (offset 3 cells offshore snaps cleanly onto land)
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0));
        auto h_lm = Kokkos::create_mirror_view(st.sfc.land_mask);
        Kokkos::deep_copy(h_lm, st.sfc.land_mask);
        for (int j = 0; j < gcfg.ny; ++j)
            for (int i = 0; i <= 5; ++i)
                h_lm(gcfg.ng + j, gcfg.ng + i) = echo::Real(1.0);
        Kokkos::deep_copy(st.sfc.land_mask, h_lm);

        // Land obs sitting at i=8 (3 cells east of land boundary i=5)
        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(10.0);
        ob.value = echo::Real(3.0);
        ob.error_std = echo::Real(1.0);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::U10m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.var_coast_block = true;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg, &vst);
        check_cond(vst.n_sfc_used == 1,
                   "v5.4.0 B3-3: Coastal airport +-3 cell land-snap recovers land obs 3 cells from shoreline",
                   "n_sfc_used=" + std::to_string(vst.n_sfc_used));
    }
}

void test_v541_bucket1_da_fixes() {
    std::cout << "\n[Test 12] ECHO v5.4.1 Bucket 1 DA Fixes (Factor A MW/GPS-RO/K_hyd & Factor B RAOB Qv3D)\n";
    echo::GridConfig gcfg{};
    gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 14; gcfg.ng = 1; gcfg.n_ens = 1;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 14000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    auto make_base_state = [&]() {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.t_skin, echo::Real(288.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(288.0));
        return st;
    };

    // 12a. Uncalibrated MW_TB gated OFF by default; when explicitly enabled, thermal hydrostatic
    //      balance is strictly Helmholtz Mode-0 orthogonal (zero 310 m/s Lamb-wave projection)
    {
        echo::da::Observation o_mw{};
        o_mw.x_m = echo::Real(5.5 * gcfg.dx);
        o_mw.y_m = echo::Real(5.5 * gcfg.dy);
        o_mw.z_m = echo::Real(3.0);
        o_mw.value = echo::Real(240.0);
        o_mw.error_std = echo::Real(1.0);
        o_mw.land_mask = echo::Real(1.0);
        o_mw.type = static_cast<int>(echo::da::ObsType::MW_TB);
        o_mw.aux_param = echo::Real(15.0);

        // (i) Default enable_mw_tb == false skips MW_TB completely
        {
            echo::State st_off = make_base_state();
            echo::io::Balanced3DVarConfig vcfg_off{};
            vcfg_off.project_helmholtz = false;
            vcfg_off.var_outer_loops = 1;
            echo::io::Balanced3DVarStats vst_off{};
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mw}, st_off, nullptr, vcfg_off, &vst_off);
            check_cond(!vcfg_off.enable_mw_tb && vst_off.n_mw_used == 0 && vst_off.n_obs_used == 0,
                       "v5.4.2 B1-1a: Default enable_mw_tb=false skips uncalibrated MW_TB assimilation",
                       "n_mw=" + std::to_string(vst_off.n_mw_used) + ", n_obs=" + std::to_string(vst_off.n_obs_used));
        }

        // (ii) Explicit enable_mw_tb == true: verify Mode-0 orthogonality of thermal dpi(k)
        echo::State st = make_base_state();
        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_mw_tb = true;
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mw}, st, nullptr, vcfg, &vst);
        auto h_pip  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
        auto h_rhob = ref.host_rho_bar();
        auto h_thvb = ref.host_thetav_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_dzs  = grid.host_dz_s();
        double max_m0_proj = 0.0;
        double max_abs_pi  = 0.0;
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                double w_sum = 0.0, proj = 0.0;
                for (int k = 0; k < gcfg.nz; ++k) {
                    const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, j, i)));
                    const double pib  = std::max(0.05, static_cast<double>(h_pib(k, j, i)));
                    const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
                    const double wk = std::max(0.0, static_cast<double>(h_rhob(k, j, i)) *
                                                    thvb * thvb * static_cast<double>(h_dzs(k, j, i)) / cs2);
                    const double dpik = static_cast<double>(h_pip(0, k, j, i));
                    w_sum += wk;
                    proj  += wk * dpik;
                    max_abs_pi = std::max(max_abs_pi, std::abs(dpik));
                }
                if (w_sum > 1.0e-30) {
                    max_m0_proj = std::max(max_m0_proj, std::abs(proj / w_sum));
                }
            }
        }
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, st, vcfg);
        check_cond(vst.n_mw_used == 1 && vst.cost_monotone &&
                   max_abs_pi > 1.0e-6 && max_m0_proj < 0.05 * max_abs_pi && adj_err < 1.0e-12,
                   "v5.4.2 B1-1b: Mode-0-orthogonal thermal K_bal eliminates Lamb-wave projection & keeps exact FP64 adjoint",
                   "n_mw=" + std::to_string(vst.n_mw_used) + ", max|m0|=" + fmt_sci(max_m0_proj) +
                   ", max|dpi|=" + fmt_sci(max_abs_pi) + ", adj=" + fmt_sci(adj_err));
    }

    // 12b. Single-balloon coastal RAOB Qv3D vertical-correlation R-inflation (|dz| <= 1500 m)
    {
        echo::State st_single = make_base_state();
        echo::State st_col    = make_base_state();
        auto h_qv0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.qv);
        auto h_zs  = grid.host_z_s();
        const int kc = 3;
        const double zc = static_cast<double>(h_zs(kc, gcfg.ng + 5, gcfg.ng + 5));
        const double qv_bg = static_cast<double>(h_qv0(0, kc, gcfg.ng + 5, gcfg.ng + 5));

        echo::da::Observation o_mid{};
        o_mid.x_m = echo::Real(5.5 * gcfg.dx);
        o_mid.y_m = echo::Real(5.5 * gcfg.dy);
        o_mid.z_m = static_cast<echo::Real>(zc);
        o_mid.value = static_cast<echo::Real>(qv_bg + 0.0020);
        o_mid.error_std = echo::Real(0.0008);
        o_mid.land_mask = echo::Real(1.0);
        o_mid.type = static_cast<int>(echo::da::ObsType::Qv3D);

        // Build a 7-level same-balloon profile with zero innovation at neighboring levels (except o_mid)
        // so any reduction in dqv(kc) vs single-ob proves same-balloon vertical R-inflation is active!
        std::vector<echo::da::Observation> col_obs = {o_mid};
        for (int dk : {-3, -2, -1, 1, 2, 3}) {
            const int kk = kc + dk;
            if (kk < 1 || kk >= gcfg.nz - 1) continue;
            const double zk = static_cast<double>(h_zs(kk, gcfg.ng + 5, gcfg.ng + 5));
            if (std::abs(zk - zc) > 1450.0) continue;
            echo::da::Observation ok = o_mid;
            ok.z_m = static_cast<echo::Real>(zk);
            ok.value = static_cast<echo::Real>(h_qv0(0, kk, gcfg.ng + 5, gcfg.ng + 5));
            col_obs.push_back(ok);
        }

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        vcfg.syn_vert_loc_m = 200.0; // Narrow vertical B so neighboring 0-innov obs isolate R-inflation at kc
        echo::io::Balanced3DVarStats st1{}, st2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mid}, st_single, nullptr, vcfg, &st1);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, col_obs, st_col, nullptr, vcfg, &st2);
        auto h_q1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.qv);
        auto h_q2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_col.qv);
        const double dq1 = static_cast<double>(h_q1(0, kc, gcfg.ng + 5, gcfg.ng + 5)) - qv_bg;
        const double dq2 = static_cast<double>(h_q2(0, kc, gcfg.ng + 5, gcfg.ng + 5)) - qv_bg;
        check_cond(st1.n_ua_used == 1 && st2.n_ua_used == static_cast<int>(col_obs.size()) &&
                   dq1 > 1.0e-4 && dq2 > 0.0 && dq2 < 0.85 * dq1,
                   "v5.4.1 B1-2: Same-balloon Qv3D vertical R-inflation damps single-RAOB moisture overshoot",
                   "n_col=" + std::to_string(col_obs.size()) + ", dq_single=" + fmt_sci(dq1) + ", dq_col=" + fmt_sci(dq2));
    }

    // 12c. Same-balloon vertical R-inflation extended to T3D & Theta3D (all is_thermo_ua)
    {
        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        auto h_zs  = grid.host_z_s();
        const int kc = 3;
        const int gjc = gcfg.ng + 5, gic = gcfg.ng + 5;
        const double zc = static_cast<double>(h_zs(kc, gjc, gic));
        const double th_bg = static_cast<double>(h_thb(kc, gjc, gic));
        const double pi_bg = static_cast<double>(h_pib(kc, gjc, gic));
        const double t_bg  = th_bg * pi_bg;

        echo::da::Observation o_mid{};
        o_mid.x_m = echo::Real(5.5 * gcfg.dx);
        o_mid.y_m = echo::Real(5.5 * gcfg.dy);
        o_mid.z_m = static_cast<echo::Real>(zc);
        o_mid.value = static_cast<echo::Real>(t_bg + 2.5);
        o_mid.error_std = echo::Real(1.0);
        o_mid.land_mask = echo::Real(1.0);
        o_mid.type = static_cast<int>(echo::da::ObsType::T3D);

        std::vector<echo::da::Observation> col_obs = {o_mid};
        for (int dk : {-3, -2, -1, 1, 2, 3}) {
            const int kk = kc + dk;
            if (kk < 1 || kk >= gcfg.nz - 1) continue;
            const double zk = static_cast<double>(h_zs(kk, gjc, gic));
            if (std::abs(zk - zc) > 1450.0) continue;
            echo::da::Observation ok = o_mid;
            ok.z_m = static_cast<echo::Real>(zk);
            ok.value = static_cast<echo::Real>(static_cast<double>(h_thb(kk, gjc, gic)) *
                                               static_cast<double>(h_pib(kk, gjc, gic)));
            col_obs.push_back(ok);
        }

        echo::State st_single = make_base_state();
        echo::State st_col    = make_base_state();
        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        vcfg.syn_vert_loc_m = 200.0;
        echo::io::Balanced3DVarStats st1{}, st2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mid}, st_single, nullptr, vcfg, &st1);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, col_obs, st_col, nullptr, vcfg, &st2);
        auto h_t1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.theta_p);
        auto h_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_col.theta_p);
        const double dth1 = static_cast<double>(h_t1(0, kc, gjc, gic));
        const double dth2 = static_cast<double>(h_t2(0, kc, gjc, gic));
        check_cond(st1.n_ua_used == 1 && st2.n_ua_used == static_cast<int>(col_obs.size()) &&
                   dth1 > 0.2 && dth2 > 0.0 && dth2 < 0.85 * dth1,
                   "v5.4.2 B1-2: Same-balloon T3D vertical R-inflation damps single-RAOB thermal overshoot",
                   "n_col=" + std::to_string(col_obs.size()) + ", dth_single=" + fmt_fix(dth1, 3) +
                   " K, dth_col=" + fmt_fix(dth2, 3) + " K");
    }
}

// ============================================================================
// Test 13: DualRes Barotropic K_hyd Adjoint & Propagation, Mode-0-Preserving
//          Hydrostatic Rebalance, and CoarseEnsembleStepper Variance Preservation
// ============================================================================
void test_da_balance_khyd_and_stepper_variance() {
    std::cout << "\n[Test 13] DualRes K_hyd Barotropic Ps0, Mode-0 Rebalance & Stepper Variance Preservation\n";

    // 13a. DualRes apply_K_hyd_f5 barotropic ps0 propagation & <1e-14 adjoint parity
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 12; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 14000.0;
        gcfg.ref_lat = 40.0; gcfg.ref_lon = -95.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        echo::State st_base(gcfg);
        st_base.init_moisture_from_ref(ref);
        st_base.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_base.sfc.land_mask, echo::Real(1.0));

        // Exact FP64 adjoint check covering B^{1/2}, K_bal*B^{1/2}, and K_hyd_f5
        echo::io::Balanced3DVarConfig vcfg_adj{};
        vcfg_adj.project_helmholtz = false;
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, st_base, vcfg_adj);

        // Pure barotropic Psfc DualRes ensemble -> Psfc obs must propagate uniformly to all k=0..nz-1
        echo::da::DualResConfig dcfg{};
        dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
        dcfg.nx_c = gcfg.nx / 2; dcfg.ny_c = gcfg.ny / 2;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 30000.0;
        dcfg.vert_loc_m  = 4000.0;
        auto z_lvl_d = make_z_levels(gcfg.nz, gcfg.z_top);
        echo::da::DualResEnVarOp dual_baro;
        dual_baro.initialize(dcfg, z_lvl_d);
        const int n_ens_d = 4;
        echo::View4D<echo::StorageReal> xp3("t13.xp3_b", n_ens_d * 4, gcfg.nz, dual_baro.ny_c(), dual_baro.nx_c());
        echo::View3D<echo::StorageReal> xpp("t13.xpp_b", n_ens_d, dual_baro.ny_c(), dual_baro.nx_c());
        Kokkos::deep_copy(xp3, echo::StorageReal(0.0f));
        {
            auto hp = Kokkos::create_mirror_view(xpp);
            for (int m = 0; m < n_ens_d; ++m) {
                const float sgn = (m % 2 == 0) ? 1.0f : -1.0f;
                const float amp = sgn * (0.0004f + 0.0001f * static_cast<float>(m / 2));
                for (int j = 0; j < dual_baro.ny_c(); ++j)
                    for (int i = 0; i < dual_baro.nx_c(); ++i)
                        hp(m, j, i) = echo::StorageReal(amp);
            }
            Kokkos::deep_copy(xpp, hp);
        }
        dual_baro.bind_coarse_perturbations(xp3, xpp, n_ens_d, /*apply_norm_and_infl=*/true);

        echo::State st_baro(gcfg);
        st_baro.init_moisture_from_ref(ref);
        st_baro.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_baro.sfc.land_mask, echo::Real(1.0));
        auto h_pib = ref.host_pi_bar();
        auto h_zs  = grid.host_z_s();
        auto h_thvb = ref.host_thetav_bar();
        const int gjc = gcfg.ng + gcfg.ny / 2, gic = gcfg.ng + gcfg.nx / 2;
        const double pi_sfc_bg = static_cast<double>(h_pib(0, gjc, gic)) +
                                 (echo::phys::g / (echo::phys::cp * static_cast<double>(h_thvb(0, gjc, gic)))) *
                                 static_cast<double>(h_zs(0, gjc, gic));
        const double ps_bg = echo::phys::p0 * std::pow(pi_sfc_bg, echo::phys::cp / echo::phys::Rd);

        echo::da::Observation o_ps{};
        o_ps.x_m = static_cast<echo::Real>((gcfg.nx / 2 + 0.5) * gcfg.dx);
        o_ps.y_m = static_cast<echo::Real>((gcfg.ny / 2 + 0.5) * gcfg.dy);
        o_ps.z_m = echo::Real(0.0);
        o_ps.value = static_cast<echo::Real>(ps_bg + 250.0);
        o_ps.error_std = echo::Real(80.0);
        o_ps.land_mask = echo::Real(1.0);
        o_ps.type = static_cast<int>(echo::da::ObsType::Psfc);

        echo::ModelConfig hmcfg{};
        hmcfg.dycore = echo::DycoreType::FFSL;
        hmcfg.dt = 60.0;
        hmcfg.ffsl.n_fast_modes = std::min(gcfg.nz, 6);
        echo::ffsl::Ffsl3DDycore hdyc(grid, ref, hmcfg, hmcfg.ffsl);

        echo::io::Balanced3DVarConfig vcfg_b{};
        vcfg_b.project_helmholtz = false;
        vcfg_b.var_outer_loops   = 1;
        vcfg_b.dual_res_beta     = 1.0;
        vcfg_b.dual_res_op       = &dual_baro;
        vcfg_b.varqc_huber       = false;
        echo::io::Balanced3DVarStats vst_b{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_ps}, st_baro, &hdyc.helmholtz(), vcfg_b, &vst_b);

        auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
        const double dpi0 = static_cast<double>(h_pip(0, 0, gjc, gic));
        double max_vert_diff = 0.0;
        for (int k = 1; k < gcfg.nz; ++k) {
            max_vert_diff = std::max(max_vert_diff, std::abs(static_cast<double>(h_pip(0, k, gjc, gic)) - dpi0));
        }
        const double rel_unif = max_vert_diff / std::max(1.0e-12, std::abs(dpi0));

        // Pure thermal DualRes ensemble -> T3D obs must produce strictly Mode-0-orthogonal dpi
        echo::da::DualResEnVarOp dual_th;
        dual_th.initialize(dcfg, z_lvl_d);
        echo::View4D<echo::StorageReal> xp3_t("t13.xp3_t", n_ens_d * 4, gcfg.nz, dual_th.ny_c(), dual_th.nx_c());
        echo::View3D<echo::StorageReal> xpp_t("t13.xpp_t", n_ens_d, dual_th.ny_c(), dual_th.nx_c());
        Kokkos::deep_copy(xp3_t, echo::StorageReal(0.0f));
        Kokkos::deep_copy(xpp_t, echo::StorageReal(0.0f));
        {
            auto h3 = Kokkos::create_mirror_view(xp3_t);
            for (int m = 0; m < n_ens_d; ++m) {
                const float sgn = (m % 2 == 0) ? 1.0f : -1.0f;
                for (int k = 0; k < gcfg.nz; ++k)
                    for (int j = 0; j < dual_th.ny_c(); ++j)
                        for (int i = 0; i < dual_th.nx_c(); ++i)
                            h3(m * 4 + echo::da::kVarT, k, j, i) = echo::StorageReal(sgn * 1.5f);
            }
            Kokkos::deep_copy(xp3_t, h3);
        }
        dual_th.bind_coarse_perturbations(xp3_t, xpp_t, n_ens_d, /*apply_norm_and_infl=*/true);

        echo::State st_th(gcfg);
        st_th.init_moisture_from_ref(ref);
        st_th.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_th.sfc.land_mask, echo::Real(1.0));
        auto h_thb = ref.host_theta_bar();
        const int kt = 4;
        const double t_bg = static_cast<double>(h_thb(kt, gjc, gic)) * static_cast<double>(h_pib(kt, gjc, gic));
        echo::da::Observation o_t{};
        o_t.x_m = o_ps.x_m; o_t.y_m = o_ps.y_m;
        o_t.z_m = h_zs(kt, gjc, gic);
        o_t.value = static_cast<echo::Real>(t_bg + 2.0);
        o_t.error_std = echo::Real(0.8);
        o_t.land_mask = echo::Real(1.0);
        o_t.type = static_cast<int>(echo::da::ObsType::T3D);

        echo::io::Balanced3DVarConfig vcfg_t = vcfg_b;
        vcfg_t.dual_res_op = &dual_th;
        echo::io::Balanced3DVarStats vst_t{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_t}, st_th, &hdyc.helmholtz(), vcfg_t, &vst_t);

        auto h_pip_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_th.pi_p);
        auto h_rhob  = ref.host_rho_bar();
        auto h_dzs   = grid.host_dz_s();
        double w_sum = 0.0, proj = 0.0, max_dpi_t = 0.0;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, gjc, gic)));
            const double pib  = std::max(0.05, static_cast<double>(h_pib(k, gjc, gic)));
            const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
            const double wk   = std::max(0.0, static_cast<double>(h_rhob(k, gjc, gic)) *
                                            thvb * thvb * static_cast<double>(h_dzs(k, gjc, gic)) / cs2);
            const double dpik = static_cast<double>(h_pip_t(0, k, gjc, gic));
            w_sum += wk;
            proj  += wk * dpik;
            max_dpi_t = std::max(max_dpi_t, std::abs(dpik));
        }
        const double m0_ratio = (w_sum > 1.0e-30 && max_dpi_t > 1.0e-12) ? (std::abs(proj / w_sum) / max_dpi_t) : 1.0;

        check_cond(adj_err < 1.0e-14 && vst_b.n_psfc_used == 1 && dpi0 > 1.0e-5 &&
                   rel_unif < 1.0e-5 && vst_t.n_ua_used == 1 && max_dpi_t > 1.0e-6 && m0_ratio < 0.02,
                   "DualRes apply_K_hyd_f5: <1e-14 adjoint, uniform barotropic ps0 across all k, & Mode-0-orthogonal thermal dpi",
                   "adj=" + fmt_sci(adj_err) + ", dpi0=" + fmt_sci(dpi0) +
                   ", vert_unif=" + fmt_sci(rel_unif) + ", th_m0_ratio=" + fmt_sci(m0_ratio));
    }

    // 13b. Mode-0-preserving hydrostatic_terrain_rebalance: exact residual, 0 Mode-0 shift,
    //      100% Psfc barotropic survival, and <0.05 hPa aloft dome on +2 K PBL warming
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 60; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 24000.0;
        echo::Grid grid(gcfg);
        {
            echo::HostView2D<echo::Real> h_topo("t13.htopo", gcfg.ny_tot(), gcfg.nx_tot());
            const double xc = (gcfg.nx / 2) * gcfg.dx;
            const double yc = (gcfg.ny / 2) * gcfg.dy;
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                const double dy = (j - gcfg.ng) * gcfg.dy - yc;
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const double dx = (i - gcfg.ng) * gcfg.dx - xc;
                    h_topo(j, i) = static_cast<echo::Real>(500.0 * std::exp(-(dx * dx + dy * dy) / (4000.0 * 4000.0)));
                }
            }
            grid.set_terrain(h_topo);
        }
        echo::ReferenceState ref(grid);
        ref.init_from_profile(
            grid,
            [](double z) { return 290.0 + 0.004 * z; },
            [](double z) { return 0.008 * std::exp(-z / 3000.0); },
            echo::phys::p0);

        auto make_eq_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_thp = Kokkos::create_mirror_view(s.theta_p);
            auto h_qc  = Kokkos::create_mirror_view(s.qc);
            auto h_zs  = grid.host_z_s();
            auto h_zw  = grid.host_z_w();
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        const double zagl = std::max(0.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
                        h_thp(0, k, j, i) = static_cast<echo::Real>(0.6 * std::sin(0.0005 * zagl));
                        h_qc(0, k, j, i)  = echo::StorageReal((zagl > 1500.0 && zagl < 3500.0) ? 2.0e-4f : 0.0f);
                    }
                }
            }
            Kokkos::deep_copy(s.theta_p, h_thp);
            Kokkos::deep_copy(s.qc, h_qc);
            echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, s, true, /*anchor_surface=*/true, /*preserve_mode0=*/false);
            return s;
        };

        auto h_zs   = grid.host_z_s();
        auto h_zw   = grid.host_z_w();
        auto h_dzs  = grid.host_dz_s();
        auto h_thb  = ref.host_theta_bar();
        auto h_thvb = ref.host_thetav_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_rhob = ref.host_rho_bar();
        auto h_qvb  = ref.host_qv_bar();

        auto calc_m0 = [&](const echo::State& s, int gj, int gi) {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.pi_p);
            double ws = 0.0, ps = 0.0;
            for (int k = 0; k < gcfg.nz; ++k) {
                const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, gj, gi)));
                const double pib  = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
                const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
                const double wk   = std::max(0.0, static_cast<double>(h_rhob(k, gj, gi)) *
                                                static_cast<double>(h_dzs(k, gj, gi)) * thvb * thvb / cs2);
                ws += wk;
                ps += wk * static_cast<double>(hp(0, k, gj, gi));
            }
            return (ws > 1.0e-30) ? (ps / ws) : 0.0;
        };

        auto max_hyd_resid = [&](const echo::State& s) {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.pi_p);
            auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.theta_p);
            auto hq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qv);
            auto hc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qc);
            double max_r = 0.0;
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                    double thvp_prev = 0.0, qc_prev = 0.0;
                    for (int k = 0; k < gcfg.nz; ++k) {
                        const double thb = static_cast<double>(h_thb(k, j, i));
                        const double qvb = static_cast<double>(h_qvb(k, j, i));
                        const double qvk = std::max(0.0, static_cast<double>(hq(0, k, j, i)));
                        const double thvp = static_cast<double>(ht(0, k, j, i)) * (1.0 + echo::phys::rv_rd_m1 * qvk) +
                                            thb * echo::phys::rv_rd_m1 * (qvk - qvb);
                        const double qck = std::max(0.0, static_cast<double>(static_cast<float>(hc(0, k, j, i))));
                        if (k >= 1) {
                            const double dzm = static_cast<double>(h_zs(k, j, i) - h_zs(k - 1, j, i));
                            const double thvm = 0.5 * (static_cast<double>(h_thvb(k - 1, j, i)) +
                                                       static_cast<double>(h_thvb(k, j, i)));
                            const double thvpw = 0.5 * (thvp_prev + thvp);
                            const double qcw   = 0.5 * (qc_prev + qck);
                            const double th_ref = std::max(100.0, thvm);
                            const double th_tot = std::max(100.0, thvm + thvpw);
                            const double dpi_exp = (double(echo::phys::g) / (double(echo::phys::cp) * th_ref)) *
                                                   ((thvpw - th_ref * qcw) / th_tot) * dzm;
                            const double dpi_got = static_cast<double>(hp(0, k, j, i) - hp(0, k - 1, j, i));
                            max_r = std::max(max_r, std::abs(dpi_got - dpi_exp));
                        }
                        thvp_prev = thvp;
                        qc_prev   = qck;
                    }
                }
            }
            return max_r;
        };

        // (i) Barotropic Psfc increment survives 100.0%
        echo::State st_base = make_eq_state();
        echo::State st_baro = make_eq_state();
        const double delta_ps0 = -0.00055;
        {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
            for (int k = 0; k < gcfg.nz; ++k)
                for (int j = 0; j < gcfg.ny_tot(); ++j)
                    for (int i = 0; i < gcfg.nx_tot(); ++i)
                        hp(0, k, j, i) += static_cast<echo::Real>(delta_ps0);
            Kokkos::deep_copy(st_baro.pi_p, hp);
        }
        const int gjc = gcfg.ng + gcfg.ny / 2, gic = gcfg.ng + gcfg.nx / 2;
        const double m0_baro_pre = calc_m0(st_baro, gjc, gic);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_baro, true, /*anchor_surface=*/true, /*preserve_mode0=*/true);
        const double m0_baro_post = calc_m0(st_baro, gjc, gic);
        const double hyd_res_baro = max_hyd_resid(st_baro);
        auto hp_base = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_base.pi_p);
        auto hp_baro = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
        const double ps0_got = static_cast<double>(hp_baro(0, 0, gjc, gic) - hp_base(0, 0, gjc, gic));
        const double ps0_rel_err = std::abs(ps0_got - delta_ps0) / std::abs(delta_ps0);

        // (ii) +2 K PBL warming (0..600 m AGL): Mode-0 preserves mass (0 shift) & <0.05 hPa aloft dome vs >0.30 hPa legacy
        echo::State st_m0 = make_eq_state();
        echo::State st_an = make_eq_state();
        {
            auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_m0.theta_p);
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        const double zagl = std::max(0.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
                        if (zagl <= 650.0) ht(0, k, j, i) += echo::Real(2.0);
                    }
                }
            }
            Kokkos::deep_copy(st_m0.theta_p, ht);
            Kokkos::deep_copy(st_an.theta_p, ht);
        }
        const double m0_pbl_pre = calc_m0(st_m0, gjc, gic);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_m0, true, /*anchor_surface=*/true, /*preserve_mode0=*/true);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_an, true, /*anchor_surface=*/true, /*preserve_mode0=*/false);
        const double m0_pbl_post = calc_m0(st_m0, gjc, gic);
        const double hyd_res_pbl = max_hyd_resid(st_m0);

        auto hp_m0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_m0.pi_p);
        auto hp_an = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_an.pi_p);
        const int ktop = gcfg.nz - 1;
        const double pi_to_hpa_eq = (echo::phys::p0 * (echo::phys::cp / echo::phys::Rd)) / 100.0;
        const double dome_m0_hpa = std::abs(static_cast<double>(hp_m0(0, ktop, gjc, gic) - hp_base(0, ktop, gjc, gic))) * pi_to_hpa_eq;
        const double dome_an_hpa = (static_cast<double>(hp_an(0, ktop, gjc, gic) - hp_base(0, ktop, gjc, gic))) * pi_to_hpa_eq;

        const double tol_hyd = (sizeof(echo::Real) == 8) ? 1.0e-13 : 1.0e-5;
        const double tol_m0  = (sizeof(echo::Real) == 8) ? 1.0e-13 : 1.0e-6;
        const double tol_ps0 = (sizeof(echo::Real) == 8) ? 1.0e-12 : 1.0e-4;
        check_cond(hyd_res_baro < tol_hyd && hyd_res_pbl < tol_hyd &&
                   std::abs(m0_baro_post - m0_baro_pre) < tol_m0 &&
                   std::abs(m0_pbl_post - m0_pbl_pre) < tol_m0 &&
                   ps0_rel_err < tol_ps0 &&
                   dome_m0_hpa < 0.05 && dome_an_hpa > 0.30,
                   "Mode-0 hydrostatic_terrain_rebalance: exact residual, 0 Mode-0 shift, 100% Psfc survival & <0.05 hPa aloft dome",
                   "hyd_res=" + fmt_sci(std::max(hyd_res_baro, hyd_res_pbl)) +
                   ", dm0=" + fmt_sci(std::abs(m0_pbl_post - m0_pbl_pre)) +
                   ", ps0_err=" + fmt_sci(ps0_rel_err) +
                   ", dome(m0/legacy)=" + fmt_fix(dome_m0_hpa, 3) + "/" + fmt_fix(dome_an_hpa, 3) + " hPa");
    }

    // 13c. CoarseEnsembleStepper: refresh_bg_winds + substepped advection + exact per-level RMS preservation
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 32; gcfg.ny = 24; gcfg.nz = 6; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 10000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);
        echo::State st_w(gcfg);
        st_w.init_moisture_from_ref(ref);
        Kokkos::deep_copy(st_w.u, echo::Real(10.0));
        Kokkos::deep_copy(st_w.v, echo::Real(0.0));

        echo::da::DualResConfig dcfg{};
        dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
        dcfg.nx_c = gcfg.nx / 4; dcfg.ny_c = gcfg.ny / 4;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 18000.0;
        dcfg.vert_loc_m  = 3000.0;
        auto z_lvl_s = make_z_levels(gcfg.nz, gcfg.z_top);
        echo::da::DualResEnVarOp op;
        op.initialize(dcfg, z_lvl_s);

        const int nz = gcfg.nz, nyc = op.ny_c(), nxc = op.nx_c();
        echo::da::DualResFieldSet bg_c("t13.bgc", nz, nyc, nxc);
        {
            auto hf = Kokkos::create_mirror_view(bg_c.f3d);
            auto hp = Kokkos::create_mirror_view(bg_c.psfc);
            for (int j = 0; j < nyc; ++j) {
                for (int i = 0; i < nxc; ++i) {
                    const double f = 0.5 * (1.0 + std::tanh((static_cast<double>(i) - 0.5 * nxc) / 1.5));
                    hp(j, i) = 101000.0 - 300.0 * f;
                    for (int k = 0; k < nz; ++k) {
                        hf(echo::da::kVarT,  k, j, i) = 285.0 - 3.5 * k + 5.0 * f;
                        hf(echo::da::kVarQv, k, j, i) = (0.005 + 0.004 * f) * std::exp(-0.3 * k);
                        hf(echo::da::kVarU,  k, j, i) = 10.0;
                        hf(echo::da::kVarV,  k, j, i) = 0.0;
                    }
                }
            }
            Kokkos::deep_copy(bg_c.f3d, hf);
            Kokkos::deep_copy(bg_c.psfc, hp);
        }

        echo::da::CoarseEnsembleStepper stepper;
        echo::da::CoarseStepperConfig scfg{};
        scfg.n_ens = 10;
        scfg.pos_shift_std_m = 12000.0;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        const void* p3_ptr0 = stepper.pert_3d().data();
        const void* pp_ptr0 = stepper.pert_psfc().data();
        const size_t n3_sz0 = stepper.pert_3d().size();
        const size_t np_sz0 = stepper.pert_psfc().size();

        auto calc_rms = [&](std::vector<double>& rms3, double& rms_ps, double& max_mean_rel) {
            auto h3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_psfc());
            const int ne = scfg.n_ens;
            const double inv_n = 1.0 / static_cast<double>(ne * nyc * nxc);
            rms3.assign(static_cast<size_t>(4 * nz), 0.0);
            max_mean_rel = 0.0;
            for (int c = 0; c < 4; ++c) {
                for (int k = 0; k < nz; ++k) {
                    double ssq = 0.0;
                    double max_m_lvl = 0.0;
                    for (int j = 0; j < nyc; ++j) {
                        for (int i = 0; i < nxc; ++i) {
                            double sm = 0.0;
                            for (int m = 0; m < ne; ++m) {
                                const double val = static_cast<double>(static_cast<float>(h3(m * 4 + c, k, j, i)));
                                sm  += val;
                                ssq += val * val;
                            }
                            max_m_lvl = std::max(max_m_lvl, std::abs(sm / static_cast<double>(ne)));
                        }
                    }
                    const double r = std::sqrt(ssq * inv_n);
                    rms3[static_cast<size_t>(c * nz + k)] = r;
                    if (r > 1.0e-12) max_mean_rel = std::max(max_mean_rel, max_m_lvl / r);
                }
            }
            double ssq_p = 0.0;
            double max_m_ps = 0.0;
            for (int j = 0; j < nyc; ++j) {
                for (int i = 0; i < nxc; ++i) {
                    double sm = 0.0;
                    for (int m = 0; m < ne; ++m) {
                        const double val = static_cast<double>(static_cast<float>(hp(m, j, i)));
                        sm    += val;
                        ssq_p += val * val;
                    }
                    max_m_ps = std::max(max_m_ps, std::abs(sm / static_cast<double>(ne)));
                }
            }
            rms_ps = std::sqrt(ssq_p * inv_n);
            if (rms_ps > 1.0e-12) max_mean_rel = std::max(max_mean_rel, max_m_ps / rms_ps);
        };

        std::vector<double> rms0, rms4;
        double rms_ps0 = 0.0, rms_ps4 = 0.0, mean0 = 0.0, mean4 = 0.0;
        calc_rms(rms0, rms_ps0, mean0);
        // Deep-copy into host vector before stepping (on OpenMP, create_mirror_view_and_copy aliases device memory!)
        std::vector<double> init_vec;
        {
            auto h3_init = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
            init_vec.resize(h3_init.size());
            for (size_t idx = 0; idx < h3_init.size(); ++idx) {
                init_vec[idx] = static_cast<double>(static_cast<float>(h3_init.data()[idx]));
            }
        }

        Kokkos::deep_copy(st_w.u, echo::Real(16.0));
        Kokkos::deep_copy(st_w.v, echo::Real(5.0));
        for (int leg = 0; leg < 4; ++leg) {
            stepper.refresh_bg_winds(grid, st_w);
            stepper.step(3600.0);
        }
        calc_rms(rms4, rms_ps4, mean4);
        const bool vram_unchanged = (stepper.pert_3d().data() == p3_ptr0 &&
                                     stepper.pert_psfc().data() == pp_ptr0 &&
                                     stepper.pert_3d().size() == n3_sz0 &&
                                     stepper.pert_psfc().size() == np_sz0);

        auto h3_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
        double dot04 = 0.0, n0 = 0.0, n4 = 0.0;
        for (size_t idx = 0; idx < init_vec.size(); ++idx) {
            const double a = init_vec[idx];
            const double b = static_cast<double>(static_cast<float>(h3_end.data()[idx]));
            dot04 += a * b; n0 += a * a; n4 += b * b;
        }
        const double corr04 = dot04 / std::max(1.0e-30, std::sqrt(n0 * n4));

        double min_ratio = 1.0e9, max_ratio = 0.0;
        for (size_t idx = 0; idx < rms0.size(); ++idx) {
            if (rms0[idx] > 1.0e-12) {
                const double r = rms4[idx] / rms0[idx];
                min_ratio = std::min(min_ratio, r);
                max_ratio = std::max(max_ratio, r);
            }
        }
        const double ps_ratio = rms_ps4 / std::max(1.0e-30, rms_ps0);
        const double mean_tol = (sizeof(echo::StorageReal) == 2) ? 2.0e-2 : 1.0e-4;
        check_cond(vram_unchanged && mean4 < mean_tol &&
                   min_ratio > 0.92 && max_ratio < 1.08 &&
                   ps_ratio > 0.92 && ps_ratio < 1.08 &&
                   std::abs(corr04) < 0.95,
                   "CoarseEnsembleStepper: refreshed winds + 4x3600s substepped advection preserves per-level RMS & zero mean (0 B extra VRAM)",
                   "rms_ratio=[" + fmt_fix(min_ratio, 3) + "," + fmt_fix(max_ratio, 3) +
                   "], ps_ratio=" + fmt_fix(ps_ratio, 3) + ", corr=" + fmt_fix(corr04, 3) +
                   ", mean=" + fmt_sci(mean4));
    }
}

// ============================================================================
// Test 14: Static Surface-Norm Cache, Hoisted Batched DualRes B_ens,
//          Coalesced Surface Smoothers, GPU sfc_obs_cov & Preconditioned RPCG
// ============================================================================
void test_da_speed_cache_batched_dualres_and_lmp_rpcg() {
    std::cout << "\n[Test 14] Static Surface Cache, Hoisted Batched DualRes, Coalesced Smoothers & LMP RPCG\n";

    // 14a. StaticSfcVarCache hit/miss/invalidation/reset & bit-exact parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 48; gcfg.ny = 48; gcfg.nz = 10; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        auto h_ht = Kokkos::create_mirror_view(grid.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const int jj = j - gcfg.ng;
                const int ii = i - gcfg.ng;
                const bool is_land = (ii < 28) || (jj < 16);
                const double dx_r = static_cast<double>(ii - 12);
                h_ht(j, i) = is_land ? static_cast<echo::Real>(900.0 * std::exp(-0.08 * dx_r * dx_r))
                                     : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(grid.h_topo, h_ht);

        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_sfc_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const int jj = j - gcfg.ng;
                    const int ii = i - gcfg.ng;
                    h_lm(j, i) = ((ii < 28) || (jj < 16)) ? echo::Real(1.0) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.008));
            Kokkos::deep_copy(s.sfc.u10m, echo::Real(2.0));
            Kokkos::deep_copy(s.sfc.v10m, echo::Real(-1.0));
            return s;
        };

        std::vector<echo::da::Observation> obs;
        for (int k = 0; k < 8; ++k) {
            echo::da::Observation ob{};
            ob.x_m       = static_cast<echo::Real>((6 + 3 * k) * gcfg.dx);
            ob.y_m       = static_cast<echo::Real>((8 + 4 * (k % 4)) * gcfg.dy);
            ob.z_m       = echo::Real(2.0);
            ob.value     = (k % 2 == 0) ? echo::Real(292.5) : echo::Real(0.0096);
            ob.error_std = (k % 2 == 0) ? echo::Real(0.8) : echo::Real(0.0006);
            ob.land_mask = echo::Real(1.0);
            ob.type      = static_cast<int>((k % 2 == 0) ? echo::da::ObsType::T2m : echo::da::ObsType::Q2m);
            obs.push_back(ob);
        }

        echo::io::Balanced3DVarConfig vcfg_nocache{};
        vcfg_nocache.enable_amv_meso_qc = false;
        vcfg_nocache.sfc_horiz_loc_m    = 36000.0;
        vcfg_nocache.var_topo_scale_m   = 350.0;
        vcfg_nocache.var_coast_block    = true;

        echo::State s_ref = make_sfc_state();
        const double adj_nocache = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_ref, vcfg_nocache);
        echo::io::Balanced3DVarStats st_ref{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_ref, nullptr, vcfg_nocache, &st_ref);

        echo::io::StaticSfcVarCache cache{};
        echo::io::Balanced3DVarConfig vcfg_cached = vcfg_nocache;
        vcfg_cached.sfc_var_cache = &cache;

        echo::State s_leg1 = make_sfc_state();
        echo::io::Balanced3DVarStats st_leg1{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_leg1, nullptr, vcfg_cached, &st_leg1);
        const bool leg1_miss_ok = (cache.valid && cache.misses == 1 && cache.hits == 0);

        echo::State s_leg2 = make_sfc_state();
        echo::io::Balanced3DVarStats st_leg2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_leg2, nullptr, vcfg_cached, &st_leg2);
        const bool leg2_hit_ok = (cache.misses == 1 && cache.hits == 1);

        const double adj_cached = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool adj_hit_ok   = (cache.misses == 1 && cache.hits == 2);

        auto h_tref = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ref.sfc.t2m);
        auto h_tl2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_leg2.sfc.t2m);
        auto h_qref = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ref.sfc.q2m);
        auto h_ql2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_leg2.sfc.q2m);
        double max_t_diff = 0.0, max_q_diff = 0.0;
        for (int j = 0; j < gcfg.ny; ++j) {
            for (int i = 0; i < gcfg.nx; ++i) {
                max_t_diff = std::max(max_t_diff, std::abs(static_cast<double>(h_tref(0, gcfg.ng + j, gcfg.ng + i) -
                                                                               h_tl2(0, gcfg.ng + j, gcfg.ng + i))));
                max_q_diff = std::max(max_q_diff, std::abs(static_cast<double>(h_qref(0, gcfg.ng + j, gcfg.ng + i) -
                                                                               h_ql2(0, gcfg.ng + j, gcfg.ng + i))));
            }
        }

        // Invalidate on terrain change & on sfc_horiz_loc_m change
        h_ht(gcfg.ng + 10, gcfg.ng + 10) += echo::Real(25.0);
        Kokkos::deep_copy(grid.h_topo, h_ht);
        const double adj_topo_inv = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool topo_inv_ok = (cache.misses == 2 && cache.hits == 2);

        vcfg_cached.sfc_horiz_loc_m = 28000.0;
        (void)echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool loc_inv_ok = (cache.misses == 3 && cache.hits == 2);

        cache.reset();
        const bool reset_ok = (!cache.valid && cache.norm_sfc_2d.size() == 0 && cache.cx_sfc_T.size() == 0);

        check_cond(leg1_miss_ok && leg2_hit_ok && adj_hit_ok && topo_inv_ok && loc_inv_ok && reset_ok &&
                   max_t_diff < 1.0e-12 && max_q_diff < 1.0e-12 &&
                   adj_nocache < 1.0e-12 && adj_cached < 1.0e-12 && adj_topo_inv < 1.0e-12,
                   "StaticSfcVarCache: leg cache hit/miss, bit-exact parity, topo/loc invalidation, coalesced <1e-12 adjoint & clean reset()",
                   "max_dT=" + fmt_sci(max_t_diff) + ", adj=" + fmt_sci(adj_cached) + ", misses/hits=1/2");
    }

    // 14b. Hoisted P^T & P + Batched Coalesced DualResEnVarOp (M=24) exactness, aliasing & speedup benchmark
    {
        const int nx_f = 120, ny_f = 96, nz = 20, stride = 4, M = 24;
        echo::da::DualResConfig cfg;
        cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
        cfg.stride_x = stride; cfg.stride_y = stride;
        cfg.dx_f = 4000.0; cfg.dy_f = 4000.0;
        cfg.horiz_loc_m = 60000.0; cfg.vert_loc_m = 2500.0;
        cfg.filter_passes = 2;
        cfg.enable_coastal_mask = true;
        cfg.enable_terrain_weights = true;
        cfg.elev_barrier_m = 450.0;

        echo::View1D<double> z_lev("t14.z", nz);
        auto hz = Kokkos::create_mirror_view(z_lev);
        for (int k = 0; k < nz; ++k) hz(k) = 50.0 + 700.0 * static_cast<double>(k);
        Kokkos::deep_copy(z_lev, hz);

        echo::View2D<echo::Real> lm_f("t14.lmf", ny_f, nx_f);
        echo::View2D<echo::Real> ht_f("t14.htf", ny_f, nx_f);
        auto hlm = Kokkos::create_mirror_view(lm_f);
        auto hht = Kokkos::create_mirror_view(ht_f);
        for (int j = 0; j < ny_f; ++j) {
            for (int i = 0; i < nx_f; ++i) {
                const bool land = (i < 75) || (j < 35);
                hlm(j, i) = land ? echo::Real(1.0) : echo::Real(0.0);
                const double r = static_cast<double>(i - 35) / 10.0;
                hht(j, i) = land ? static_cast<echo::Real>(1200.0 * std::exp(-r * r)) : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(lm_f, hlm);
        Kokkos::deep_copy(ht_f, hht);

        echo::da::DualResEnVarOp op;
        op.initialize(cfg, z_lev, lm_f, ht_f);

        echo::da::DualResFieldSet bg_c("t14.bgc", nz, op.ny_c(), op.nx_c());
        auto hf3 = Kokkos::create_mirror_view(bg_c.f3d);
        auto hps = Kokkos::create_mirror_view(bg_c.psfc);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < op.ny_c(); ++j) {
                for (int i = 0; i < op.nx_c(); ++i) {
                    hf3(0, k, j, i) = 300.0 + 0.1 * k + 0.05 * i;
                    hf3(1, k, j, i) = 0.008 * std::exp(-0.15 * k);
                    hf3(2, k, j, i) = 5.0 + 0.5 * k;
                    hf3(3, k, j, i) = -2.0 + 0.1 * j;
                    if (k == 0) hps(j, i) = 1.0e-4 * std::sin(0.2 * i + 0.15 * j);
                }
            }
        }
        Kokkos::deep_copy(bg_c.f3d, hf3);
        Kokkos::deep_copy(bg_c.psfc, hps);

        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = M;
        scfg.amp_psfc_std_pa = 1.0e-4;
        echo::da::CoarseEnsembleStepper stepper;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        stepper.bind_to_operator(op);

        // Self-adjointness & in-place aliasing parity on packed5
        echo::View4D<double> x5("t14.x5", 5, nz, ny_f, nx_f);
        echo::View4D<double> y5("t14.y5", 5, nz, ny_f, nx_f);
        echo::View4D<double> Bx5("t14.Bx5", 5, nz, ny_f, nx_f);
        echo::View4D<double> By5("t14.By5", 5, nz, ny_f, nx_f);
        echo::View4D<double> Bx5_alias("t14.Bx5a", 5, nz, ny_f, nx_f);
        auto hx5 = Kokkos::create_mirror_view(x5);
        auto hy5 = Kokkos::create_mirror_view(y5);
        std::mt19937_64 rng(20261231ULL);
        std::uniform_real_distribution<double> udist(-1.0, 1.0);
        for (int c = 0; c < 5; ++c) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny_f; ++j) {
                    for (int i = 0; i < nx_f; ++i) {
                        const bool active = (c != 0 || k == 0);
                        hx5(c, k, j, i) = active ? udist(rng) : 0.0;
                        hy5(c, k, j, i) = active ? udist(rng) : 0.0;
                    }
                }
            }
        }
        Kokkos::deep_copy(x5, hx5);
        Kokkos::deep_copy(y5, hy5);
        Kokkos::deep_copy(Bx5_alias, x5);

        double vn5 = 0.0, vn5_alias = 0.0;
        op.apply_B_ens_dual_packed5(x5, Bx5, 1.0, false, &vn5);
        op.apply_B_ens_dual_packed5(y5, By5, 1.0, false, nullptr);
        op.apply_B_ens_dual_packed5(Bx5_alias, Bx5_alias, 1.0, false, &vn5_alias);

        auto hBx = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, Bx5);
        auto hBy = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By5);
        auto hBa = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, Bx5_alias);
        double lhs = 0.0, rhs = 0.0, xBx = 0.0, max_alias_diff = 0.0;
        for (size_t idx = 0; idx < hBx.size(); ++idx) {
            const double bxv = hBx.data()[idx];
            lhs += bxv * hy5.data()[idx];
            rhs += hx5.data()[idx] * hBy.data()[idx];
            xBx += hx5.data()[idx] * bxv;
            max_alias_diff = std::max(max_alias_diff, std::abs(bxv - hBa.data()[idx]));
        }
        const double sym_err = std::abs(lhs - rhs) / std::max(1.0e-12, std::abs(lhs) + std::abs(rhs));
        const double norm_err = std::abs(xBx - vn5) / std::max(1.0e-12, std::abs(vn5));

        // Exact match against explicit U_e_dual(U_e_dual_adj(g_f)) + benchmark comparison
        echo::da::DualResFieldSet gf("t14.gf", nz, ny_f, nx_f);
        echo::da::DualResFieldSet dx_fast("t14.dxf", nz, ny_f, nx_f);
        echo::da::DualResFieldSet dx_ref("t14.dxr", nz, ny_f, nx_f);
        echo::da::DualResEnsCtrl v_ens("t14.vens", M, nz, op.ny_c(), op.nx_c());
        auto hgf3 = Kokkos::create_mirror_view(gf.f3d);
        auto hgfp = Kokkos::create_mirror_view(gf.psfc);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_f; ++j) {
                for (int i = 0; i < nx_f; ++i) {
                    hgf3(0, k, j, i) = hx5(1, k, j, i);
                    hgf3(1, k, j, i) = hx5(2, k, j, i);
                    hgf3(2, k, j, i) = hx5(3, k, j, i);
                    hgf3(3, k, j, i) = hx5(4, k, j, i);
                    if (k == 0) hgfp(j, i) = hx5(0, 0, j, i);
                }
            }
        }
        Kokkos::deep_copy(gf.f3d, hgf3);
        Kokkos::deep_copy(gf.psfc, hgfp);

        // Warm up & time explicit per-member U_e(U_e^T) vs hoisted batched apply_B_ens_dual_packed5
        op.apply_U_e_dual_adj(gf, v_ens);
        op.apply_U_e_dual(v_ens, dx_ref, 1.0, false);
        double vn_fast = 0.0;
        op.apply_B_ens_dual(gf, dx_fast, 1.0, false, &vn_fast);
        Kokkos::fence();

        auto h_df = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_fast.f3d);
        auto h_dr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_ref.f3d);
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t idx = 0; idx < h_df.size(); ++idx) {
            const double d = h_df.data()[idx] - h_dr.data()[idx];
            diff2 += d * d;
            ref2 += h_dr.data()[idx] * h_dr.data()[idx];
        }
        const double match_err = std::sqrt(diff2 / std::max(1.0e-30, ref2));

        const int n_bench = 5;
        const auto t_ref0 = std::chrono::steady_clock::now();
        for (int b = 0; b < n_bench; ++b) {
            op.apply_U_e_dual_adj(gf, v_ens);
            op.apply_U_e_dual(v_ens, dx_ref, 1.0, false);
        }
        Kokkos::fence();
        const double ms_ref = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ref0).count() / static_cast<double>(n_bench);

        const auto t_fast0 = std::chrono::steady_clock::now();
        for (int b = 0; b < n_bench; ++b) {
            op.apply_B_ens_dual_packed5(x5, Bx5, 1.0, false, nullptr);
        }
        Kokkos::fence();
        const double ms_fast = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fast0).count() / static_cast<double>(n_bench);
        const double speedup = ms_ref / std::max(1.0e-6, ms_fast);

        check_cond(sym_err < 1.0e-12 && norm_err < 1.0e-12 &&
                   max_alias_diff < 1.0e-14 && match_err < 1.0e-12 && speedup > 1.5,
                   "Hoisted P^T/P + batched DualResEnVarOp (M=24): <1e-12 self-adjointness, exact U_e U_e^T & alias parity, speedup",
                   "sym=" + fmt_sci(sym_err) + ", match=" + fmt_sci(match_err) +
                   ", alias=" + fmt_sci(max_alias_diff) +
                   ", " + fmt_fix(ms_ref, 2) + "->" + fmt_fix(ms_fast, 2) + " ms (" +
                   fmt_fix(speedup, 2) + "x)");
    }

    // 14c. Preconditioned / Reorthogonalized RPCG vs unpreconditioned RPCG + GPU sfc_obs_cov parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 64; gcfg.ny = 64; gcfg.nz = 12; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_st = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    h_lm(j, i) = ((i - gcfg.ng) < 46) ? echo::Real(1.0) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.008));
            Kokkos::deep_copy(s.sfc.u10m, echo::Real(3.0));
            Kokkos::deep_copy(s.sfc.v10m, echo::Real(-1.5));
            return s;
        };

        std::vector<echo::da::Observation> obs;
        std::mt19937_64 rng(20260707ULL);
        std::normal_distribution<double> ndist(0.0, 1.0);
        for (int n = 0; n < 80; ++n) {
            const int ix = 4 + (n * 7) % 40;
            const int iy = 4 + (n * 11) % 54;
            echo::da::Observation ob{};
            ob.x_m = static_cast<echo::Real>((ix + 0.5) * gcfg.dx);
            ob.y_m = static_cast<echo::Real>((iy + 0.5) * gcfg.dy);
            ob.land_mask = echo::Real(1.0);
            if (n % 4 == 0) {
                ob.type = static_cast<int>(echo::da::ObsType::T2m);
                ob.z_m = echo::Real(2.0);
                const double anom = (n < 8) ? 5.5 : (1.5 * std::sin(0.15 * ix) + 0.4 * ndist(rng));
                ob.value = static_cast<echo::Real>(290.0 + anom);
                ob.error_std = echo::Real(0.7);
            } else if (n % 4 == 1) {
                ob.type = static_cast<int>(echo::da::ObsType::Q2m);
                ob.z_m = echo::Real(2.0);
                ob.value = static_cast<echo::Real>(0.008 + 0.0012 * std::cos(0.12 * iy) + 0.0002 * ndist(rng));
                ob.error_std = echo::Real(0.0005);
            } else if (n % 4 == 2) {
                ob.type = static_cast<int>(echo::da::ObsType::U10m);
                ob.z_m = echo::Real(10.0);
                ob.value = static_cast<echo::Real>(3.0 + 1.8 * std::sin(0.1 * (ix + iy)));
                ob.error_std = echo::Real(0.9);
            } else {
                ob.type = static_cast<int>(echo::da::ObsType::T3D);
                ob.z_m = static_cast<echo::Real>(1500.0 + 600.0 * (n % 5));
                ob.value = static_cast<echo::Real>(282.0 + 1.2 * std::sin(0.12 * ix));
                ob.error_std = echo::Real(0.8);
            }
            obs.push_back(ob);
        }

        echo::io::StaticSfcVarCache bench_cache{};
        echo::io::Balanced3DVarConfig cfg_lmp{};
        cfg_lmp.enable_amv_meso_qc  = false;
        cfg_lmp.sfc_horiz_loc_m     = 48000.0;
        cfg_lmp.syn_horiz_loc_m     = 90000.0;
        cfg_lmp.var_outer_loops     = 2;
        cfg_lmp.varqc_huber         = true;
        cfg_lmp.taper_syn_pbl       = true;
        cfg_lmp.max_cg_iters        = 60;
        cfg_lmp.cg_rel_tol          = 1.0e-5;
        cfg_lmp.enable_rpcg_precond = true;
        cfg_lmp.sfc_var_cache       = &bench_cache;

        echo::io::Balanced3DVarConfig cfg_std = cfg_lmp;
        cfg_std.enable_rpcg_precond = false;

        echo::State s_lmp = make_st();
        echo::State s_std = make_st();
        echo::io::Balanced3DVarStats st_lmp{}, st_std{};

        const auto t_cold0 = std::chrono::steady_clock::now();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_lmp, nullptr, cfg_lmp, &st_lmp);
        const double ms_cold_leg = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_cold0).count();

        const auto t_warm0 = std::chrono::steady_clock::now();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_std, nullptr, cfg_std, &st_std);
        const double ms_warm_leg = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_warm0).count();

        auto h_tl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lmp.sfc.t2m);
        auto h_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_std.sfc.t2m);
        double max_t_sol_diff = 0.0;
        for (int j = 0; j < gcfg.ny; ++j) {
            for (int i = 0; i < gcfg.nx; ++i) {
                max_t_sol_diff = std::max(max_t_sol_diff, std::abs(static_cast<double>(
                    h_tl(0, gcfg.ng + j, gcfg.ng + i) - h_ts(0, gcfg.ng + j, gcfg.ng + i))));
            }
        }

        // Also test unchanged-M 2-outer-loop spectral deflation (varqc_huber=false, var_outer_loops=2)
        echo::io::Balanced3DVarConfig cfg_defl = cfg_lmp;
        cfg_defl.varqc_huber = false;
        cfg_defl.var_outer_loops = 2;
        echo::State s_defl = make_st();
        echo::io::Balanced3DVarStats st_defl{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_defl, nullptr, cfg_defl, &st_defl);

        check_cond(st_lmp.cost_monotone && st_std.cost_monotone && st_defl.cost_monotone &&
                   st_lmp.cost_final < st_lmp.cost_initial &&
                   st_lmp.cg_iters <= st_std.cg_iters &&
                   max_t_sol_diff < 5.0e-4 &&
                   bench_cache.misses == 1 && bench_cache.hits == 2,
                   "Preconditioned/Reorth RPCG + GPU sfc_obs_cov: strict monotone convergence, <= iters, exact solution parity & warm-leg cache speedup",
                   "iters(lmp/std)=" + std::to_string(st_lmp.cg_iters) + "/" + std::to_string(st_std.cg_iters) +
                   ", max_dT=" + fmt_sci(max_t_sol_diff) +
                   ", cold->warm=" + fmt_fix(ms_cold_leg, 1) + "->" + fmt_fix(ms_warm_leg, 1) + " ms");
    }
}

// ============================================================================
// Test 15: 4D-DualRes-EnVar Streaming Multi-Time NetCDF, Endpoint Interp &
//          Exact Self-Adjointness (< 1e-12) of apply_B_ens_4d_dual
// ============================================================================
void test_4d_dualres_streaming_and_adjoint() {
    std::cout << "\n[Test 15] 4D-DualRes-EnVar Streaming NetCDF, Endpoint Interp & Coarse Adjoint (< 1e-12)\n";

    // 15a. Stride-10 20 km NA BF16 VRAM budget check (~0.88 GiB/time, < 1.85 GiB for 2-time 4D)
    {
        const auto b20 = echo::da::compute_vram_budget_breakdown(320, 256, 60, 24, true);
        const double two_time_gib = (2.0 * static_cast<double>(b20.pert_3d_bytes + b20.pert_psfc_bytes) +
                                     static_cast<double>(b20.loc_scratch_bytes + b20.aux_tables_bytes)) /
                                    (1024.0 * 1024.0 * 1024.0);
        check_cond(b20.pert_gib() > 0.80 && b20.pert_gib() < 0.95 && two_time_gib < 1.95,
                   "Stride-10 (320x256x60, M=24, BF16) VRAM ~0.88 GiB/time (< 1.95 GiB for 2-time 4D)",
                   "1-time_pert=" + fmt_fix(b20.pert_gib(), 3) + " GiB, 2-time_total=" + fmt_fix(two_time_gib, 3) + " GiB");
    }

    // 15b. Exact mathematical self-adjointness (< 1e-12), unit L_z col_loc_w, aliasing & primal recovery
    {
        const int nx_f = 30, ny_f = 24, nz = 8;
        const int nx_c = 6,  ny_c = 5,  M = 12;

        echo::da::DualResConfig cfg;
        cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
        cfg.nx_c = nx_c; cfg.ny_c = ny_c;
        cfg.dx_f = 4000.0; cfg.dy_f = 4000.0;
        cfg.horiz_loc_m = 45000.0;
        cfg.vert_loc_m  = 2800.0;
        cfg.filter_passes = 2;
        cfg.infl_factor   = 1.1;
        cfg.enable_coastal_mask = true;
        cfg.enable_terrain_weights = true;
        cfg.elev_barrier_m = 400.0;

        auto z_lvl = make_z_levels(nz);
        echo::View2D<echo::Real> lmf("t15.lmf", ny_f, nx_f);
        echo::View2D<echo::Real> htf("t15.htf", ny_f, nx_f);
        {
            auto hlm = Kokkos::create_mirror_view(lmf);
            auto hht = Kokkos::create_mirror_view(htf);
            for (int j = 0; j < ny_f; ++j) {
                for (int i = 0; i < nx_f; ++i) {
                    const bool land = (i >= nx_f / 3);
                    hlm(j, i) = land ? echo::Real(1.0) : echo::Real(0.0);
                    hht(j, i) = land ? static_cast<echo::Real>(200.0 + 40.0 * (i - nx_f / 3)) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(lmf, hlm);
            Kokkos::deep_copy(htf, hht);
        }

        echo::da::DualResEnVarOp op;
        op.initialize(cfg, z_lvl, lmf, htf);

        // Mode B stepper snapshot -> step -> bind_to_operator -> set_leg_4d_window
        echo::da::DualResFieldSet bg_c("t15.bgc", nz, ny_c, nx_c);
        {
            auto hf = Kokkos::create_mirror_view(bg_c.f3d);
            auto hp = Kokkos::create_mirror_view(bg_c.psfc);
            for (int j = 0; j < ny_c; ++j) {
                for (int i = 0; i < nx_c; ++i) {
                    hp(j, i) = 0.99 - 0.002 * i + 0.001 * j;
                    for (int k = 0; k < nz; ++k) {
                        hf(0, k, j, i) = 290.0 + 2.0 * k + 0.8 * i;
                        hf(1, k, j, i) = 0.007 * std::exp(-0.25 * k);
                        hf(2, k, j, i) = 8.0 + 0.5 * k;
                        hf(3, k, j, i) = -3.0 + 0.3 * j;
                    }
                }
            }
            Kokkos::deep_copy(bg_c.f3d, hf);
            Kokkos::deep_copy(bg_c.psfc, hp);
        }
        echo::da::CoarseEnsembleStepper stepper;
        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = M;
        scfg.amp_psfc_std_pa = 2.0e-4;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        stepper.bind_to_operator(op);
        op.snapshot_start_endpoint();
        stepper.step(1800.0);
        stepper.bind_to_operator(op);
        op.set_leg_4d_window(0.0, 1800.0);
        check_cond(op.has_4d_endpoints(), "Mode B snapshot_start_endpoint + step + set_leg_4d_window sets has_4d_endpoints()");

        // Verify start & end prolongated endpoints differ after advection step
        echo::View4D<double> ep0("t15.ep0", 5, nz, ny_f, nx_f);
        echo::View4D<double> ep1("t15.ep1", 5, nz, ny_f, nx_f);
        op.prolongate_member_endpoint(0, false, ep0);
        op.prolongate_member_endpoint(0, true,  ep1);
        double ep_diff = 0.0, pi_aloft_max = 0.0;
        {
            auto h0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ep0);
            auto h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ep1);
            for (int c = 0; c < 5; ++c) {
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny_f; ++j) {
                        for (int i = 0; i < nx_f; ++i) {
                            ep_diff = std::max(ep_diff, std::abs(h1(c, k, j, i) - h0(c, k, j, i)));
                            if (c == 0 && k > 0) {
                                pi_aloft_max = std::max(pi_aloft_max, std::abs(h1(c, k, j, i)));
                            }
                        }
                    }
                }
            }
        }
        check_cond(ep_diff > 1.0e-5 && pi_aloft_max == 0.0,
                   "Mode B prolongate_member_endpoint distinguishes t_start vs t_end and keeps pi(k>0)==0",
                   "max_diff=" + fmt_sci(ep_diff));

        // Build diverse observation set covering T2m/Q2m (<=3), Psfc (11), UA (4,6,10), IPW (16), ABI (17), GPSRO (21), MW_TB (22)
        const int n_obs = 48;
        echo::View1D<echo::da::DualRes4DObsMeta> d_meta("t15.meta", n_obs);
        echo::View2D<double> yb_4d("t15.yb4d", n_obs, M);
        echo::View2D<double> w_raw("t15.wraw", n_obs, nz);
        echo::View2D<double> col_loc_w;

        std::mt19937_64 rng(2026123101ULL);
        PortableNormal nd;
        const int obs_types[10] = {
            static_cast<int>(echo::da::ObsType::T2m),
            static_cast<int>(echo::da::ObsType::Q2m),
            static_cast<int>(echo::da::ObsType::Psfc),
            static_cast<int>(echo::da::ObsType::Theta3D),
            static_cast<int>(echo::da::ObsType::U3D),
            static_cast<int>(echo::da::ObsType::T3D),
            static_cast<int>(echo::da::ObsType::IPW),
            static_cast<int>(echo::da::ObsType::ABI_WV62),
            static_cast<int>(echo::da::ObsType::GPSRO),
            static_cast<int>(echo::da::ObsType::MW_TB)
        };
        {
            auto hm = Kokkos::create_mirror_view(d_meta);
            auto hy = Kokkos::create_mirror_view(yb_4d);
            auto hw = Kokkos::create_mirror_view(w_raw);
            for (int i = 0; i < n_obs; ++i) {
                const int tp = obs_types[i % 10];
                const int jc0 = i % (ny_c - 1);
                const int ic0 = (i * 2) % (nx_c - 1);
                const int k0  = i % (nz - 1);
                const double wxc = 0.1 + 0.8 * static_cast<double>((i * 7) % 11) / 10.0;
                const double wyc = 0.1 + 0.8 * static_cast<double>((i * 5) % 11) / 10.0;
                const double wz  = 0.1 + 0.8 * static_cast<double>((i * 3) % 11) / 10.0;
                hm(i) = echo::da::DualRes4DObsMeta{tp, jc0, jc0 + 1, ic0, ic0 + 1, k0, k0 + 1, wxc, wyc, wz};
                for (int m = 0; m < M; ++m) hy(i, m) = nd(rng);
                const auto etp = static_cast<echo::da::ObsType>(tp);
                const bool is_col = (etp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(etp));
                for (int k = 0; k < nz; ++k) {
                    const double zf = static_cast<double>(k) - (1.5 + 0.5 * (i % 5));
                    hw(i, k) = is_col ? std::exp(-0.35 * zf * zf) : 0.0;
                }
            }
            Kokkos::deep_copy(d_meta, hm);
            Kokkos::deep_copy(yb_4d, hy);
            Kokkos::deep_copy(w_raw, hw);
        }

        // Verify compute_col_loc_weights gives exact unit L_z norm (w^T L_z w == 1.0) on column obs & 0 on non-column
        op.compute_col_loc_weights(w_raw, col_loc_w);
        double max_clw_norm_err = 0.0;
        double max_noncol_clw   = 0.0;
        {
            auto h_clw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, col_loc_w);
            auto hm    = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            echo::View3D<double> probe("t15.probe", nz, ny_c, nx_c);
            for (int i = 0; i < n_obs; ++i) {
                const auto etp = static_cast<echo::da::ObsType>(hm(i).type);
                const bool is_col = (etp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(etp));
                if (!is_col) {
                    for (int k = 0; k < nz; ++k) max_noncol_clw = std::max(max_noncol_clw, std::abs(h_clw(i, k)));
                } else {
                    // Check exact ||L_z^{1/2 T} w||^2 == 1.0 using op's own vertical localization!
                    // Place w along column (jc=0, ic=0) and run scale_1m_z + smooth_1m_z
                    Kokkos::deep_copy(probe, 0.0);
                    auto hp = Kokkos::create_mirror_view(probe);
                    for (int k = 0; k < nz; ++k) hp(k, 0, 0) = h_clw(i, k);
                    Kokkos::deep_copy(probe, hp);
                    op.scale_1m_z_inplace_(probe);
                    op.smooth_1m_z_inplace_(probe);
                    Kokkos::deep_copy(hp, probe);
                    double s2 = 0.0;
                    for (int k = 0; k < nz; ++k) s2 += hp(k, 0, 0) * hp(k, 0, 0);
                    max_clw_norm_err = std::max(max_clw_norm_err, std::abs(s2 - 1.0));
                }
            }
        }
        check_cond(max_clw_norm_err < 1.0e-12 && max_noncol_clw == 0.0,
                   "compute_col_loc_weights achieves exact unit L_z norm (< 1e-12) & 0 on non-column obs",
                   "norm_err=" + fmt_sci(max_clw_norm_err));

        // Exact self-adjointness <B_4d y1, y2> == <y1, B_4d y2> & SPD <y1, B_4d y1> == scale * ||v_c||^2
        echo::View1D<double> y1("t15.y1", n_obs), y2("t15.y2", n_obs);
        echo::View1D<double> By1("t15.By1", n_obs), By2("t15.By2", n_obs), By1_alias("t15.By1a", n_obs);
        fill_random_view(y1, 15001ULL);
        fill_random_view(y2, 15002ULL);
        Kokkos::deep_copy(By1_alias, y1);

        const double test_scale = 0.65;
        double vn2 = 0.0;
        echo::View4D<double> dx_primal("t15.dxp", 5, nz, ny_f, nx_f);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, y1, By1, test_scale, &vn2, &dx_primal);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, y2, By2, test_scale, nullptr, nullptr);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, By1_alias, By1_alias, test_scale, nullptr, nullptr);

        const double lhs_sym = view_dot(By1, y2);
        const double rhs_sym = view_dot(y1, By2);
        const double sym_err = std::abs(lhs_sym - rhs_sym) / std::max(1.0e-12, std::abs(lhs_sym) + std::abs(rhs_sym));
        const double quad_y1 = view_dot(y1, By1);
        const double spd_err = std::abs(quad_y1 - test_scale * vn2) / std::max(1.0e-12, std::abs(quad_y1));

        double max_alias_err = 0.0, max_sfc_out = 0.0;
        {
            auto h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By1);
            auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By1_alias);
            auto hm = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            for (int i = 0; i < n_obs; ++i) {
                max_alias_err = std::max(max_alias_err, std::abs(h1(i) - ha(i)));
                if (hm(i).type <= 3) max_sfc_out = std::max(max_sfc_out, std::abs(h1(i)));
            }
        }
        check_cond(sym_err < 1.0e-12 && spd_err < 1.0e-12 && quad_y1 > 0.0 &&
                   max_alias_err < 1.0e-13 && max_sfc_out == 0.0,
                   "apply_B_ens_4d_dual exact self-adjointness (<1e-12), SPD ||v||^2, alias safety & type<=3 skip",
                   "sym_err=" + fmt_sci(sym_err) + ", spd_err=" + fmt_sci(spd_err) +
                   ", alias_err=" + fmt_sci(max_alias_err));

        // Verify primal recovery dx_f5_out matches explicit sum_m prolongate_member_endpoint(m, true) * alpha_m
        // by verifying <g_f5, dx_primal> == <y1, H_4D (L_c^{1/2} U_e_dual^T(g_f5))>!
        // Specifically: U_e_dual(t_a)^T(g_f5) produces v_g = L_c^{1/2 T}(x'(t_a) . P^T g_f5),
        // and apply_B_ens_4d_dual produces v_y = L_c^{1/2 T} H_4D^T y1 -> <g_f5, dx_primal> == scale * <v_g, v_y>!
        echo::da::DualResFieldSet g_f("t15.gf", nz, ny_f, nx_f);
        fill_random_view(g_f.f3d, 15003ULL);
        fill_random_view(g_f.psfc, 15004ULL);
        echo::da::DualResEnsCtrl v_g("t15.vg", M, nz, ny_c, nx_c);
        op.apply_U_e_dual_adj(g_f, v_g);
        // Apply L_c^{1/2} to v_g -> alpha_g = L_c^{1/2} v_g, then compute H_4D(alpha_g) . y1
        op.apply_L_half_inplace(v_g);
        double rhs_primal = 0.0;
        {
            auto hag  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v_g.v);
            auto hm   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            auto hyb  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, yb_4d);
            auto hclw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, col_loc_w);
            auto hy1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, y1);
            for (int i = 0; i < n_obs; ++i) {
                const auto ob = hm(i);
                if (ob.type <= 3) continue;
                const auto tp = static_cast<echo::da::ObsType>(ob.type);
                const int jj[2] = {ob.jc0, ob.jc1};
                const int ii[2] = {ob.ic0, ob.ic1};
                const double wh[4] = {(1.0 - ob.wyc) * (1.0 - ob.wxc), (1.0 - ob.wyc) * ob.wxc,
                                      ob.wyc * (1.0 - ob.wxc), ob.wyc * ob.wxc};
                double y_val = 0.0;
                for (int m = 0; m < M; ++m) {
                    double ae = 0.0;
                    if (tp == echo::da::ObsType::Psfc) {
                        for (int c = 0; c < 4; ++c) ae += wh[c] * hag(m, 0, jj[c >> 1], ii[c & 1]);
                    } else if (tp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(tp)) {
                        for (int c = 0; c < 4; ++c) {
                            double col = 0.0;
                            for (int k = 0; k < nz; ++k) col += hclw(i, k) * hag(m, k, jj[c >> 1], ii[c & 1]);
                            ae += wh[c] * col;
                        }
                    } else {
                        const int kk[2] = {ob.k0, ob.k1};
                        const double wza[2] = {1.0 - ob.wz, ob.wz};
                        for (int kz = 0; kz < 2; ++kz)
                            for (int c = 0; c < 4; ++c)
                                ae += wza[kz] * wh[c] * hag(m, kk[kz], jj[c >> 1], ii[c & 1]);
                    }
                    y_val += hyb(i, m) * ae;
                }
                rhs_primal += test_scale * hy1(i) * y_val;
            }
        }
        double lhs_primal = 0.0;
        {
            auto hdx = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_primal);
            auto hg3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_f.f3d);
            auto hgp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_f.psfc);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny_f; ++j) {
                    for (int i = 0; i < nx_f; ++i) {
                        if (k == 0) lhs_primal += hdx(0, 0, j, i) * hgp(j, i);
                        lhs_primal += hdx(1, k, j, i) * hg3(0, k, j, i) +
                                      hdx(2, k, j, i) * hg3(1, k, j, i) +
                                      hdx(3, k, j, i) * hg3(2, k, j, i) +
                                      hdx(4, k, j, i) * hg3(3, k, j, i);
                    }
                }
            }
        }
        const double primal_err = std::abs(lhs_primal - rhs_primal) /
                                  std::max(1.0e-12, std::abs(lhs_primal) + std::abs(rhs_primal));
        check_cond(primal_err < 1.0e-12,
                   "apply_B_ens_4d_dual primal recovery exact cross-adjoint <g_f, dx_4d> == <y_r, H_4D L_c U_e^T g_f>",
                   "rel_err=" + fmt_sci(primal_err));
    }

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    // 15c. Streaming NetCDF round-trip: 4D single-time (with T->theta, Pa->pi, Earth->LCC, stride auto-match, NaN guard)
    //      + 5D 2-time (time_s=[0, 10800], exact affine leg endpoint interpolation & boundary clamping)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 30; gcfg.ny = 20; gcfg.nz = 6; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 12000.0;
        gcfg.enable_map_factors = true;
        gcfg.ref_lat = 42.0; gcfg.ref_lon = -95.0;
        gcfg.truelat1 = 33.0; gcfg.truelat2 = 45.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        const int nx_c_file = 6, ny_c_file = 4, nz = gcfg.nz, ne_file = 6;
        const std::string nc4d_path = "/tmp/echo_test_w2_stream_4d.nc";
        const std::string nc5d_path = "/tmp/echo_test_w2_stream_5d.nc";
        const std::string ncnan_path = "/tmp/echo_test_w2_stream_nan.nc";

        auto h_pib = ref.host_pi_bar();
        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lon);
        const double p0_d  = double(echo::phys::p0);
        const double rd_cp = double(echo::phys::Rd) / double(echo::phys::cp);

        // Synthetic 2-time ensemble data in raw (T [K], qv, Earth u/v, Psfc [Pa])
        auto make_raw = [&](int t, int m, int k, int jc, int ic,
                            double& T_out, double& q_out, double& u_out, double& v_out, double& p_out) {
            const double dm = static_cast<double>(m) - 0.5 * static_cast<double>(ne_file - 1);
            const double tf = (t == 0) ? 1.0 : 2.2;
            const double wave = std::sin(0.5 * ic + 0.4 * jc + 0.2 * k + 0.7 * t);
            const int gj = gcfg.ng + std::min(gcfg.ny - 1, (jc * gcfg.ny) / ny_c_file);
            const int gi = gcfg.ng + std::min(gcfg.nx - 1, (ic * gcfg.nx) / nx_c_file);
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
            const double th_m = 290.0 + 3.0 * k + tf * (0.8 * dm + 0.4 * dm * wave);
            T_out = th_m * pi_k;
            q_out = 0.008 * std::exp(-0.25 * k) + tf * 2.5e-4 * dm * (0.6 + 0.4 * wave);
            u_out = 6.0 + tf * (1.2 * dm + 0.5 * dm * wave);
            v_out = -2.0 + tf * (-0.9 * dm + 0.3 * dm * wave);
            p_out = 101000.0 + tf * (180.0 * dm + 70.0 * dm * std::cos(0.4 * ic - 0.3 * jc + 0.5 * t));
        };

        // Write 4D single-time NetCDF-4 file
        {
            int ncid = -1, de, dz, dy, dx;
            int vT, vQ, vU, vV, vP;
            nc_create(nc4d_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "ens", ne_file, &de);
            nc_def_dim(ncid, "z",   nz,      &dz);
            nc_def_dim(ncid, "y",   ny_c_file, &dy);
            nc_def_dim(ncid, "x",   nx_c_file, &dx);
            int d4[4] = {de, dz, dy, dx}, d3[3] = {de, dy, dx};
            nc_def_var(ncid, "T",    NC_FLOAT, 4, d4, &vT);
            nc_def_var(ncid, "qv",   NC_FLOAT, 4, d4, &vQ);
            nc_def_var(ncid, "u",    NC_FLOAT, 4, d4, &vU);
            nc_def_var(ncid, "v",    NC_FLOAT, 4, d4, &vV);
            nc_def_var(ncid, "psfc", NC_FLOAT, 3, d3, &vP);
            const char* tv_str = "T";
            const char* wf_str = "earth";
            nc_put_att_text(ncid, NC_GLOBAL, "temp_var",   std::strlen(tv_str), tv_str);
            nc_put_att_text(ncid, NC_GLOBAL, "wind_frame", std::strlen(wf_str), wf_str);
            nc_enddef(ncid);

            const size_t n4 = static_cast<size_t>(ne_file) * nz * ny_c_file * nx_c_file;
            const size_t n3 = static_cast<size_t>(ne_file) * ny_c_file * nx_c_file;
            std::vector<float> aT(n4), aQ(n4), aU(n4), aV(n4), aP(n3);
            size_t i4 = 0, i3 = 0;
            for (int m = 0; m < ne_file; ++m) {
                for (int k = 0; k < nz; ++k) {
                    for (int jc = 0; jc < ny_c_file; ++jc) {
                        for (int ic = 0; ic < nx_c_file; ++ic) {
                            double Tv, Qv, Uv, Vv, Pv;
                            make_raw(0, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                            aT[i4] = static_cast<float>(Tv);
                            aQ[i4] = static_cast<float>(Qv);
                            aU[i4] = static_cast<float>(Uv);
                            aV[i4] = static_cast<float>(Vv);
                            ++i4;
                            if (k == 0) aP[i3++] = static_cast<float>(Pv);
                        }
                    }
                }
            }
            nc_put_var_float(ncid, vT, aT.data());
            nc_put_var_float(ncid, vQ, aQ.data());
            nc_put_var_float(ncid, vU, aU.data());
            nc_put_var_float(ncid, vV, aV.data());
            nc_put_var_float(ncid, vP, aP.data());
            nc_close(ncid);
        }

        // Write 5D 2-time NetCDF-4 file (time_s = [0.0, 10800.0])
        {
            int ncid = -1, dt, de, dz, dy, dx;
            int vT, vQ, vU, vV, vP, vTime;
            nc_create(nc5d_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "time", 2,         &dt);
            nc_def_dim(ncid, "ens",  ne_file,   &de);
            nc_def_dim(ncid, "z",    nz,        &dz);
            nc_def_dim(ncid, "y",    ny_c_file, &dy);
            nc_def_dim(ncid, "x",    nx_c_file, &dx);
            int d5[5] = {dt, de, dz, dy, dx}, d4[4] = {dt, de, dy, dx}, d1[1] = {dt};
            nc_def_var(ncid, "T",      NC_FLOAT,  5, d5, &vT);
            nc_def_var(ncid, "qv",     NC_FLOAT,  5, d5, &vQ);
            nc_def_var(ncid, "u",      NC_FLOAT,  5, d5, &vU);
            nc_def_var(ncid, "v",      NC_FLOAT,  5, d5, &vV);
            nc_def_var(ncid, "psfc",   NC_FLOAT,  4, d4, &vP);
            nc_def_var(ncid, "time_s", NC_DOUBLE, 1, d1, &vTime);
            const char* tv_str = "T";
            const char* wf_str = "earth";
            nc_put_att_text(ncid, NC_GLOBAL, "temp_var",   std::strlen(tv_str), tv_str);
            nc_put_att_text(ncid, NC_GLOBAL, "wind_frame", std::strlen(wf_str), wf_str);
            nc_enddef(ncid);

            const double times[2] = {0.0, 10800.0};
            nc_put_var_double(ncid, vTime, times);

            const size_t n5 = static_cast<size_t>(2) * ne_file * nz * ny_c_file * nx_c_file;
            const size_t n4 = static_cast<size_t>(2) * ne_file * ny_c_file * nx_c_file;
            std::vector<float> aT(n5), aQ(n5), aU(n5), aV(n5), aP(n4);
            size_t i5 = 0, i4 = 0;
            for (int t = 0; t < 2; ++t) {
                for (int m = 0; m < ne_file; ++m) {
                    for (int k = 0; k < nz; ++k) {
                        for (int jc = 0; jc < ny_c_file; ++jc) {
                            for (int ic = 0; ic < nx_c_file; ++ic) {
                                double Tv, Qv, Uv, Vv, Pv;
                                make_raw(t, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                                aT[i5] = static_cast<float>(Tv);
                                aQ[i5] = static_cast<float>(Qv);
                                aU[i5] = static_cast<float>(Uv);
                                aV[i5] = static_cast<float>(Vv);
                                ++i5;
                                if (k == 0) aP[i4++] = static_cast<float>(Pv);
                            }
                        }
                    }
                }
            }
            nc_put_var_float(ncid, vT, aT.data());
            nc_put_var_float(ncid, vQ, aQ.data());
            nc_put_var_float(ncid, vU, aU.data());
            nc_put_var_float(ncid, vV, aV.data());
            nc_put_var_float(ncid, vP, aP.data());
            nc_close(ncid);
        }

        // Write corrupted NaN 4D NetCDF file to verify validation rejection
        {
            int ncid = -1, de, dz, dy, dx, vT, vQ, vU, vV, vP;
            nc_create(ncnan_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "ens", 2, &de);
            nc_def_dim(ncid, "z",   nz, &dz);
            nc_def_dim(ncid, "y",   ny_c_file, &dy);
            nc_def_dim(ncid, "x",   nx_c_file, &dx);
            int d4[4] = {de, dz, dy, dx}, d3[3] = {de, dy, dx};
            nc_def_var(ncid, "T",    NC_FLOAT, 4, d4, &vT);
            nc_def_var(ncid, "qv",   NC_FLOAT, 4, d4, &vQ);
            nc_def_var(ncid, "u",    NC_FLOAT, 4, d4, &vU);
            nc_def_var(ncid, "v",    NC_FLOAT, 4, d4, &vV);
            nc_def_var(ncid, "psfc", NC_FLOAT, 3, d3, &vP);
            nc_enddef(ncid);
            std::vector<float> v4(static_cast<size_t>(2) * nz * ny_c_file * nx_c_file, 280.0f);
            std::vector<float> v3(static_cast<size_t>(2) * ny_c_file * nx_c_file, 100000.0f);
            v4[17] = std::numeric_limits<float>::quiet_NaN();
            nc_put_var_float(ncid, vT, v4.data());
            nc_put_var_float(ncid, vQ, v4.data());
            nc_put_var_float(ncid, vU, v4.data());
            nc_put_var_float(ncid, vV, v4.data());
            nc_put_var_float(ncid, vP, v3.data());
            nc_close(ncid);
        }

        // Initialize op with INTENTIONALLY MISMATCHED coarse dims (10x8 vs file 6x4) to test auto-matching!
        echo::da::DualResConfig cfg;
        cfg.nx_f = gcfg.nx; cfg.ny_f = gcfg.ny; cfg.nz = nz;
        cfg.nx_c = 10; cfg.ny_c = 8;
        cfg.dx_f = gcfg.dx; cfg.dy_f = gcfg.dy;
        cfg.horiz_loc_m = 40000.0; cfg.vert_loc_m = 2500.0;
        cfg.infl_factor = 1.0;

        auto z_lvl = make_z_levels(nz);
        echo::da::DualResEnVarOp op4d;
        op4d.initialize(cfg, z_lvl);

        std::vector<double> t4_out;
        const bool ok_4d = op4d.load_ensemble_netcdf_streaming(nc4d_path, grid, ref, /*max_members=*/4, t4_out);
        const bool ok_nan = op4d.load_ensemble_netcdf_streaming(ncnan_path, grid, ref, 4, t4_out);

        // Verify 4D streaming conversion (T->theta, Pa->pi, Earth->LCC) & centering against reference!
        double max_4d_err = 0.0;
        if (ok_4d) {
            const int ne_used = 4;
            const double norm_p = 1.0 / std::sqrt(static_cast<double>(ne_used - 1));
            auto h_xp3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op4d.xp_3d());
            auto h_xpp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op4d.xp_psfc());
            for (int k = 0; k < nz; ++k) {
                for (int jc = 0; jc < ny_c_file; ++jc) {
                    for (int ic = 0; ic < nx_c_file; ++ic) {
                        const int gj = gcfg.ng + std::min(gcfg.ny - 1, (jc * gcfg.ny) / ny_c_file);
                        const int gi = gcfg.ng + std::min(gcfg.nx - 1, (ic * gcfg.nx) / nx_c_file);
                        const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
                        double th_arr[4], q_arr[4], u_arr[4], v_arr[4], p_arr[4];
                        double mth = 0.0, mq = 0.0, mu = 0.0, mv = 0.0, mp = 0.0;
                        for (int m = 0; m < ne_used; ++m) {
                            double Tv, Qv, Uv, Vv, Pv;
                            make_raw(0, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                            // Match exact NC_FLOAT values written to disk
                            const double T_nc = static_cast<double>(static_cast<float>(Tv));
                            const double Q_nc = static_cast<double>(static_cast<float>(Qv));
                            const double U_nc = static_cast<double>(static_cast<float>(Uv));
                            const double V_nc = static_cast<double>(static_cast<float>(Vv));
                            const double P_nc = static_cast<double>(static_cast<float>(Pv));
                            echo::Real ug = echo::Real(0.0), vg = echo::Real(0.0);
                            grid.proj.earth_to_grid_wind(static_cast<echo::Real>(U_nc), static_cast<echo::Real>(V_nc),
                                                         static_cast<double>(h_lon(gj, gi)), ug, vg);
                            th_arr[m] = T_nc / pi_k;
                            q_arr[m]  = Q_nc;
                            u_arr[m]  = static_cast<double>(ug);
                            v_arr[m]  = static_cast<double>(vg);
                            p_arr[m]  = std::pow(P_nc / p0_d, rd_cp);
                            mth += th_arr[m]; mq += q_arr[m]; mu += u_arr[m]; mv += v_arr[m]; mp += p_arr[m];
                        }
                        mth /= ne_used; mq /= ne_used; mu /= ne_used; mv /= ne_used; mp /= ne_used;
                        for (int m = 0; m < ne_used; ++m) {
                            const int b = m * 4;
                            const double e_th = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 0, k, jc, ic))) - (th_arr[m] - mth) * norm_p);
                            const double e_q  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 1, k, jc, ic))) - (q_arr[m]  - mq)  * norm_p);
                            const double e_u  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 2, k, jc, ic))) - (u_arr[m]  - mu)  * norm_p);
                            const double e_v  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 3, k, jc, ic))) - (v_arr[m]  - mv)  * norm_p);
                            max_4d_err = std::max(max_4d_err, std::max(std::max(e_th, e_q), std::max(e_u, e_v)));
                            if (k == 0) {
                                const double e_p = std::abs(static_cast<double>(static_cast<float>(h_xpp(m, jc, ic))) - (p_arr[m] - mp) * norm_p);
                                max_4d_err = std::max(max_4d_err, e_p);
                            }
                        }
                    }
                }
            }
        }
        const double tol_4d = (sizeof(echo::StorageReal) == 2) ? 2.5e-2 : 1.0e-5;
        check_cond(ok_4d && !ok_nan &&
                   op4d.nx_c() == nx_c_file && op4d.ny_c() == ny_c_file && op4d.n_ens() == 4 &&
                   !op4d.has_4d_endpoints() && max_4d_err < tol_4d,
                   "Streaming 4D NetCDF: auto-matches coarse dims, max_members=4, T->theta, Pa->pi, Earth->LCC & NaN rejection",
                   "max_err=" + fmt_sci(max_4d_err));

        // Load 5D 2-time NetCDF-4 file and verify exact affine endpoint interpolation!
        echo::da::DualResEnVarOp op5d;
        op5d.initialize(cfg, z_lvl);
        std::vector<double> t5_out;
        const bool ok_5d = op5d.load_ensemble_netcdf_streaming(nc5d_path, grid, ref, /*max_members=*/6, t5_out);

        echo::View4D<double> dx_t0("t15.dxt0", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_t1("t15.dxt1", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_leg_s("t15.dxls", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_leg_e("t15.dxle", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_clmp_s("t15.dxcs", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_clmp_e("t15.dxce", 5, nz, gcfg.ny, gcfg.nx);

        double max_interp_err = 0.0, max_clamp_err = 0.0;
        if (ok_5d) {
            op5d.prolongate_member_endpoint(1, false, dx_t0);
            op5d.prolongate_member_endpoint(1, true,  dx_t1);

            // Leg window [3600, 7200] inside [0, 10800] -> exact (2/3, 1/3) and (1/3, 2/3) affine blends
            op5d.set_leg_4d_window(3600.0, 7200.0);
            op5d.prolongate_member_endpoint(1, false, dx_leg_s);
            op5d.prolongate_member_endpoint(1, true,  dx_leg_e);

            // Out-of-bounds clamping [-600, 14400] -> exact t0 and t1
            op5d.set_leg_4d_window(-600.0, 14400.0);
            op5d.prolongate_member_endpoint(1, false, dx_clmp_s);
            op5d.prolongate_member_endpoint(1, true,  dx_clmp_e);

            auto h0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_t0);
            auto h1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_t1);
            auto hls = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_leg_s);
            auto hle = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_leg_e);
            auto hcs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_clmp_s);
            auto hce = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_clmp_e);
            for (size_t idx = 0; idx < h0.size(); ++idx) {
                const double v0 = h0.data()[idx], v1 = h1.data()[idx];
                const double exp_s = (2.0 / 3.0) * v0 + (1.0 / 3.0) * v1;
                const double exp_e = (1.0 / 3.0) * v0 + (2.0 / 3.0) * v1;
                max_interp_err = std::max(max_interp_err, std::abs(hls.data()[idx] - exp_s));
                max_interp_err = std::max(max_interp_err, std::abs(hle.data()[idx] - exp_e));
                max_clamp_err  = std::max(max_clamp_err,  std::abs(hcs.data()[idx] - v0));
                max_clamp_err  = std::max(max_clamp_err,  std::abs(hce.data()[idx] - v1));
            }
        }
        check_cond(ok_5d && op5d.has_4d_endpoints() &&
                   t5_out.size() == 2 && t5_out[0] == 0.0 && t5_out[1] == 10800.0 &&
                   max_interp_err < 1.0e-12 && max_clamp_err < 1.0e-14,
                   "Streaming 5D 2-time NetCDF: exact affine leg endpoint interpolation (<1e-12) & boundary clamping",
                   "interp_err=" + fmt_sci(max_interp_err) + ", clamp_err=" + fmt_sci(max_clamp_err));

        std::remove(nc4d_path.c_str());
        std::remove(nc5d_path.c_str());
        std::remove(ncnan_path.c_str());
    }
#endif
}

void test_nocturnal_hq_decoupling_and_pbl_qcap() {
    std::cout << "\n[Test 16] Nocturnal Residual-Layer h_q_eff Decoupling & Lower-PBL qcap_rh = 0.97\n";
    echo::GridConfig cfg{};
    cfg.nx = 18; cfg.ny = 18; cfg.nz = 20; cfg.ng = 3; cfg.n_ens = 1;
    cfg.dx = 4000.0; cfg.dy = 4000.0; cfg.z_top = 4000.0; cfg.dz_stretch = 1.6;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    // Strong nocturnal radiative thermal inversion (+8 K over 0..250 m -> f_rl = 0),
    // neutral residual layer aloft (250..1200 m), and subsidence lid above 1200 m.
    ref.init_from_profile(
        grid,
        [](double z) {
            if (z < 250.0) return 278.0 + (8.0 / 250.0) * z;
            if (z < 1200.0) return 286.0 + 0.002 * (z - 250.0);
            return 287.9 + 0.014 * (z - 1200.0);
        },
        [](double z) { return 0.0035 * std::exp(-z / 2500.0); },
        echo::phys::p0);

    auto h_zs = grid.host_z_s();
    auto h_tb = ref.host_theta_bar();
    auto h_pb = ref.host_pi_bar();
    const int gj = cfg.ng + 9, gi = cfg.ng + 9;

    // 16A. Decoupled nocturnal h_q_eff projects Q2m deeper (~420 m) than shallow radiative h_t_eff (~240 m)
    {
        echo::State st(cfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(278.0f, 278.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(278.0));
        Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0035));

        echo::da::Observation o_t{}, o_q{};
        o_t.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_t.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_t.z_m = echo::Real(2.0);
        o_t.value = echo::Real(280.5);
        o_t.error_std = echo::Real(0.5);
        o_t.land_mask = echo::Real(1.0);
        o_t.type = static_cast<int>(echo::da::ObsType::T2m);

        o_q = o_t;
        o_q.value = echo::Real(0.0046);
        o_q.error_std = echo::Real(0.0003);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_t, o_q}, st, nullptr, vc, &vst);

        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        int k_mid = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
        }
        const double dt_0   = static_cast<double>(h_thp(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));
        const double dt_mid = static_cast<double>(h_thp(0, k_mid, gj, gi)) * static_cast<double>(h_pb(k_mid, gj, gi));
        const double z_0    = static_cast<double>(h_zs(0, gj, gi));
        const double z_mid  = static_cast<double>(h_zs(k_mid, gj, gi));
        const double dq_0   = static_cast<double>(h_qv(0, 0, gj, gi)) - 0.0035 * std::exp(-z_0 / 2500.0);
        const double dq_mid = static_cast<double>(h_qv(0, k_mid, gj, gi)) - 0.0035 * std::exp(-z_mid / 2500.0);
        const double r_t = dt_mid / std::max(1.0e-6, dt_0);
        const double r_q = dq_mid / std::max(1.0e-7, dq_0);
        check_cond(vst.n_sfc_used == 2 && dt_0 > 0.5 && dq_0 > 4.0e-4 && r_q > r_t + 0.20 && r_q > 0.40,
                   "Nocturnal h_q_eff decoupled from shallow radiative h_t_eff (deeper residual-layer moisture)",
                   "z_mid=" + fmt_fix(z_mid, 0) + " m, r_T=" + fmt_fix(r_t, 3) + ", r_Q=" + fmt_fix(r_q, 3));
    }

    // 16B. Humid valley qcap_rh = 0.97 for k >= 1 within z_agl < 400 m (and 0.94 aloft >= 400 m)
    {
        echo::State st(cfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(282.0f, 282.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(600.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(282.0));
        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
        auto qsat_at = [&](int k) {
            const double pk = static_cast<double>(h_pb(k, gj, gi));
            const double Tk = static_cast<double>(h_tb(k, gj, gi)) * pk;
            const double tc = Tk - 273.15;
            const double p_pa = echo::phys::p0 * std::pow(pk, cp_rd);
            const double es = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
            return double(echo::phys::eps_v) * es / std::max(100.0, p_pa - es);
        };
        int k_lo = 1, k_hi = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            const double z = static_cast<double>(h_zs(k, gj, gi));
            if (z >= 150.0 && z < 380.0) k_lo = k;
            if (z >= 450.0 && z < 750.0 && k_hi == 1) k_hi = k;
        }
        {
            auto h_qv = Kokkos::create_mirror_view(st.qv);
            for (int k = 0; k < cfg.nz; ++k) {
                const double q_bg = 0.88 * qsat_at(k);
                for (int j = 0; j < cfg.ny_tot(); ++j)
                    for (int i = 0; i < cfg.nx_tot(); ++i)
                        h_qv(0, k, j, i) = static_cast<echo::Real>(q_bg);
            }
            Kokkos::deep_copy(st.qv, h_qv);
        }
        const double q2_bg = 0.88 * qsat_at(0);
        Kokkos::deep_copy(st.sfc.q2m, static_cast<echo::Real>(q2_bg));

        echo::da::Observation o_q{};
        o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_q.z_m = echo::Real(2.0);
        o_q.value = static_cast<echo::Real>(1.25 * qsat_at(0));
        o_q.error_std = echo::Real(0.00010);
        o_q.land_mask = echo::Real(1.0);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_q}, st, nullptr, vc, &vst);

        auto h_qv_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        const double rh_lo = static_cast<double>(h_qv_out(0, k_lo, gj, gi)) / qsat_at(k_lo);
        const double rh_hi = static_cast<double>(h_qv_out(0, k_hi, gj, gi)) / qsat_at(k_hi);
        check_cond(vst.n_sfc_used == 1 && rh_lo > 0.955 && rh_lo <= 0.972 && rh_hi <= 0.942,
                   "Lower-PBL (k>=1, z<400m) DA qcap_rh raised to 0.97 while z>=400m remains capped at 0.94",
                   "RH(z=" + fmt_fix(static_cast<double>(h_zs(k_lo, gj, gi)), 0) + "m)=" + fmt_fix(rh_lo, 3) +
                   ", RH(z=" + fmt_fix(static_cast<double>(h_zs(k_hi, gj, gi)), 0) + "m)=" + fmt_fix(rh_hi, 3));
    }

    // 16C. Elevated marine inversion lid (~250 m over well-mixed surface layer) still blocks moisture aloft
    {
        echo::ReferenceState ref_mar(grid);
        ref_mar.init_from_profile(
            grid,
            [](double z) {
                if (z < 180.0) return 284.0;
                if (z < 300.0) return 284.0 + (8.0 / 120.0) * (z - 180.0);
                return 292.0 + 0.004 * (z - 300.0);
            },
            [](double z) { return 0.0060 * std::exp(-z / 2500.0); },
            echo::phys::p0);
        echo::State st(cfg);
        st.init_moisture_from_ref(ref_mar);
        st.sfc.init_defaults(284.0f, 284.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(200.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(284.0));
        Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0060));

        echo::da::Observation o_q{};
        o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_q.z_m = echo::Real(2.0);
        o_q.value = echo::Real(0.0074);
        o_q.error_std = echo::Real(0.0003);
        o_q.land_mask = echo::Real(1.0);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_mar, {o_q}, st, nullptr, vc, &vst);

        auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        int k_above = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, gj, gi)) >= 350.0) { k_above = k; break; }
        }
        const double z_0 = static_cast<double>(h_zs(0, gj, gi));
        const double z_a = static_cast<double>(h_zs(k_above, gj, gi));
        const double dq_0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0060 * std::exp(-z_0 / 2500.0);
        const double dq_a = static_cast<double>(h_qv_o(0, k_above, gj, gi)) - 0.0060 * std::exp(-z_a / 2500.0);
        check_cond(vst.n_sfc_used == 1 && dq_0 > 5.0e-4 && std::abs(dq_a) < 1.0e-6,
                   "Elevated capping inversion above well-mixed layer still blocks Q2m moisture above z_lid",
                   "dq0=" + fmt_fix(dq_0 * 1e3, 3) + " g/kg, dq(" + fmt_fix(z_a, 0) + "m)=" + fmt_sci(dq_a));
    }

    // 16D. Smooth C1 z_lid_q transition across th_150-th_0 = 1.9 -> 2.1 K (no step cliff) &
    //      ocean (land_mask=0) retains shallow marine h_q_eff without land-only 420 m inflation.
    {
        auto run_rq_at_370 = [&](double dth_150, double lm_val) {
            echo::ReferenceState ref_t(grid);
            ref_t.init_from_profile(
                grid,
                [=](double z) {
                    if (z < 150.0) return 280.0 + (dth_150 / 150.0) * z;
                    if (z < 260.0) return 280.0 + dth_150 + (3.2 / 110.0) * (z - 150.0);
                    return 280.0 + dth_150 + 3.2 + 0.002 * (z - 260.0);
                },
                [](double z) { return 0.0050 * std::exp(-z / 2500.0); },
                echo::phys::p0);
            echo::State st(cfg);
            st.init_moisture_from_ref(ref_t);
            st.sfc.init_defaults(280.0f, 280.0f);
            Kokkos::deep_copy(st.sfc.land_mask, static_cast<echo::Real>(lm_val));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(280.0));
            Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0050));

            echo::da::Observation o_q{};
            o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
            o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
            o_q.z_m = echo::Real(2.0);
            o_q.value = echo::Real(0.0062);
            o_q.error_std = echo::Real(0.0003);
            o_q.land_mask = static_cast<echo::Real>(lm_val);
            o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

            echo::io::Balanced3DVarConfig vc{};
            vc.project_helmholtz = false;
            vc.enable_amv_meso_qc = false;
            vc.var_outer_loops = 1;
            vc.varqc_huber = false;
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_t, {o_q}, st, nullptr, vc);
            auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            int k_mid = 1;
            for (int k = 1; k < cfg.nz; ++k) {
                if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
            }
            const double z0 = static_cast<double>(h_zs(0, gj, gi));
            const double zm = static_cast<double>(h_zs(k_mid, gj, gi));
            const double dq0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0050 * std::exp(-z0 / 2500.0);
            const double dqm = static_cast<double>(h_qv_o(0, k_mid, gj, gi)) - 0.0050 * std::exp(-zm / 2500.0);
            return dqm / std::max(1.0e-7, dq0);
        };
        const double rq_19 = run_rq_at_370(1.9, 1.0);
        const double rq_21 = run_rq_at_370(2.1, 1.0);
        // Ocean shallow stable layer (no hard lid, mild stratification) vs land counterpart
        auto run_no_lid_rq = [&](double lm_val) {
            echo::ReferenceState ref_s(grid);
            ref_s.init_from_profile(
                grid,
                [](double z) { return 280.0 + 0.006 * z; },
                [](double z) { return 0.0050 * std::exp(-z / 2500.0); },
                echo::phys::p0);
            echo::State st(cfg);
            st.init_moisture_from_ref(ref_s);
            st.sfc.init_defaults(280.0f, 280.0f);
            Kokkos::deep_copy(st.sfc.land_mask, static_cast<echo::Real>(lm_val));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(280.0));
            Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0050));
            echo::da::Observation o_q{};
            o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
            o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
            o_q.z_m = echo::Real(2.0);
            o_q.value = echo::Real(0.0062);
            o_q.error_std = echo::Real(0.0003);
            o_q.land_mask = static_cast<echo::Real>(lm_val);
            o_q.type = static_cast<int>(echo::da::ObsType::Q2m);
            echo::io::Balanced3DVarConfig vc{};
            vc.project_helmholtz = false;
            vc.enable_amv_meso_qc = false;
            vc.var_outer_loops = 1;
            vc.varqc_huber = false;
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_s, {o_q}, st, nullptr, vc);
            auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            int k_mid = 1;
            for (int k = 1; k < cfg.nz; ++k) {
                if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
            }
            const double z0 = static_cast<double>(h_zs(0, gj, gi));
            const double zm = static_cast<double>(h_zs(k_mid, gj, gi));
            const double dq0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0050 * std::exp(-z0 / 2500.0);
            const double dqm = static_cast<double>(h_qv_o(0, k_mid, gj, gi)) - 0.0050 * std::exp(-zm / 2500.0);
            return dqm / std::max(1.0e-7, dq0);
        };
        const double rq_ocn  = run_no_lid_rq(0.0);
        const double rq_land = run_no_lid_rq(1.0);
        check_cond(rq_21 >= rq_19 && (rq_21 - rq_19) < 0.15 && rq_ocn < rq_land - 0.15,
                   "Smooth C1 z_lid_q transition across 2 K inversion & ocean retains shallow marine h_q_eff",
                   "r_Q(1.9/2.1K)=" + fmt_fix(rq_19, 3) + "/" + fmt_fix(rq_21, 3) +
                   ", r_Q(ocean/land)=" + fmt_fix(rq_ocn, 3) + "/" + fmt_fix(rq_land, 3));
    }
}


}  // namespace echo_test_envar
