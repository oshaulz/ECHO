#include "test_real_case_io_helpers.hpp"

namespace echo_test_io {

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
void run_real_case_io_radar_varbc_tests(const echo::GridConfig& cfg,
                                        const echo::Grid* grid) {
            // =========================================================================
            // [15] Verification Suite:
            //   15A: CloudDA warm-sector guard, 1500m qv floor, broken-cumulus bt>265K guard,
            //        & load_goes_ir_and_echo_mask (1D gap-fill + 2-cell dilation + fused_radar_path union)
            // 15B: LH-IAU !has_model_rain guard + post-nudge updraft-deficit gating
            //   15C: Two-sided radar damping (w_down=0.5), sub-anvil precip removal under cold GOES cirrus,
            //        2-cat Cat-2 routing + 3M zi1/zi2 seeding + wet-hail dielectric formula parity
            //   15D: GriddedDA 400..800m wind floor + increment-only Helmholtz projection (0 k=0 recoil!)
            //   15E: 3D-Var tau_pbl(0)=0, smoothstep(300,1200) synoptic wind taper, syn_vert_loc_wind_m=1500m,
            //        bg_sigma_uv10=1.8, increment-only Helmholtz, & exact discrete adjoints < 1e-12
            //   15F: Persistent VarBCState JSON save/load round-trip (< 1e-15) & error handling
            // =========================================================================
            {
                std::cout << "\n--- [15] Skill Council Overhaul: CloudDA, LH-IAU, 2-Cat/3M Radar, 3D-Var PBL, VarBC I/O ---\n";

                // [15A] CloudDA warm-sector convective guard, 1500m qv floor, bt>265K guard, & echo mask dilation/union
                {
                    echo::GridConfig ccfg = cfg;
                    ccfg.nx = 16; ccfg.ny = 16; ccfg.nz = 16; ccfg.n_ens = 1;
                    ccfg.dx = 10000.0; ccfg.dy = 10000.0; ccfg.z_top = 12000.0;
                    ccfg.bc_x = echo::BoundaryType::Open; ccfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid cg(ccfg);
                    echo::ReferenceState cr(cg);
                    cr.init_constant_N(cg, 295.0, 0.01);
                    echo::State cs(ccfg);
                    cs.init_moisture_from_ref(cr);
                    const int ngc = ccfg.ng;
                    auto h_zsc = cg.host_z_s();
                    auto h_zwc = cg.host_z_w();
                    auto h_thb = cr.host_theta_bar();
                    auto h_pib = cr.host_pi_bar();

                    int k_low_pbl = 1, k_aloft_2k = 4, k_mid_5k = 7;
                    for (int k = 0; k < ccfg.nz; ++k) {
                        const double za = static_cast<double>(h_zsc(k, ngc, ngc) - h_zwc(0, ngc, ngc));
                        if (za >= 400.0 && za < 1200.0) k_low_pbl = k;
                        if (za >= 1800.0 && za < 2800.0) k_aloft_2k = k;
                        if (za >= 4500.0 && za < 6000.0) k_mid_5k = k;
                    }

                    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.theta_p);
                    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.qv);
                    auto h_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.qc);
                    auto h_ts  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.t_skin);
                    auto h_pbh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.pblh);
                    Kokkos::deep_copy(h_qc, echo::StorageReal(0.0f));
                    Kokkos::deep_copy(h_pbh, echo::Real(1400.0));
                    for (int j = 0; j < ccfg.ny_tot(); ++j)
                        for (int i = 0; i < ccfg.nx_tot(); ++i)
                            h_ts(0, j, i) = static_cast<echo::Real>(h_thb(0, j, i) * h_pib(0, j, i));

                    // Col (2, 2): Warm-sector well-mixed unstable column (dtheta_1500 ~ 0.5 K < 3 K) + METAR Ceil=800m -> MUST NOT build stratus!
                    for (int k = 0; k < ccfg.nz; ++k) {
                        const double za = static_cast<double>(h_zsc(k, ngc + 2, ngc + 2) - h_zwc(0, ngc + 2, ngc + 2));
                        if (za <= 2000.0) {
                            const double th_target = static_cast<double>(h_thb(0, ngc + 2, ngc + 2)) + 0.0002 * za;
                            h_thp(0, k, ngc + 2, ngc + 2) = static_cast<echo::Real>(th_target - h_thb(k, ngc + 2, ngc + 2));
                        }
                        h_qv(0, k, ngc + 2, ngc + 2) = echo::Real(0.004);
                    }

                    // Col (2, 13): GOES full_clear + METAR ClrSky -> MUST clear qc below 1500m WITHOUT stripping PBL qv (<1500m),
                    //              and MUST cap aloft qv (>=1500m) to <= 0.90*qsat!
                    auto qsat_at = [&](int k, int gj, int gi) {
                        const double pi_k = static_cast<double>(h_pib(k, gj, gi));
                        const double T_k  = static_cast<double>(h_thb(k, gj, gi)) * pi_k;
                        const double p_k  = double(echo::phys::p0) * std::pow(pi_k, double(echo::phys::cp) / double(echo::phys::Rd));
                        const double es   = static_cast<double>((T_k >= 263.15)
                                                ? echo::microphysics::esat_liquid(static_cast<echo::Real>(T_k))
                                                : echo::microphysics::esat_ice(static_cast<echo::Real>(T_k)));
                        return static_cast<double>(echo::microphysics::qsat_from_es(static_cast<echo::Real>(es), static_cast<echo::Real>(p_k)));
                    };
                    const double qv_pbl_init = 0.98 * qsat_at(k_low_pbl, ngc + 2, ngc + 13);
                    const double qv_alo_init = 0.98 * qsat_at(k_aloft_2k, ngc + 2, ngc + 13);
                    h_qv(0, k_low_pbl, ngc + 2, ngc + 13)  = static_cast<echo::Real>(qv_pbl_init);
                    h_qc(0, k_low_pbl, ngc + 2, ngc + 13)  = echo::StorageReal(2.5e-4f);
                    h_qv(0, k_aloft_2k, ngc + 2, ngc + 13) = static_cast<echo::Real>(qv_alo_init);

                    // Col (13, 2): Warm broken cumulus (BT = 278 K > 265 K, !full_clear since T_skin ~ 295 K) with mid-level tower qc at k_mid_5k -> MUST NOT dry mid-level tower!
                    h_qc(0, k_mid_5k, ngc + 13, ngc + 2) = echo::StorageReal(4.0e-4f);

                    // Col (13, 13): Stable column 60 km away from Ceil=800m obs at (13, 7) -> outside r_cut=40 km -> MUST NOT build!
                    for (int k = 0; k < ccfg.nz; ++k) h_qv(0, k, ngc + 13, ngc + 13) = echo::Real(0.002);

                    Kokkos::deep_copy(cs.theta_p, h_thp);
                    Kokkos::deep_copy(cs.qv, h_qv);
                    Kokkos::deep_copy(cs.qc, h_qc);
                    Kokkos::deep_copy(cs.sfc.t_skin, h_ts);
                    Kokkos::deep_copy(cs.sfc.pblh, h_pbh);

                    echo::View2D<float> gbt("t15a.gbt", ccfg.ny, ccfg.nx);
                    echo::View2D<uint8_t> emk("t15a.emk", ccfg.ny, ccfg.nx);
                    Kokkos::deep_copy(gbt, -9999.0f);
                    Kokkos::deep_copy(emk, uint8_t(0));
                    {
                        auto hg = Kokkos::create_mirror_view(gbt);
                        hg(2, 13) = static_cast<float>(h_ts(0, ngc + 2, ngc + 13)); // full_clear
                        hg(13, 2) = 278.0f;                                        // broken cumulus bt > 265 K
                        Kokkos::deep_copy(gbt, hg);
                    }
                    std::vector<echo::da::Observation> obs15a = {
                        {static_cast<echo::Real>(2.5 * ccfg.dx), static_cast<echo::Real>(2.5 * ccfg.dy), echo::Real(2.0),
                         echo::Real(800.0), echo::Real(50.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Ceil), echo::Real(0.0)},
                        {static_cast<echo::Real>(13.5 * ccfg.dx), static_cast<echo::Real>(2.5 * ccfg.dy), echo::Real(2.0),
                         echo::Real(1.0), echo::Real(0.1), echo::Real(1.0), static_cast<int>(echo::da::ObsType::ClrSky), echo::Real(0.0)},
                        {static_cast<echo::Real>(7.5 * ccfg.dx), static_cast<echo::Real>(13.5 * ccfg.dy), echo::Real(2.0),
                         echo::Real(800.0), echo::Real(50.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Ceil), echo::Real(0.0)},
                    };
                    auto cst15a = echo::io::apply_hrrr_cloud_analysis(cg, cr, cs, gbt, emk, obs15a);
                    auto h_qc_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.qc);
                    auto h_qv_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.qv);

                    double max_qc_warmsec = 0.0, max_qc_far60 = 0.0;
                    for (int k = 0; k < ccfg.nz; ++k) {
                        max_qc_warmsec = std::max(max_qc_warmsec, static_cast<double>(static_cast<float>(h_qc_a(0, k, ngc + 2, ngc + 2))));
                        max_qc_far60   = std::max(max_qc_far60,   static_cast<double>(static_cast<float>(h_qc_a(0, k, ngc + 13, ngc + 13))));
                    }
                    const double qc_pbl_clr  = static_cast<double>(static_cast<float>(h_qc_a(0, k_low_pbl, ngc + 2, ngc + 13)));
                    const double qv_pbl_post = static_cast<double>(h_qv_a(0, k_low_pbl, ngc + 2, ngc + 13));
                    const double rh_alo_post = static_cast<double>(h_qv_a(0, k_aloft_2k, ngc + 2, ngc + 13)) /
                                               qsat_at(k_aloft_2k, ngc + 2, ngc + 13);
                    const double qc_tower    = static_cast<double>(static_cast<float>(h_qc_a(0, k_mid_5k, ngc + 13, ngc + 2)));

                    // Also test load_goes_ir_and_echo_mask 1D lat/lon gap-fill + 2-cell dilation + fused_radar_path union!
                    const std::string mrms_15a = "/tmp/echo_t15a_mrms.nc";
                    const std::string fus_15a  = "/tmp/echo_t15a_fused.nc";
                    auto write_1d_radar = [&](const std::string& fn, int ej_hot, int ei_hot, bool write_goes) {
                        auto h_lat_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cg.lat);
                        auto h_lon_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cg.lon);
                        const int nyr = 12, nxr = 12;
                        float la0 = static_cast<float>(h_lat_g(ngc, ngc));
                        float la1 = static_cast<float>(h_lat_g(ngc + ccfg.ny - 1, ngc + ccfg.nx - 1));
                        float lo0 = static_cast<float>(h_lon_g(ngc, ngc));
                        float lo1 = static_cast<float>(h_lon_g(ngc + ccfg.ny - 1, ngc + ccfg.nx - 1));
                        if (la0 > la1) std::swap(la0, la1);
                        if (lo0 > lo1) std::swap(lo0, lo1);
                        std::vector<float> lat1(nyr), lon1(nxr);
                        for (int j = 0; j < nyr; ++j) lat1[j] = la0 + (la1 - la0) * (float(j) / float(nyr - 1));
                        for (int i = 0; i < nxr; ++i) lon1[i] = lo0 + (lo1 - lo0) * (float(i) / float(nxr - 1));
                        const float la_hot = static_cast<float>(h_lat_g(ngc + ej_hot, ngc + ei_hot));
                        const float lo_hot = static_cast<float>(h_lon_g(ngc + ej_hot, ngc + ei_hot));
                        int j_best = 0, i_best = 0;
                        for (int j = 0; j < nyr; ++j) if (std::abs(lat1[j] - la_hot) < std::abs(lat1[j_best] - la_hot)) j_best = j;
                        for (int i = 0; i < nxr; ++i) if (std::abs(lon1[i] - lo_hot) < std::abs(lon1[i_best] - lo_hot)) i_best = i;

                        int ncid = -1, dz, dy, dx, vla, vlo, vdbz, vbt = -1;
                        nc_create(fn.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", 1, &dz);
                        nc_def_dim(ncid, "y", nyr, &dy);
                        nc_def_dim(ncid, "x", nxr, &dx);
                        int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "lat", NC_FLOAT, 1, &dy, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 1, &dx, &vlo);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        if (write_goes) nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vbt);
                        nc_enddef(ncid);
                        nc_put_var_float(ncid, vla, lat1.data());
                        nc_put_var_float(ncid, vlo, lon1.data());
                        std::vector<float> dbz1(nyr * nxr, -99.0f);
                        dbz1[j_best * nxr + i_best] = 42.0f;
                        nc_put_var_float(ncid, vdbz, dbz1.data());
                        if (write_goes) {
                            std::vector<float> bt1(nyr * nxr, 285.0f);
                            nc_put_var_float(ncid, vbt, bt1.data());
                        }
                        nc_close(ncid);
                    };
                    write_1d_radar(mrms_15a, 4, 4, true);
                    write_1d_radar(fus_15a, 11, 11, false);
                    echo::View2D<float> bt_loaded;
                    echo::View2D<uint8_t> mk_loaded;
                    const bool mask_ok = echo::io::load_goes_ir_and_echo_mask(mrms_15a, cg, bt_loaded, mk_loaded, fus_15a);
                    std::remove(mrms_15a.c_str());
                    std::remove(fus_15a.c_str());
                    auto h_mk_l = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, mk_loaded);
                    auto h_bt_l = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bt_loaded);
                    const bool has_mrms_dilated = (h_mk_l(4, 4) != 0 && h_mk_l(6, 6) != 0); // 2-cell dilation!
                    const bool has_fused_union  = (h_mk_l(11, 11) != 0 && h_mk_l(9, 9) != 0); // fused union + 2-cell dilation!
                    int n_bt_filled = 0;
                    for (int j = 2; j < ccfg.ny - 2; ++j)
                        for (int i = 2; i < ccfg.nx - 2; ++i)
                            if (h_bt_l(j, i) > 200.0f) ++n_bt_filled;
                    std::cout << "  [15A] CloudDA Overhaul: warmsec_qc=" << max_qc_warmsec
                              << ", far60km_qc=" << max_qc_far60 << ", pbl_qc=" << qc_pbl_clr
                              << ", pbl_qv_kept=" << (qv_pbl_post / qv_pbl_init)
                              << ", aloft_rh=" << rh_alo_post << ", tower_qc=" << qc_tower
                              << ", mask(dil=" << has_mrms_dilated << ",union=" << has_fused_union
                              << ",bt_filled=" << n_bt_filled << "/" << ((ccfg.ny - 4) * (ccfg.nx - 4))
                              << ",built=" << cst15a.n_stratus_built_cols << ")\n";
                    check(max_qc_warmsec == 0.0 && max_qc_far60 == 0.0 &&
                              qc_pbl_clr == 0.0 && std::abs(qv_pbl_post - qv_pbl_init) < 1.0e-7 &&
                              rh_alo_post <= 0.905 && qc_tower > 3.5e-4 &&
                              mask_ok && has_mrms_dilated && has_fused_union &&
                              n_bt_filled == (ccfg.ny - 4) * (ccfg.nx - 4),
                          "Tier-1.1 (15A): CloudDA warm-sector/40km guard, 1500m qv floor (0.90 RH), bt>265K guard, & dilated/unioned echo mask");
                }

                // [15B] LH-IAU !has_model_rain guard (zero double-counting with P3 rain!)
                {
                    echo::GridConfig lcfg = cfg;
                    lcfg.nx = 6; lcfg.ny = 6; lcfg.nz = 12; lcfg.n_ens = 1;
                    lcfg.dx = 2000.0; lcfg.dy = 2000.0; lcfg.z_top = 10000.0;
                    echo::Grid lg(lcfg);
                    echo::ReferenceState lr(lg);
                    lr.init_constant_N(lg, 294.0, 0.01);
                    echo::State ls(lcfg);
                    auto h_zs = lg.host_z_s();
                    auto h_zw = lg.host_z_w();
                    const int ngl = lcfg.ng;
                    int k_sub = 1;
                    for (int k = 0; k < lcfg.nz; ++k) {
                        const double za = static_cast<double>(h_zs(k, ngl + 2, ngl + 2) - h_zw(0, ngl + 2, ngl + 2));
                        if (za > 300.0 && za < 1200.0) { k_sub = k; break; }
                    }
                    {
                        auto h_qv = Kokkos::create_mirror_view(ls.qv);
                        auto h_qr = Kokkos::create_mirror_view(ls.qr);
                        Kokkos::deep_copy(h_qv, echo::Real(0.004));
                        Kokkos::deep_copy(h_qr, echo::StorageReal(0.0f));
                        // Cell (2,2) has seeded model rain qr = 1.5 g/kg; cell (2,3) has qr = 0
                        h_qr(0, k_sub, ngl + 2, ngl + 2) = echo::StorageReal(1.5e-3f);
                        Kokkos::deep_copy(ls.qv, h_qv);
                        Kokkos::deep_copy(ls.qr, h_qr);
                    }
                    const std::string lh15b_nc = "/tmp/echo_t15b_lh.nc";
                    {
                        int ncid = -1, dz, dy, dx, vz, vla, vlo, vdbz;
                        nc_create(lh15b_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", 1, &dz);
                        nc_def_dim(ncid, "y", lcfg.ny, &dy);
                        nc_def_dim(ncid, "x", lcfg.nx, &dx);
                        int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_enddef(ncid);
                        float z0 = static_cast<float>(h_zs(k_sub, ngl + 2, ngl + 2));
                        nc_put_var_float(ncid, vz, &z0);
                        auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lg.lat);
                        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lg.lon);
                        std::vector<float> la(lcfg.ny * lcfg.nx), lo(lcfg.ny * lcfg.nx), db(lcfg.ny * lcfg.nx, -9999.0f);
                        for (int j = 0; j < lcfg.ny; ++j)
                            for (int i = 0; i < lcfg.nx; ++i) {
                                la[j * lcfg.nx + i] = static_cast<float>(h_lat(ngl + j, ngl + i));
                                lo[j * lcfg.nx + i] = static_cast<float>(h_lon(ngl + j, ngl + i));
                            }
                        db[2 * lcfg.nx + 2] = 48.0f;
                        db[2 * lcfg.nx + 3] = 48.0f;
                        nc_put_var_float(ncid, vla, la.data());
                        nc_put_var_float(ncid, vlo, lo.data());
                        nc_put_var_float(ncid, vdbz, db.data());
                        nc_close(ncid);
                    }
                    echo::io::RadarLatentHeatingIAU lh15;
                    echo::io::LatentHeatingIAUConfig lhc15;
                    lhc15.enable_cold_pool_cooling = true;
                    lhc15.duration_s = 900.0;
                    check(lh15.init(lh15b_nc, lg, lhc15), "Tier-1.2 (15B): LH-IAU init succeeded");
                    std::remove(lh15b_nc.c_str());
                    for (int s = 0; s < 15; ++s) lh15.apply_step(s * 60.0, 60.0, lg, lr, ls);
                    auto h_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
                    const double dth_with_rain = static_cast<double>(h_th(0, k_sub, ngl + 2, ngl + 2));
                    const double dth_no_rain   = static_cast<double>(h_th(0, k_sub, ngl + 2, ngl + 3));
                    std::cout << "  [15B] LH-IAU Phase-2 !has_model_rain: dth(qr=1.5g/kg)=" << dth_with_rain
                              << " K, dth(qr=0)=" << dth_no_rain << " K (cap=-0.80 K)\n";
                    check(dth_with_rain == 0.0 && dth_no_rain < -0.2 && dth_no_rain >= -0.8 - 1.0e-4,
                          "Tier-1.2 (15B): Phase-2 cold-pool cooling skips cells with seeded model rain & caps at <= 0.8 K");
                }

                // [15C] 2-Cat + 3M P3 Radar Seeding Parity, Two-Sided Damping, Sub-Anvil Cirrus Precip Removal, & Wet-Hail Dielectric
                {
                    // (i) Wet-hail dielectric formula parity check (matches diagnostics.hpp / p3_column.hpp )
                    const double rb_dry  = echo::radar_p3::compute_ice_rime_boost(0.85, 750.0, 263.15, 0.0);
                    const double rb_melt = echo::radar_p3::compute_ice_rime_boost(0.85, 750.0, 275.15, 0.0);
                    const double rb_wg   = echo::radar_p3::compute_ice_rime_boost(0.95, 850.0, 271.15, 2.5e-3);
                    const double rho_eff_dry = 0.15 * 100.0 + 0.85 * 750.0;
                    const double exp_dry = 0.208 * (0.8 + 0.5 * (rho_eff_dry / 900.0));
                    double qi_dry_t = 0.0, ni_dry_t = 0.0, qi_wet_t = 0.0, ni_wet_t = 0.0;
                    echo::radar_p3::invert_dbz_to_p3_ice(60.0, 1.0, 0.90, qi_dry_t, ni_dry_t, 800.0, 260.0, 0.0);
                    echo::radar_p3::invert_dbz_to_p3_ice(60.0, 1.0, 0.90, qi_wet_t, ni_wet_t, 800.0, 271.15, 2.5e-3);
                    check(std::abs(rb_dry - exp_dry) < 1.0e-12 &&
                              std::abs(rb_melt - ((1.0 - 0.925) * exp_dry + 0.925 * 0.96)) < 1.0e-12 &&
                              std::abs(rb_wg - 0.96) < 1.0e-12 &&
                              qi_wet_t > 0.0 && qi_wet_t < qi_dry_t,
                          "Tier-1.2 (15C-1): Wet-hail & melting dielectric rime_boost exact parity & lower required qi for wet hail");

                    // (ii) 2-Cat + 3M P3 Radar Seeding (Cat-2 for rimed f_rime>=0.50, Cat-1 for unrimed),
                    //      Two-Sided Damping (w_down=0.5), and Sub-Anvil Precip Removal under Cold GOES Cirrus!
                    echo::GridConfig rcfg2 = cfg;
                    rcfg2.nx = 8; rcfg2.ny = 8; rcfg2.nz = 14; rcfg2.n_ens = 1;
                    rcfg2.dx = 2000.0; rcfg2.dy = 2000.0; rcfg2.z_top = 12000.0;
                    echo::Grid rg2(rcfg2);
                    echo::ReferenceState rr2(rg2);
                    rr2.init_constant_N(rg2, 286.0, 0.01);
                    echo::State rs2(rcfg2);
                    rs2.enable_p3_2cat_storage();
                    rs2.allocate_p3_3mom();
                    rs2.init_moisture_from_ref(rr2);
                    const int ngr = rcfg2.ng;
                    auto h_zs2 = rg2.host_z_s();
                    auto h_tb2 = rr2.host_theta_bar();
                    auto h_pb2 = rr2.host_pi_bar();
                    Kokkos::deep_copy(rs2.sfc.t_skin, echo::Real(286.0));

                    int k_rain = 1, k_hail = 5, k_cirrus = 10;
                    for (int k = 0; k < rcfg2.nz; ++k) {
                        const double T_k = static_cast<double>(h_tb2(k, ngr, ngr) * h_pb2(k, ngr, ngr));
                        if (T_k > 276.0) k_rain = k;
                        if (T_k > 258.0 && T_k < 267.0) k_hail = k;
                        if (T_k < 245.0 && k_cirrus == 10) k_cirrus = k;
                    }
                    // Pre-seed:
                    //   (j=2, i=4): excessive model rain (6 g/kg ~ 57 dBZ) where MRMS observes 20 dBZ -> two-sided damping!
                    //   (j=2, i=5): cold GOES cirrus (BT=220 K < T_skin-10) over MRMS clear-air (-99 dBZ) with:
                    //               spurious sub-anvil rain (k_rain), rimed Cat-2 hail (k_hail), & real unrimed cirrus (k_cirrus, T<253K)!
                    {
                        auto h_qr  = Kokkos::create_mirror_view(rs2.qr);
                        auto h_nr  = Kokkos::create_mirror_view(rs2.nr);
                        auto h_qi  = Kokkos::create_mirror_view(rs2.qi);
                        auto h_ni  = Kokkos::create_mirror_view(rs2.ni);
                        auto h_qi2 = Kokkos::create_mirror_view(rs2.qi2);
                        auto h_qir2 = Kokkos::create_mirror_view(rs2.qir2);
                        auto h_bir2 = Kokkos::create_mirror_view(rs2.bir2);
                        auto h_ni2 = Kokkos::create_mirror_view(rs2.ni2);
                        h_qr(0, k_rain, ngr + 2, ngr + 4) = echo::StorageReal(6.0e-3f);
                        h_nr(0, k_rain, ngr + 2, ngr + 4) = echo::StorageReal(4.0e3f);
                        h_qr(0, k_rain, ngr + 2, ngr + 5) = echo::StorageReal(2.0e-3f);
                        h_nr(0, k_rain, ngr + 2, ngr + 5) = echo::StorageReal(2.0e3f);
                        h_qi2(0, k_hail, ngr + 2, ngr + 5)  = echo::StorageReal(2.0e-3f);
                        h_qir2(0, k_hail, ngr + 2, ngr + 5) = echo::StorageReal(1.8e-3f);
                        h_bir2(0, k_hail, ngr + 2, ngr + 5) = echo::StorageReal(1.8e-3f / 700.0f);
                        h_ni2(0, k_hail, ngr + 2, ngr + 5)  = echo::StorageReal(50.0f);
                        h_qi(0, k_cirrus, ngr + 2, ngr + 5) = echo::StorageReal(3.0e-4f);
                        h_ni(0, k_cirrus, ngr + 2, ngr + 5) = echo::StorageReal(5.0e4f);
                        Kokkos::deep_copy(rs2.qr, h_qr);   Kokkos::deep_copy(rs2.nr, h_nr);
                        Kokkos::deep_copy(rs2.qi, h_qi);   Kokkos::deep_copy(rs2.ni, h_ni);
                        Kokkos::deep_copy(rs2.qi2, h_qi2); Kokkos::deep_copy(rs2.qir2, h_qir2);
                        Kokkos::deep_copy(rs2.bir2, h_bir2); Kokkos::deep_copy(rs2.ni2, h_ni2);
                    }
                    const std::string rad15c_nc = "/tmp/echo_t15c_rad.nc";
                    {
                        int ncid = -1, dz, dy, dx, vz, vla, vlo, vdbz, vbt;
                        nc_create(rad15c_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", rcfg2.nz, &dz);
                        nc_def_dim(ncid, "y", rcfg2.ny, &dy);
                        nc_def_dim(ncid, "x", rcfg2.nx, &dx);
                        int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vbt);
                        nc_enddef(ncid);
                        std::vector<float> zv(rcfg2.nz), la(rcfg2.ny * rcfg2.nx), lo(rcfg2.ny * rcfg2.nx);
                        std::vector<float> bt(rcfg2.ny * rcfg2.nx, 286.0f);
                        std::vector<float> db(rcfg2.nz * rcfg2.ny * rcfg2.nx, -9999.0f);
                        for (int k = 0; k < rcfg2.nz; ++k) zv[k] = static_cast<float>(h_zs2(k, ngr, ngr));
                        auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg2.lat);
                        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg2.lon);
                        for (int j = 0; j < rcfg2.ny; ++j)
                            for (int i = 0; i < rcfg2.nx; ++i) {
                                la[j * rcfg2.nx + i] = static_cast<float>(h_lat(ngr + j, ngr + i));
                                lo[j * rcfg2.nx + i] = static_cast<float>(h_lon(ngr + j, ngr + i));
                            }
                        // (2,2) at k_hail: 52 dBZ -> f_rime = (52-25)/30 = 0.90 >= 0.50 -> routes to Cat-2 + zi2!
                        db[(k_hail * rcfg2.ny + 2) * rcfg2.nx + 2] = 52.0f;
                        // (2,3) at k_hail: 20 dBZ -> f_rime = 0.0 < 0.50 -> routes to Cat-1 + zi1!
                        db[(k_hail * rcfg2.ny + 2) * rcfg2.nx + 3] = 20.0f;
                        // (2,4) at k_rain: 20 dBZ over 6 g/kg rain -> two-sided damping!
                        db[(k_rain * rcfg2.ny + 2) * rcfg2.nx + 4] = 20.0f;
                        // (2,5): confirmed MRMS clear air (-99 dBZ) under cold GOES cirrus (BT=220 K)
                        for (int k = 0; k < rcfg2.nz; ++k) db[(k * rcfg2.ny + 2) * rcfg2.nx + 5] = -99.0f;
                        bt[2 * rcfg2.nx + 5] = 220.0f;
                        nc_put_var_float(ncid, vz, zv.data());
                        nc_put_var_float(ncid, vla, la.data());
                        nc_put_var_float(ncid, vlo, lo.data());
                        nc_put_var_float(ncid, vdbz, db.data());
                        nc_put_var_float(ncid, vbt, bt.data());
                        nc_close(ncid);
                    }
                    echo::io::FusedRadarConfig fr15;
                    fr15.nudge_weight = 0.78;
                    check(echo::io::apply_fused_radar_nudging(rad15c_nc, rg2, rr2, fr15, rs2),
                          "Tier-1.2 (15C-2): apply_fused_radar_nudging 2-cat/3M ran cleanly");
                    std::remove(rad15c_nc.c_str());

                    auto h_qr_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs2.qr);
                    auto h_qi_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs2.qi);
                    auto h_qi2_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs2.qi2);
                    auto h_zi1_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs2.zi1);
                    auto h_zi2_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs2.zi2);

                    const double rimed_qi1 = static_cast<double>(static_cast<float>(h_qi_a(0, k_hail, ngr + 2, ngr + 2)));
                    const double rimed_qi2 = static_cast<double>(static_cast<float>(h_qi2_a(0, k_hail, ngr + 2, ngr + 2)));
                    const double rimed_zi2 = static_cast<double>(static_cast<float>(h_zi2_a(0, k_hail, ngr + 2, ngr + 2)));
                    const double snow_qi1  = static_cast<double>(static_cast<float>(h_qi_a(0, k_hail, ngr + 2, ngr + 3)));
                    const double snow_qi2  = static_cast<double>(static_cast<float>(h_qi2_a(0, k_hail, ngr + 2, ngr + 3)));
                    const double snow_zi1  = static_cast<double>(static_cast<float>(h_zi1_a(0, k_hail, ngr + 2, ngr + 3)));
                    const double damp_qr   = static_cast<double>(static_cast<float>(h_qr_a(0, k_rain, ngr + 2, ngr + 4)));
                    const double sub_qr    = static_cast<double>(static_cast<float>(h_qr_a(0, k_rain, ngr + 2, ngr + 5)));
                    const double sub_qi2   = static_cast<double>(static_cast<float>(h_qi2_a(0, k_hail, ngr + 2, ngr + 5)));
                    const double cir_qi1   = static_cast<double>(static_cast<float>(h_qi_a(0, k_cirrus, ngr + 2, ngr + 5)));

                    std::cout << "  [15C] 2-Cat/3M Radar: rimed(qi1=" << rimed_qi1 << ",qi2=" << rimed_qi2
                              << ",zi2=" << std::scientific << std::setprecision(2) << rimed_zi2
                              << std::fixed << std::setprecision(5) << ") snow(qi1=" << snow_qi1
                              << ",qi2=" << snow_qi2 << ",zi1=" << std::scientific << std::setprecision(2) << snow_zi1
                              << std::fixed << std::setprecision(5) << ") damp_qr=" << damp_qr
                              << " (<0.004) | subanvil(qr=" << sub_qr << ",qi2=" << sub_qi2
                              << ",cirrus_qi1=" << cir_qi1 << ")\n";
                    check(rimed_qi1 == 0.0 && rimed_qi2 > 5.0e-4 && rimed_zi2 > 0.0 &&
                              snow_qi1 > 1.0e-5 && snow_qi2 == 0.0 && snow_zi1 > 0.0 &&
                              damp_qr < 3.5e-3 &&
                              sub_qr == 0.0 && sub_qi2 == 0.0 && cir_qi1 > 5.0e-5 && cir_qi1 < 2.0e-4,
                          "Tier-1.2 (15C-2): 2-cat/3M routing (Cat-2 hail / Cat-1 snow + zi1/zi2), two-sided damping, & sub-anvil precip removal + 12 dBZ cirrus cap");
                }

                // [15D] GriddedDA 400..800m AGL wind floor & increment-only Helmholtz projection (zero k=0 recoil!)
                {
                    echo::GridConfig gcfg15 = cfg;
                    gcfg15.nx = 14; gcfg15.ny = 14; gcfg15.nz = 16; gcfg15.n_ens = 1;
                    gcfg15.dx = 2000.0; gcfg15.dy = 2000.0; gcfg15.z_top = 12000.0;
                    echo::Grid gg15(gcfg15);
                    echo::ReferenceState gr15(gg15);
                    gr15.init_constant_N(gg15, 290.0, 0.01);
                    echo::State gs15(gcfg15);
                    gs15.init_moisture_from_ref(gr15);
                    const int ngg = gcfg15.ng;
                    auto h_zsg = gg15.host_z_s();
                    auto h_zwg = gg15.host_z_w();
                    // Give background a divergent PBL Ekman wind at k=0 so full-state Helmholtz would recoil!
                    {
                        auto h_u = Kokkos::create_mirror_view(gs15.u);
                        for (int k = 0; k < gcfg15.nz; ++k)
                            for (int j = 0; j < gcfg15.ny_tot(); ++j)
                                for (int i = 0; i <= gcfg15.nx_tot(); ++i)
                                    h_u(0, k, j, i) = static_cast<echo::Real>(5.0 + 0.4 * (i - ngg));
                        Kokkos::deep_copy(gs15.u, h_u);
                    }
                    echo::HostView4D<echo::Real> h_u_bg("t15d.u_bg", gcfg15.n_ens, gcfg15.nz, gcfg15.ny_tot(), gcfg15.nx_tot() + 1);
                    Kokkos::deep_copy(h_u_bg, gs15.u);
                    const std::string gda15_nc = "/tmp/echo_t15d_gda.nc";
                    {
                        const int nzr = 8, nyr = gcfg15.ny, nxr = gcfg15.nx;
                        int ncid = -1, dz, dy, dx, vz, vla, vlo, vu, vv, vsup;
                        nc_create(gda15_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", nzr, &dz);
                        nc_def_dim(ncid, "y", nyr, &dy);
                        nc_def_dim(ncid, "x", nxr, &dx);
                        int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
                        nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                        nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                        nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                        nc_enddef(ncid);
                        float zv[nzr] = {100.0f, 350.0f, 600.0f, 1200.0f, 2500.0f, 4500.0f, 7000.0f, 10000.0f};
                        nc_put_var_float(ncid, vz, zv);
                        auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg15.lat);
                        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg15.lon);
                        std::vector<float> la(nyr * nxr), lo(nyr * nxr);
                        for (int j = 0; j < nyr; ++j)
                            for (int i = 0; i < nxr; ++i) {
                                la[j * nxr + i] = static_cast<float>(h_lat(ngg + j, ngg + i));
                                lo[j * nxr + i] = static_cast<float>(h_lon(ngg + j, ngg + i));
                            }
                        std::vector<float> bu(nzr * nyr * nxr, 25.0f), bv(nzr * nyr * nxr, 10.0f), bs(nzr * nyr * nxr, 2.0f);
                        nc_put_var_float(ncid, vla, la.data());
                        nc_put_var_float(ncid, vlo, lo.data());
                        nc_put_var_float(ncid, vu, bu.data());
                        nc_put_var_float(ncid, vv, bv.data());
                        nc_put_var_float(ncid, vsup, bs.data());
                        nc_close(ncid);
                    }
                    echo::ModelConfig mcfg15;
                    mcfg15.dycore = echo::DycoreType::FFSL;
                    mcfg15.dt = 60.0;
                    mcfg15.ffsl.n_fast_modes = 8;
                    echo::ffsl::Ffsl3DDycore dyc15(gg15, gr15, mcfg15, mcfg15.ffsl);
                    echo::io::GriddedDAConfig gda_cfg15;
                    gda_cfg15.enable_helmholtz_project = true;
                    echo::io::GriddedDAStats gst15{};
                    check(echo::io::apply_gridded_radar_da(gda15_nc, gg15, gr15, gda_cfg15, gs15, &dyc15.helmholtz(), &gst15),
                          "Tier-1.3 (15D): GriddedDA with 400..800m floor + increment-only Helmholtz succeeded");
                    std::remove(gda15_nc.c_str());

                    auto h_u_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs15.u);
                    double max_du_k0 = 0.0, max_du_aloft = 0.0;
                    for (int j = 0; j < gcfg15.ny; ++j)
                        for (int i = 0; i <= gcfg15.nx; ++i)
                            max_du_k0 = std::max(max_du_k0, std::abs(static_cast<double>(h_u_a(0, 0, ngg + j, ngg + i) - h_u_bg(0, 0, ngg + j, ngg + i))));
                    for (int k = 0; k < gcfg15.nz; ++k) {
                        const double za = static_cast<double>(h_zsg(k, ngg + 7, ngg + 7) - h_zwg(0, ngg + 7, ngg + 7));
                        if (za >= 1200.0) {
                            max_du_aloft = std::max(max_du_aloft, std::abs(static_cast<double>(h_u_a(0, k, ngg + 7, ngg + 7) - h_u_bg(0, k, ngg + 7, ngg + 7))));
                        }
                    }
                    std::cout << "  [15D] GriddedDA 400m Wind Floor & Inc-Helmholtz: max|du(k=0)|=" << max_du_k0
                              << " m/s (exact 0!), max|du(aloft)|=" << max_du_aloft << " m/s\n";
                    check(max_du_k0 < 1.0e-6 && max_du_aloft > 3.0,
                          "Tier-1.3 (15D): GriddedDA has exact 0.0 k=0 surface wind contamination & zero Helmholtz PBL recoil");
                }

                // [15E] 3D-Var tau_pbl(0)=0, smoothstep(300,1200) synoptic wind taper, bg_sigma_uv10=1.60, & exact adjoint < 1e-12
                {
                    echo::io::Balanced3DVarConfig vcfg15;
                    check(std::abs(vcfg15.syn_vert_loc_wind_m - 1500.0) < 1.0e-9 &&
                              std::abs(vcfg15.bg_sigma_uv10 - 1.60) < 1.0e-9,
                          "Tier-1.3 (15E-1): Balanced3DVarConfig defaults have syn_vert_loc_wind_m=1500m & bg_sigma_uv10=1.60");

                    echo::GridConfig vgc = cfg;
                    vgc.nx = 12; vgc.ny = 12; vgc.nz = 16; vgc.n_ens = 1;
                    vgc.dx = 8000.0; vgc.dy = 8000.0; vgc.z_top = 12000.0;
                    vgc.enable_coriolis = true;
                    echo::Grid vg(vgc);
                    echo::ReferenceState vr(vg);
                    vr.init_constant_N(vg, 290.0, 0.01);
                    echo::State vs(vgc);
                    vs.init_moisture_from_ref(vr);
                    Kokkos::deep_copy(vs.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(vs.u, echo::Real(4.0));
                    Kokkos::deep_copy(vs.sfc.u10m, echo::Real(4.0));
                    const double adj15 = echo::io::verify_balanced_3dvar_adjoint(vg, vr, vs, vcfg15);

                    // Inject strong aloft LLJ U3D obs (+18 m/s at z ~ 1600 m AGL) with ZERO surface wind obs:
                    // MUST update u aloft (>= 1200 m) while keeping k=0 (z_agl < 300 m) and U10m COMPLETELY uncontaminated!
                    auto h_zsv = vg.host_z_s();
                    auto h_zwv = vg.host_z_w();
                    const int ngv = vgc.ng;
                    int k_llj = 4;
                    for (int k = 0; k < vgc.nz; ++k) {
                        const double za = static_cast<double>(h_zsv(k, ngv + 6, ngv + 6) - h_zwv(0, ngv + 6, ngv + 6));
                        if (za >= 1500.0) { k_llj = k; break; }
                    }
                    std::vector<echo::da::Observation> llj_obs = {
                        {static_cast<echo::Real>(6.5 * vgc.dx), static_cast<echo::Real>(6.5 * vgc.dy),
                         h_zsv(k_llj, ngv + 6, ngv + 6), echo::Real(18.0), echo::Real(1.5), echo::Real(1.0),
                         static_cast<int>(echo::da::ObsType::U3D), echo::Real(0.0)}
                    };
                    echo::ModelConfig vmcfg;
                    vmcfg.dycore = echo::DycoreType::FFSL;
                    vmcfg.dt = 60.0;
                    vmcfg.ffsl.n_fast_modes = 8;
                    echo::ffsl::Ffsl3DDycore vdyc(vg, vr, vmcfg, vmcfg.ffsl);
                    const int n_llj = echo::io::apply_balanced_3dvar_deterministic(
                        vg, vr, llj_obs, vs, &vdyc.helmholtz(), vcfg15);
                    auto h_uv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, vs.u);
                    auto h_u10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, vs.sfc.u10m);
                    const double z0_agl = static_cast<double>(h_zsv(0, ngv + 6, ngv + 6) - h_zwv(0, ngv + 6, ngv + 6));
                    const double du_k0  = std::abs(static_cast<double>(h_uv(0, 0, ngv + 6, ngv + 6)) - 4.0);
                    const double du_10m = std::abs(static_cast<double>(h_u10(0, ngv + 6, ngv + 6)) - 4.0);
                    const double du_llj = static_cast<double>(h_uv(0, k_llj, ngv + 6, ngv + 6)) - 4.0;
                    std::cout << "  [15E] 3D-Var PBL Wind Isolation: adj_err=" << std::scientific << std::setprecision(2)
                              << adj15 << std::fixed << std::setprecision(4)
                              << " | LLJ obs(used=" << n_llj << ", z0=" << z0_agl << "m): |du_k0|=" << du_k0
                              << ", |du10m|=" << du_10m << ", du_llj=" << du_llj << " m/s\n";
                    check(adj15 < 1.0e-12 && n_llj == 1 && du_10m < 1.0e-6 &&
                              (z0_agl <= 300.0 ? (du_k0 < 1.0e-6) : (du_k0 < 0.25 * du_llj)) &&
                              du_llj > 4.0,
                          "Tier-1.3 (15E-2): 3D-Var exact adjoint <1e-12, zero aloft LLJ contamination at k=0/U10m, & full LLJ update aloft");
                }

                // [15F] Persistent VarBCState JSON save/load round-trip (< 1e-15) & error safety
                {
                    echo::io::VarBCState v_save;
                    v_save.enabled = true;
                    for (int c = 0; c < echo::io::VarBCState::kNumChannels; ++c) {
                        for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                            v_save.beta[c][p]   = -1.23456789012345 + 0.77 * c - 0.19 * p;
                            v_save.bg_std[c][p] = 0.25 + 0.5 * c + 0.1 * p;
                        }
                    }
                    const std::string vbc_json = "/tmp/echo_t15f_varbc.json";
                    const bool ok_save = echo::io::save_varbc_state(vbc_json, v_save);
                    echo::io::VarBCState v_load;
                    v_load.enabled = false;
                    const bool ok_load = echo::io::load_varbc_state(vbc_json, v_load);
                    std::remove(vbc_json.c_str());

                    double max_beta_err = 0.0, max_std_err = 0.0;
                    for (int c = 0; c < echo::io::VarBCState::kNumChannels; ++c) {
                        for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                            max_beta_err = std::max(max_beta_err, std::abs(v_load.beta[c][p] - v_save.beta[c][p]));
                            max_std_err  = std::max(max_std_err,  std::abs(v_load.bg_std[c][p] - v_save.bg_std[c][p]));
                        }
                    }
                    echo::io::VarBCState v_keep = v_load;
                    const bool miss_ret = echo::io::load_varbc_state("/tmp/echo_nonexistent_varbc_15f.json", v_keep);
                    std::cout << "  [15F] VarBCState JSON I/O: max_beta_err=" << std::scientific << std::setprecision(2)
                              << max_beta_err << ", max_std_err=" << max_std_err << std::fixed
                              << ", enabled=" << v_load.enabled << ", missing_ok=" << (!miss_ret) << "\n";
                    check(ok_save && ok_load && v_load.enabled == v_save.enabled &&
                              max_beta_err < 1.0e-14 && max_std_err < 1.0e-14 && !miss_ret &&
                              std::abs(v_keep.beta[0][0] - v_load.beta[0][0]) < 1.0e-15,
                          "Tier-2.2 (15F): Persistent VarBCState save/load round-trips exact FP64 (<1e-14) & preserves state on missing file");
                }

                // =============================================================
                // [16] DA / Cloudy-ABI / Radar Gap-Fill & Vert-Interp /
                //      CaLDAS Daytime Fallback / Col-11 CSV / FGAT Boost Suite
                // =============================================================
                // [16A] Cloudy ABI_IR103 & ABI_WV on cloud-free IC: near-zero T2m cooling & PWAT excess,
                //       exact discrete adjoint < 1e-12, and t_veg updated alongside t_skin
                {
                    echo::GridConfig acfg;
                    acfg.nx = 12; acfg.ny = 12; acfg.nz = 16; acfg.n_ens = 1;
                    acfg.dx = 8000.0; acfg.dy = 8000.0; acfg.z_top = 15000.0;
                    acfg.bc_x = echo::BoundaryType::Open; acfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid agrid(acfg);
                    echo::ReferenceState aref(agrid);
                    aref.init_constant_N(agrid, 290.0, 0.01);

                    echo::State ast(acfg);
                    ast.init_moisture_from_ref(aref);
                    ast.sfc.init_defaults(285.0f, 285.0f);
                    Kokkos::deep_copy(ast.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(ast.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(ast.sfc.t_skin, echo::Real(285.0));
                    Kokkos::deep_copy(ast.sfc.t_veg, echo::Real(285.0));
                    Kokkos::deep_copy(ast.sfc.t2m, echo::Real(285.0));
                    Kokkos::deep_copy(ast.qc, echo::StorageReal(0.0f));
                    Kokkos::deep_copy(ast.qi, echo::StorageReal(0.0f));

                    auto compute_mean_t2m_pwat = [&](const echo::State& st, double& t2m_m, double& pwat_m) {
                        auto ht2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t2m);
                        auto hqv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto hrb = aref.host_rho_bar();
                        auto hdz = agrid.host_dz_s();
                        double st2 = 0.0, spw = 0.0;
                        const int ng_a = acfg.ng;
                        for (int j = 0; j < acfg.ny; ++j) {
                            for (int i = 0; i < acfg.nx; ++i) {
                                st2 += static_cast<double>(ht2(0, ng_a + j, ng_a + i));
                                double pw = 0.0;
                                for (int k = 0; k < acfg.nz; ++k) {
                                    pw += static_cast<double>(hrb(k, ng_a + j, ng_a + i)) *
                                          static_cast<double>(hqv(0, k, ng_a + j, ng_a + i)) *
                                          static_cast<double>(hdz(k, ng_a + j, ng_a + i));
                                }
                                spw += pw;
                            }
                        }
                        t2m_m  = st2 / (acfg.ny * acfg.nx);
                        pwat_m = spw / (acfg.ny * acfg.nx);
                    };

                    double t2m_bg = 0.0, pwat_bg = 0.0;
                    compute_mean_t2m_pwat(ast, t2m_bg, pwat_bg);

                    // Inject cloudy ABI_IR103 (both deep-cloud 240 K and mid-cloud 278 K < T_skin - 6 K)
                    // plus deep-cloud ABI_WV69 (210 K) over a cloud-free cold-start IC
                    std::vector<echo::da::Observation> cld_obs;
                    for (int j = 2; j < acfg.ny - 2; j += 2) {
                        for (int i = 2; i < acfg.nx - 2; i += 2) {
                            echo::da::Observation o_deep;
                            o_deep.x_m = static_cast<echo::Real>((i + 0.5) * acfg.dx);
                            o_deep.y_m = static_cast<echo::Real>((j + 0.5) * acfg.dy);
                            o_deep.value = echo::Real(240.0);
                            o_deep.error_std = echo::Real(1.0);
                            o_deep.land_mask = echo::Real(1.0);
                            o_deep.type = static_cast<int>(echo::da::ObsType::ABI_IR103);
                            o_deep.aux_param = echo::Real(35.0);
                            o_deep.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                            cld_obs.push_back(o_deep);

                            echo::da::Observation o_mid = o_deep;
                            o_mid.value = echo::Real(277.8);  // -7.2 K below T_skin=285 K
                            cld_obs.push_back(o_mid);

                            echo::da::Observation o_wv = o_deep;
                            o_wv.type = static_cast<int>(echo::da::ObsType::ABI_WV69);
                            o_wv.value = echo::Real(210.0);
                            cld_obs.push_back(o_wv);
                        }
                    }

                    echo::io::Balanced3DVarConfig vcfg16;
                    vcfg16.enable_varbc = false;  // Stress-test without VarBC absorbing the cold cloud deck
                    echo::io::Balanced3DVarStats vst16{};
                    (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, cld_obs, ast, nullptr, vcfg16, &vst16);

                    double t2m_an = 0.0, pwat_an = 0.0;
                    compute_mean_t2m_pwat(ast, t2m_an, pwat_an);
                    const double dt2m_cld  = std::abs(t2m_an - t2m_bg);
                    const double dpwat_cld = std::abs(pwat_an - pwat_bg);

                    // Verify discrete adjoint remains exact < 1e-12
                    const auto adj16 = echo::io::verify_hybrid_envar_and_obs_adjoints(agrid, aref, ast, vcfg16);

                    // Also verify t_veg updates alongside t_skin when a warm T2m obs is assimilated
                    echo::da::Observation o_t2;
                    o_t2.x_m = static_cast<echo::Real>(6.5 * acfg.dx);
                    o_t2.y_m = static_cast<echo::Real>(6.5 * acfg.dy);
                    o_t2.value = echo::Real(290.0);
                    o_t2.error_std = echo::Real(0.5);
                    o_t2.land_mask = echo::Real(1.0);
                    o_t2.type = static_cast<int>(echo::da::ObsType::T2m);
                    auto h_tveg_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ast.sfc.t_veg);
                    const double tveg_pre = static_cast<double>(h_tveg_pre(0, acfg.ng + 6, acfg.ng + 6));
                    (void)echo::io::apply_balanced_3dvar_deterministic(agrid, aref, {o_t2}, ast, nullptr, vcfg16);
                    auto h_tveg_post = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ast.sfc.t_veg);
                    const double dtveg = static_cast<double>(h_tveg_post(0, acfg.ng + 6, acfg.ng + 6)) - tveg_pre;

                    std::cout << "  [16A] Cloudy-ABI Guard: |dT2m|=" << std::fixed << std::setprecision(4) << dt2m_cld
                              << " K (<0.15), |dPWAT|=" << dpwat_cld << " mm (<0.15), err_H_bt="
                              << std::scientific << std::setprecision(2) << adj16.err_H_bt
                              << ", dt_veg(warm T2m)=" << std::fixed << std::setprecision(3) << dtveg << " K\n";
                    check(dt2m_cld < 0.15 && dpwat_cld < 0.15 && adj16.err_H_bt < 1.0e-12 && dtveg > 0.5,
                          "v5.2 (16A): Cloudy ABI guard prevents T2m cooling & PWAT inflation, keeps H_BT adjoint < 1e-12, & updates t_veg");
                }

                // [16B] apply_fused_radar_nudging & LH-IAU: 0 Swiss-cheese holes, continuous vertical interpolation,
                //       < 2.5 dBZ cold-start melting-layer deficit, & gentle weak-echo LH-IAU taper
                {
                    echo::GridConfig rcfg16 = cfg;
                    rcfg16.nx = 12; rcfg16.ny = 12; rcfg16.nz = 16; rcfg16.n_ens = 1;
                    rcfg16.dx = 2000.0; rcfg16.dy = 2000.0; rcfg16.z_top = 8000.0;
                    rcfg16.dz_stretch = 1.0;
                    echo::Grid rg16(rcfg16);
                    echo::ReferenceState rr16(rg16);
                    rr16.init_constant_N(rg16, 286.0, 0.01);
                    echo::State rs16(rcfg16);
                    rs16.init_moisture_from_ref(rr16);
                    Kokkos::deep_copy(rs16.sfc.t_skin, echo::Real(286.0));
                    const int ng16 = rcfg16.ng;
                    auto h_lat16 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg16.lat);
                    auto h_lon16 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg16.lon);
                    auto h_zs16  = rg16.host_z_s();
                    auto h_tb16  = rr16.host_theta_bar();
                    auto h_pb16  = rr16.host_pi_bar();
                    auto h_rb16  = rr16.host_rho_bar();

                    // Build a COARSER 1D ascending lat/lon MRMS grid (spacing ~1.4x ECHO 2 km dx so
                    // scatter-only leaves Swiss-cheese unhit rows/cols!) with only 3 sparse vertical levels
                    // spanning 1000 m, 3000 m, 5000 m MSL (leaving many interior ECHO k levels unhit without vert interp!)
                    double lat_min = 1e9, lat_max = -1e9, lon_min = 1e9, lon_max = -1e9;
                    for (int j = 0; j < rcfg16.ny; ++j)
                        for (int i = 0; i < rcfg16.nx; ++i) {
                            lat_min = std::min(lat_min, static_cast<double>(h_lat16(ng16 + j, ng16 + i)));
                            lat_max = std::max(lat_max, static_cast<double>(h_lat16(ng16 + j, ng16 + i)));
                            lon_min = std::min(lon_min, static_cast<double>(h_lon16(ng16 + j, ng16 + i)));
                            lon_max = std::max(lon_max, static_cast<double>(h_lon16(ng16 + j, ng16 + i)));
                        }
                    const int ny_r = 9, nx_r = 9, nz_r = 3;
                    std::vector<float> zv_r = {1000.0f, 3000.0f, 5000.0f};
                    std::vector<float> lat_r(ny_r), lon_r(nx_r);
                    for (int j = 0; j < ny_r; ++j)
                        lat_r[j] = static_cast<float>(lat_min - 0.01 + (lat_max - lat_min + 0.02) * j / (ny_r - 1));
                    for (int i = 0; i < nx_r; ++i)
                        lon_r[i] = static_cast<float>(lon_min - 0.01 + (lon_max - lon_min + 0.02) * i / (nx_r - 1));

                    // Storm covers left/center (i < 7): uniform 38 dBZ; rightmost cols (i >= 7): confirmed clear air -99 dBZ
                    std::vector<float> dbz_r(static_cast<size_t>(nz_r) * ny_r * nx_r, -99.0f);
                    for (int k = 0; k < nz_r; ++k)
                        for (int j = 0; j < ny_r; ++j)
                            for (int i = 0; i < 7; ++i)
                                dbz_r[(static_cast<size_t>(k) * ny_r + j) * nx_r + i] = 38.0f;

                    const std::string rad16_nc = "/tmp/echo_t16b_mrms.nc";
                    {
                        int ncid = -1, dz, dy, dx, vz, vla, vlo, vdbz;
                        nc_create(rad16_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", nz_r, &dz);
                        nc_def_dim(ncid, "y", ny_r, &dy);
                        nc_def_dim(ncid, "x", nx_r, &dx);
                        int d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 1, &dy, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 1, &dx, &vlo);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_enddef(ncid);
                        nc_put_var_float(ncid, vz, zv_r.data());
                        nc_put_var_float(ncid, vla, lat_r.data());
                        nc_put_var_float(ncid, vlo, lon_r.data());
                        nc_put_var_float(ncid, vdbz, dbz_r.data());
                        nc_close(ncid);
                    }

                    // Set temperature profile so interior levels between 1000..5000 m include melting layer (~272.2..274.5 K)
                    {
                        auto h_thp = Kokkos::create_mirror_view(rs16.theta_p);
                        for (int k = 0; k < rcfg16.nz; ++k) {
                            for (int j = 0; j < rcfg16.ny_tot(); ++j) {
                                for (int i = 0; i < rcfg16.nx_tot(); ++i) {
                                    const double z = static_cast<double>(h_zs16(k, j, i));
                                    const double T_tgt = 285.0 - 0.0045 * z;  // 273.15 K at ~2633 m
                                    const double th_tgt = T_tgt / std::max(0.2, static_cast<double>(h_pb16(k, j, i)));
                                    h_thp(0, k, j, i) = static_cast<echo::Real>(th_tgt - static_cast<double>(h_tb16(k, j, i)));
                                }
                            }
                        }
                        Kokkos::deep_copy(rs16.theta_p, h_thp);
                    }

                    echo::io::FusedRadarConfig fr16;
                    fr16.nudge_weight = 0.65;  // Should auto-boost to 0.85 on cold-start qr+qi < 1e-6!
                    check(echo::io::apply_fused_radar_nudging(rad16_nc, rg16, rr16, fr16, rs16),
                          "v5.2 (16B-1): apply_fused_radar_nudging succeeded on coarse 1D MRMS grid");

                    auto h_qr16  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.qr);
                    auto h_nr16  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.nr);
                    auto h_qi16  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.qi);
                    auto h_qir16 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.qir);
                    auto h_bir16 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.bir);
                    auto h_ni16  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.ni);
                    auto h_thp16 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs16.theta_p);

                    int n_swiss_holes = 0, n_vert_checked = 0, n_vert_wet = 0, n_melt_cells = 0;
                    double mean_melt_deficit = 0.0;
                    for (int j = 2; j < rcfg16.ny - 2; ++j) {
                        for (int i = 1; i < 6; ++i) {  // Strictly inside 38 dBZ storm box
                            for (int k = 0; k < rcfg16.nz; ++k) {
                                const double z = static_cast<double>(h_zs16(k, ng16 + j, ng16 + i));
                                if (z < 1200.0 || z > 4800.0) continue;
                                const double T_k = static_cast<double>(h_tb16(k, ng16 + j, ng16 + i) + h_thp16(0, k, ng16 + j, ng16 + i)) *
                                                   static_cast<double>(h_pb16(k, ng16 + j, ng16 + i));
                                const double dbz_m = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                                    h_rb16(k, ng16 + j, ng16 + i),
                                    static_cast<echo::Real>(h_qr16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(h_nr16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(h_qi16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(h_qir16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(h_bir16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(h_ni16(0, k, ng16 + j, ng16 + i)),
                                    static_cast<echo::Real>(T_k)));
                                ++n_vert_checked;
                                if (dbz_m > 0.0) ++n_vert_wet;
                                else ++n_swiss_holes;
                                if (T_k >= 271.5 && T_k <= 274.8) {
                                    mean_melt_deficit += (38.0 - dbz_m);
                                    ++n_melt_cells;
                                }
                            }
                        }
                    }
                    mean_melt_deficit = (n_melt_cells > 0) ? (mean_melt_deficit / n_melt_cells) : 99.0;

                    // Verify LH-IAU binner ALSO fills all horizontal & interior vertical levels without holes
                    echo::io::RadarLatentHeatingIAU lh16;
                    echo::io::LatentHeatingIAUConfig lhc16;
                    lhc16.duration_s = 900.0;
                    check(lh16.init(rad16_nc, rg16, lhc16) && lh16.is_active(),
                          "v5.2 (16B-2): LH-IAU bin_radar_dbz_to_echo_grid succeeded on coarse sparse MRMS");
                    auto h_lh_dbz = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lh16.dbz_view());
                    int n_lh_holes = 0, n_lh_clr = 0;
                    for (int j = 2; j < rcfg16.ny - 2; ++j) {
                        for (int k = 0; k < rcfg16.nz; ++k) {
                            const double z = static_cast<double>(h_zs16(k, ng16 + j, ng16 + 3));
                            if (z < 1200.0 || z > 4800.0) continue;
                            for (int i = 1; i < 6; ++i) {
                                if (h_lh_dbz(k, j, i) < 35.0f) ++n_lh_holes;
                            }
                            if (h_lh_dbz(k, j, rcfg16.nx - 1) <= -50.0f && h_lh_dbz(k, j, rcfg16.nx - 1) > -150.0f) {
                                ++n_lh_clr;
                            }
                        }
                    }
                    std::remove(rad16_nc.c_str());

                    std::cout << "  [16B] Radar Gap-Fill & Vert-Interp: swiss_holes=" << n_swiss_holes
                              << ", vert_wet=" << n_vert_wet << "/" << n_vert_checked
                              << ", melt_deficit=" << std::fixed << std::setprecision(2) << mean_melt_deficit
                              << " dBZ (<2.5), lh_holes=" << n_lh_holes << ", lh_clr=" << n_lh_clr << "\n";
                    check(n_swiss_holes == 0 && n_vert_wet == n_vert_checked && n_vert_checked > 100 &&
                              mean_melt_deficit < 2.5 && n_lh_holes == 0 && n_lh_clr > 0,
                          "v5.2 (16B-3): 0 Swiss-cheese holes, continuous vertical seeding in Pass-A & LH-IAU, <2.5 dBZ melting-layer deficit");
                }

                // [16C] CaLDAS daytime analytical sw_dn fallback (18Z ON, 00Z winter night OFF) + t_veg sync
                //       + cold-start t_skin & frozen q_soil floor (leaving warm arid desert untouched)
                {
                    echo::GridConfig ccfg16;
                    ccfg16.nx = 8; ccfg16.ny = 8; ccfg16.nz = 12; ccfg16.n_ens = 1;
                    ccfg16.dx = 4000.0; ccfg16.dy = 4000.0; ccfg16.z_top = 12000.0;
                    ccfg16.ref_lat = 40.0; ccfg16.ref_lon = -90.0;
                    ccfg16.truelat1 = 35.0; ccfg16.truelat2 = 45.0;
                    echo::Grid cg16(ccfg16);
                    echo::ReferenceState cr16(cg16);
                    cr16.init_constant_N(cg16, 285.0, 0.01);
                    echo::State cs_day(ccfg16), cs_night(ccfg16);
                    cs_day.init_moisture_from_ref(cr16);
                    cs_night.init_moisture_from_ref(cr16);
                    cs_day.sfc.init_defaults(282.0f, 282.0f);
                    cs_night.sfc.init_defaults(282.0f, 282.0f);
                    for (echo::State* sp : {&cs_day, &cs_night}) {
                        Kokkos::deep_copy(sp->sfc.land_mask, echo::Real(1.0));
                        Kokkos::deep_copy(sp->sfc.snow_swe, echo::Real(0.0));
                        Kokkos::deep_copy(sp->sfc.sw_down, echo::Real(0.0));  // t=0 before radiation!
                        Kokkos::deep_copy(sp->sfc.t_soil, echo::Real(282.0));
                        Kokkos::deep_copy(sp->sfc.q_soil, echo::Real(0.22));
                        Kokkos::deep_copy(sp->sfc.t_skin, echo::Real(282.0));
                        Kokkos::deep_copy(sp->sfc.t_veg, echo::Real(282.0));
                        Kokkos::deep_copy(sp->sfc.t2m, echo::Real(282.0));
                        Kokkos::deep_copy(sp->sfc.q2m, echo::Real(0.005));
                        Kokkos::deep_copy(sp->qc, echo::StorageReal(0.0f));
                        Kokkos::deep_copy(sp->qi, echo::StorageReal(0.0f));
                    }
                    echo::View3D<echo::Real> dt16("t16c.dt", 1, ccfg16.ny, ccfg16.nx);
                    echo::View3D<echo::Real> dq16("t16c.dq", 1, ccfg16.ny, ccfg16.nx);
                    Kokkos::deep_copy(dt16, echo::Real(2.0));
                    Kokkos::deep_copy(dq16, echo::Real(-0.0005));

                    // Dec 5 (doy=339): 18Z (12:00 LST at -90E) MUST trigger analytical sw_dn fallback; 00Z (18:00 LST) MUST stay gated off!
                    auto st_day = echo::io::apply_caldas_soil_moisture_feedback(
                        cg16, cr16, dt16, dq16, cs_day, echo::View3D<echo::Real>{},
                        echo::Real(0.10), echo::Real(0.36), 339, 18.0);
                    auto st_night = echo::io::apply_caldas_soil_moisture_feedback(
                        cg16, cr16, dt16, dq16, cs_night, echo::View3D<echo::Real>{},
                        echo::Real(0.10), echo::Real(0.36), 339, 0.0);
                    auto h_tveg_day = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs_day.sfc.t_veg);
                    const double tveg_after = static_cast<double>(h_tveg_day(0, ccfg16.ng + 4, ccfg16.ng + 4));

                    // Cold-start load_init_netcdf (!has_w): t_skin blend & frozen q_soil floor vs warm & cold desert preservation
                    const std::string cold_nc = "/tmp/echo_t16c_cold_init.nc";
                    {
                        int ncid = -1, dz, dy, dx, dsoil;
                        int vu, vv, vth, vqv, vht, vlm, vsst, vbeta, vstype, vt2, vq2, vts, vsn, vtsoil, vqsoil;
                        nc_create(cold_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", ccfg16.nz, &dz);
                        nc_def_dim(ncid, "y", ccfg16.ny, &dy);
                        nc_def_dim(ncid, "x", ccfg16.nx, &dx);
                        nc_def_dim(ncid, "soil_layers", 4, &dsoil);
                        int d3[3] = {dz, dy, dx}, d2[2] = {dy, dx}, ds3[3] = {dsoil, dy, dx};
                        nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                        nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                        nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth);
                        nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv);
                        nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht);
                        nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm);
                        nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst);
                        nc_def_var(ncid, "soil_avail", NC_FLOAT, 2, d2, &vbeta);
                        nc_def_var(ncid, "soil_type", NC_FLOAT, 2, d2, &vstype);
                        nc_def_var(ncid, "t2m", NC_FLOAT, 2, d2, &vt2);
                        nc_def_var(ncid, "q2m", NC_FLOAT, 2, d2, &vq2);
                        nc_def_var(ncid, "t_skin", NC_FLOAT, 2, d2, &vts);
                        nc_def_var(ncid, "snow_swe", NC_FLOAT, 2, d2, &vsn);
                        nc_def_var(ncid, "t_soil", NC_FLOAT, 3, ds3, &vtsoil);
                        nc_def_var(ncid, "q_soil", NC_FLOAT, 3, ds3, &vqsoil);
                        nc_put_att_double(ncid, NC_GLOBAL, "dx", NC_DOUBLE, 1, &ccfg16.dx);
                        nc_put_att_double(ncid, NC_GLOBAL, "dy", NC_DOUBLE, 1, &ccfg16.dy);
                        nc_put_att_double(ncid, NC_GLOBAL, "z_top", NC_DOUBLE, 1, &ccfg16.z_top);
                        nc_put_att_double(ncid, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &ccfg16.ref_lat);
                        nc_put_att_double(ncid, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &ccfg16.ref_lon);
                        nc_enddef(ncid);
                        const size_t n2 = static_cast<size_t>(ccfg16.ny) * ccfg16.nx;
                        const size_t n3 = static_cast<size_t>(ccfg16.nz) * n2;
                        std::vector<float> z3(n3, 0.0f), th3(n3, 285.0f), qv3(n3, 0.004f);
                        std::vector<float> z2(n2, 0.0f), lm2(n2, 1.0f), sst2(n2, 280.0f);
                        std::vector<float> beta2(n2, 0.50f), stype2(n2, 4.0f);  // Silt Loam moist default
                        std::vector<float> t2(n2, 280.0f), q2(n2, 0.004f), ts(n2, 276.0f), sn(n2, 0.0f);
                        std::vector<float> tsoil(4 * n2, 272.0f), qsoil(4 * n2, 0.02f);
                        // Cell (2, 2): cold moist land (t_soil=272 K, q_soil=0.02, t_skin=276 < t2m-1.5=278.5)
                        // Cell (2, 5): warm arid desert (t_soil=295 K, snow=0, q_soil=0.04, t_skin=295)
                        // Cell (2, 6): cold arid Sand desert (t_soil=270 K, snow=0, soil_type=1, soil_avail=0.10, q_soil=0.04)
                        t2[2 * ccfg16.nx + 5] = 294.0f;
                        ts[2 * ccfg16.nx + 5] = 295.0f;
                        beta2[2 * ccfg16.nx + 5] = 0.10f;
                        stype2[2 * ccfg16.nx + 5] = 1.0f;
                        beta2[2 * ccfg16.nx + 6] = 0.10f;
                        stype2[2 * ccfg16.nx + 6] = 1.0f;
                        for (int s = 0; s < 4; ++s) {
                            tsoil[(s * ccfg16.ny + 2) * ccfg16.nx + 5] = 295.0f;
                            qsoil[(s * ccfg16.ny + 2) * ccfg16.nx + 5] = 0.04f;
                            tsoil[(s * ccfg16.ny + 2) * ccfg16.nx + 6] = 270.0f;
                            qsoil[(s * ccfg16.ny + 2) * ccfg16.nx + 6] = 0.04f;
                        }
                        nc_put_var_float(ncid, vu, z3.data());
                        nc_put_var_float(ncid, vv, z3.data());
                        nc_put_var_float(ncid, vth, th3.data());
                        nc_put_var_float(ncid, vqv, qv3.data());
                        nc_put_var_float(ncid, vht, z2.data());
                        nc_put_var_float(ncid, vlm, lm2.data());
                        nc_put_var_float(ncid, vsst, sst2.data());
                        nc_put_var_float(ncid, vbeta, beta2.data());
                        nc_put_var_float(ncid, vstype, stype2.data());
                        nc_put_var_float(ncid, vt2, t2.data());
                        nc_put_var_float(ncid, vq2, q2.data());
                        nc_put_var_float(ncid, vts, ts.data());
                        nc_put_var_float(ncid, vsn, sn.data());
                        nc_put_var_float(ncid, vtsoil, tsoil.data());
                        nc_put_var_float(ncid, vqsoil, qsoil.data());
                        nc_close(ncid);
                    }
                    echo::io::CaseMetadata cmeta;
                    std::unique_ptr<echo::Grid> lg_c;
                    std::unique_ptr<echo::ReferenceState> lr_c;
                    std::unique_ptr<echo::State> ls_c;
                    check(echo::io::load_init_netcdf(cold_nc, 1, cmeta, lg_c, lr_c, ls_c),
                          "v5.2 (16C-1): Cold-start load_init_netcdf succeeded");
                    std::remove(cold_nc.c_str());
                    auto h_ts_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls_c->sfc.t_skin);
                    auto h_qs_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls_c->sfc.q_soil);
                    const int ngc = lg_c->cfg.ng;
                    const double ts_blended     = static_cast<double>(h_ts_c(0, ngc + 2, ngc + 2));
                    const double qs_cold        = static_cast<double>(h_qs_c(0, 0, ngc + 2, ngc + 2));
                    const double qs_desert      = static_cast<double>(h_qs_c(0, 0, ngc + 2, ngc + 5));
                    const double qs_cold_desert = static_cast<double>(h_qs_c(0, 0, ngc + 2, ngc + 6));

                    std::cout << "  [16C] CaLDAS & Cold-IC: 18Z_cols=" << st_day.n_soil_cols
                              << " (mean|dw|=" << std::scientific << std::setprecision(2) << st_day.mean_abs_dw
                              << "), 00Z_cols=" << st_night.n_soil_cols
                              << ", t_veg_after=" << std::fixed << std::setprecision(2) << tveg_after
                              << " | t_skin_blend=" << ts_blended << " K, q_cold=" << qs_cold
                              << ", q_desert=" << qs_desert << ", q_cold_desert=" << qs_cold_desert << "\n";
                    check(st_day.n_soil_cols == ccfg16.ny * ccfg16.nx && st_day.mean_abs_dw > 1.0e-4 &&
                              st_night.n_soil_cols == 0 && tveg_after > 283.0 &&
                              std::abs(ts_blended - 278.0) < 0.05 &&
                              qs_cold >= 0.15 && std::abs(qs_desert - 0.04) < 1.0e-4 &&
                              std::abs(qs_cold_desert - 0.04) < 1.0e-4,
                          "v5.2 (16C-2): CaLDAS daytime 18Z fallback ON & 00Z night OFF, t_veg updated, cold-start t_skin blended & frozen q_soil floored (warm & cold deserts untouched)");
                }

                // [16D] load_obs_csv parses col 10 (quality) & col 11 (sat_zenith_deg) with 10-col backward compat
                {
                    const std::string csv16 = "/tmp/echo_t16d_obs.csv";
                    {
                        std::ofstream ofs(csv16);
                        ofs << "station,lat,lon,z_m,type,value,error_std,land_mask,holdout,time_s,quality,aux_param\n";
                        ofs << "ABI_P1," << cfg.ref_lat << "," << cfg.ref_lon << ",0.0,ABI_IR103,275.5,1.2,1.0,0,600.0,92.5,47.25\n";
                        ofs << "METAR10," << cfg.ref_lat << "," << cfg.ref_lon << ",10.0,T2m,281.0,1.0,1.0,0,300.0\n";
                    }
                    std::vector<echo::da::Observation> obs16;
                    int ho16 = 0;
                    check(echo::io::load_obs_csv(csv16, *grid, obs16, &ho16) && obs16.size() == 2u,
                          "v5.2 (16D-1): load_obs_csv parsed mixed 12-col & 10-col rows");
                    std::remove(csv16.c_str());
                    const double q_abi   = static_cast<double>(obs16[0].quality);
                    const double zen_abi = static_cast<double>(obs16[0].aux_param);
                    const double t_metar = static_cast<double>(obs16[1].time_s);
                    const double zen_def = static_cast<double>(obs16[1].aux_param);
                    std::cout << "  [16D] load_obs_csv Col 10/11: quality=" << q_abi
                              << ", sat_zenith_deg=" << zen_abi << " | 10-col time_s=" << t_metar
                              << ", default_aux=" << zen_def << "\n";
                    check(std::abs(q_abi - 92.5) < 1.0e-3 && std::abs(zen_abi - 47.25) < 1.0e-3 &&
                              std::abs(t_metar - 300.0) < 1.0e-3 && std::abs(zen_def) < 1.0e-6,
                          "v5.2 (16D-2): load_obs_csv accurately reads col 10 quality & col 11 sat_zenith_deg with 10-col compatibility");
                }

                // [16E] Deterministic FGAT innovation recording at exact arrival time_s + Boost Manifest JSON & clock handoff
                {
                    echo::GridConfig fcfg16;
                    fcfg16.nx = 10; fcfg16.ny = 10; fcfg16.nz = 12; fcfg16.n_ens = 1;
                    fcfg16.dx = 8000.0; fcfg16.dy = 8000.0; fcfg16.z_top = 12000.0;
                    echo::Grid fg16(fcfg16);
                    echo::ReferenceState fr16(fg16);
                    fr16.init_constant_N(fg16, 285.0, 0.01);
                    echo::State fs16(fcfg16);
                    fs16.init_moisture_from_ref(fr16);
                    Kokkos::deep_copy(fs16.sfc.land_mask, echo::Real(1.0));

                    // Two T2m obs at different arrival times: t=0 s (obs=281.5 K) & t=120 s (obs=285.5 K)
                    // Background evolves linearly: t=0 -> 280.0 K, t=60 -> 282.0 K, t=120 -> 284.0 K.
                    // Exact FGAT innovations: d(t=0) = +1.5 K, d(t=120) = +1.5 K (both POSITIVE -> must WARM T2m!).
                    // (Non-FGAT evaluated at t=120 would see d(t=0) = 281.5 - 284.0 = -2.5 K -> wrong sign!)
                    echo::da::Observation o_early{};
                    o_early.x_m = static_cast<echo::Real>(5.5 * fcfg16.dx);
                    o_early.y_m = static_cast<echo::Real>(5.5 * fcfg16.dy);
                    o_early.value = echo::Real(281.5);
                    o_early.error_std = echo::Real(0.5);
                    o_early.land_mask = echo::Real(1.0);
                    o_early.type = static_cast<int>(echo::da::ObsType::T2m);
                    o_early.time_s = echo::Real(0.0);

                    echo::da::Observation o_late = o_early;
                    o_late.x_m = static_cast<echo::Real>(4.5 * fcfg16.dx);
                    o_late.value = echo::Real(285.5);
                    o_late.time_s = echo::Real(120.0);

                    std::vector<echo::da::Observation> fgat_obs = {o_early, o_late};
                    echo::da::EnsembleObsTrajectory fgat_traj(fgat_obs, 1);

                    // Step t=0, 60, 120 s with half-width 30 s
                    Kokkos::deep_copy(fs16.sfc.t2m, echo::Real(280.0));
                    const int r0 = echo::da::record_obs_slot(fg16, fr16, fs16, 0.0, 30.0, fgat_traj);
                    Kokkos::deep_copy(fs16.sfc.t2m, echo::Real(282.0));
                    const int r1 = echo::da::record_obs_slot(fg16, fr16, fs16, 60.0, 30.0, fgat_traj);
                    Kokkos::deep_copy(fs16.sfc.t2m, echo::Real(284.0));
                    const int r2 = echo::da::record_obs_slot(fg16, fr16, fs16, 120.0, 30.0, fgat_traj);

                    auto h_yb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fgat_traj.yb_vals);
                    const double yb0 = static_cast<double>(h_yb(0, 0));
                    const double yb1 = static_cast<double>(h_yb(1, 0));

                    echo::io::Balanced3DVarConfig vcfg_fg{};
                    echo::io::Balanced3DVarStats vst_fg{};
                    const int n_fg = echo::io::apply_balanced_3dvar_deterministic(
                        fg16, fr16, fgat_obs, fs16, nullptr, vcfg_fg, &vst_fg,
                        nullptr, nullptr, nullptr, &fgat_traj, nullptr);
                    auto h_t2_fg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs16.sfc.t2m);
                    const double dt2_fg = static_cast<double>(h_t2_fg(0, fcfg16.ng + 5, fcfg16.ng + 5)) - 284.0;

                    // Verify --boost-manifest JSON parser & midnight clock handoff
                    const std::string man16 = "/tmp/echo_t16e_boost_manifest.json";
                    {
                        std::ofstream ofs(man16);
                        ofs << "{\n"
                            << "  \"legs\": [\n"
                            << "    {\"duration_min\": 60, \"obs_csv\": \"obs_22z.csv\", \"mrms_goes\": \"mrms_22z.nc\", \"use_fgat\": true},\n"
                            << "    {\"duration_min\": 15, \"obs_csv\": \"obs_00z.csv\", \"mrms_goes\": \"mrms_00z.nc\", "
                            << "\"lh_iau_radar\": \"mrms_2345z.nc\", \"lh_iau_radar_end\": \"mrms_00z.nc\", "
                            << "\"lh_iau_minutes\": 15, \"use_fgat\": false}\n"
                            << "  ]\n"
                            << "}\n";
                    }
                    std::vector<echo::io::BoostLegConfig> legs16;
                    const bool ok_man = echo::io::load_boost_manifest(man16, legs16);
                    std::remove(man16.c_str());

                    echo::io::CaseMetadata m_clk;
                    m_clk.day_of_year = 338.0;
                    m_clk.utc_hour = 21.0;
                    m_clk.valid_time_utc = "2026-12-04T21:00:00Z";
                    echo::io::advance_case_metadata_time(m_clk, 10800.0);  // +3h across midnight -> 2026-12-05T00:00:00Z

                    std::cout << "  [16E] FGAT & Boost Manifest: rec=(" << r0 << "," << r1 << "," << r2
                              << "), yb=(" << yb0 << "," << yb1 << "), n_fg=" << n_fg
                              << ", dT2m_fgat=+" << std::fixed << std::setprecision(3) << dt2_fg
                              << " K, legs=" << legs16.size() << ", clk=" << m_clk.valid_time_utc << "\n";
                    check(r0 == 1 && r1 == 0 && r2 == 1 &&
                              std::abs(yb0 - 280.0) < 1.0e-4 && std::abs(yb1 - 284.0) < 1.0e-4 &&
                              n_fg == 2 && vst_fg.used_4d_traj && vst_fg.cost_monotone && dt2_fg > 0.5 &&
                              ok_man && legs16.size() == 2u &&
                              std::abs(legs16[0].duration_min - 60.0) < 1e-6 && legs16[0].use_fgat &&
                              legs16[1].lh_iau_radar == "mrms_2345z.nc" &&
                              legs16[1].lh_iau_radar_end == "mrms_00z.nc" && !legs16[1].use_fgat &&
                              m_clk.valid_time_utc == "2026-12-05T00:00:00Z" &&
                              std::abs(m_clk.utc_hour) < 1e-6 && std::abs(m_clk.day_of_year - 339.0) < 1e-6,
                          "v5.2 (16E): FGAT records exact arrival-time yb & solves positive innovation; boost manifest & clock handoff exact");

                    // [16F] FGAT bypass for MW_TB and GPSRO (prevents zero yb_vals from clobbering GPU innovations!)
                    {
                        echo::State fs_mw(fcfg16);
                        fs_mw.init_moisture_from_ref(fr16);
                        Kokkos::deep_copy(fs_mw.sfc.land_mask, echo::Real(1.0));
                        Kokkos::deep_copy(fs_mw.sfc.t_skin, echo::Real(282.0));
                        Kokkos::deep_copy(fs_mw.sfc.t2m, echo::Real(282.0));

                        // Evaluate exact background MW_TB (ch 3 = 54.4 GHz) & GPSRO (4 km) via a 1st pass or realistic obs
                        echo::da::Observation o_mw{};
                        o_mw.x_m = static_cast<echo::Real>(5.5 * fcfg16.dx);
                        o_mw.y_m = static_cast<echo::Real>(5.5 * fcfg16.dy);
                        o_mw.z_m = echo::Real(3.0);  // Channel 3 (54.4 GHz O2 mid-trop)
                        o_mw.value = echo::Real(240.0);
                        o_mw.error_std = echo::Real(1.0);
                        o_mw.land_mask = echo::Real(1.0);
                        o_mw.type = static_cast<int>(echo::da::ObsType::MW_TB);
                        o_mw.time_s = echo::Real(60.0);
                        o_mw.aux_param = echo::Real(15.0);  // 15 deg zenith

                        echo::da::Observation o_ro{};
                        o_ro.x_m = static_cast<echo::Real>(4.5 * fcfg16.dx);
                        o_ro.y_m = static_cast<echo::Real>(4.5 * fcfg16.dy);
                        o_ro.z_m = echo::Real(4000.0);
                        o_ro.value = echo::Real(0.011);
                        o_ro.error_std = echo::Real(0.0005);
                        o_ro.land_mask = echo::Real(1.0);
                        o_ro.type = static_cast<int>(echo::da::ObsType::GPSRO);
                        o_ro.time_s = echo::Real(60.0);
                        o_ro.aux_param = echo::Real(90.0);

                        std::vector<echo::da::Observation> sat_obs = {o_early, o_mw, o_ro};
                        echo::da::EnsembleObsTrajectory sat_traj(sat_obs, 1);
                        // Record trajectory (MW_TB and GPSRO get yb_vals=0.0 in record_obs_slot; T2m gets 282.0)
                        echo::da::record_obs_slot(fg16, fr16, fs_mw, 0.0, 30.0, sat_traj);
                        echo::da::record_obs_slot(fg16, fr16, fs_mw, 60.0, 30.0, sat_traj);

                        echo::io::Balanced3DVarConfig vcfg_sat{};
                        vcfg_sat.enable_mw_tb = true;
                        echo::io::Balanced3DVarStats vst_sat{};
                        echo::io::apply_balanced_3dvar_deterministic(
                            fg16, fr16, sat_obs, fs_mw, nullptr, vcfg_sat, &vst_sat,
                            nullptr, nullptr, nullptr, &sat_traj, nullptr);
                        std::cout << "  [16F] v5.3.2 FGAT Sat Bypass: used=" << vst_sat.n_obs_used
                                  << " (MW=" << vst_sat.n_mw_used << ", GPSRO=" << vst_sat.n_gpsro_used
                                  << "), used_4d_traj=" << vst_sat.used_4d_traj << "\n";
                        check(vst_sat.used_4d_traj && vst_sat.n_mw_used == 1 && vst_sat.n_gpsro_used == 1 &&
                                  vst_sat.cost_monotone,
                              "v5.3.2 (16F): FGAT bypass rescues MW_TB & GPSRO from 0.0 trajectory clobber");
                    }
                }
            }


            // -----------------------------------------------------------------
            // [17] Terrain/Coastline-Aware 3D-Var + Multi-Outer-Loop & Smooth Huber VarQC
            // -----------------------------------------------------------------
    {
                // [17A] Exact Discrete Adjoint (<1e-12) WITH BOTH 1000 m Terrain Step AND Coastline Active
                {
                    echo::GridConfig wcfg = cfg;
                    wcfg.nx = 16; wcfg.ny = 16; wcfg.nz = 12; wcfg.n_ens = 4;
                    wcfg.dx = 8000.0; wcfg.dy = 8000.0; wcfg.z_top = 12000.0;
                    wcfg.enable_coriolis = true;
                    wcfg.enable_map_factors = true;
                    echo::Grid wg(wcfg);
                    auto h_ht = Kokkos::create_mirror_view(wg.h_topo);
                    for (int j = 0; j < wcfg.ny_tot(); ++j) {
                        for (int i = 0; i < wcfg.nx_tot(); ++i) {
                            // Sharp 1000 m mountain cliff at i = ng + 8
                            h_ht(j, i) = (i >= wcfg.ng + 8) ? echo::Real(1000.0) : echo::Real(0.0);
                        }
                    }
                    wg.set_terrain(h_ht);
                    echo::ReferenceState wr(wg);
                    wr.init_constant_N(wg, 288.0, 0.01);
                    echo::State ws(wcfg);
                    ws.init_moisture_from_ref(wr);
                    ws.sfc.init_defaults(288.0f, 288.0f);
                    auto h_lm = Kokkos::create_mirror_view(ws.sfc.land_mask);
                    for (int j = 0; j < wcfg.ny_tot(); ++j) {
                        for (int i = 0; i < wcfg.nx_tot(); ++i) {
                            // Orthogonal coastline at j = ng + 8 (south water=0, north land=1)
                            h_lm(j, i) = (j >= wcfg.ng + 8) ? echo::Real(1.0) : echo::Real(0.0);
                        }
                    }
                    Kokkos::deep_copy(ws.sfc.land_mask, h_lm);
                    // Non-zero ensemble spread for hybrid U_e / U_hyb adjoint check
                    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ws.theta_p);
                    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ws.qv);
                    auto h_t2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ws.sfc.t2m);
                    for (int e = 0; e < wcfg.n_ens; ++e) {
                        const double sgn = static_cast<double>(e) - 1.5;
                        for (int k = 0; k < wcfg.nz; ++k) {
                            for (int j = 0; j < wcfg.ny_tot(); ++j) {
                                for (int i = 0; i < wcfg.nx_tot(); ++i) {
                                    h_thp(e, k, j, i) = static_cast<echo::Real>(0.6 * sgn * std::sin(0.3 * i + 0.2 * j + 0.4 * k));
                                    h_qv(e, k, j, i)  = static_cast<echo::Real>(std::max(1.0e-5, 0.006 + 0.0005 * sgn * std::cos(0.25 * i - 0.3 * j)));
                                }
                            }
                        }
                        for (int j = 0; j < wcfg.ny_tot(); ++j) {
                            for (int i = 0; i < wcfg.nx_tot(); ++i) {
                                h_t2(e, j, i) = static_cast<echo::Real>(288.0 + 0.8 * sgn * std::cos(0.4 * i + 0.3 * j));
                            }
                        }
                    }
                    Kokkos::deep_copy(ws.theta_p, h_thp);
                    Kokkos::deep_copy(ws.qv, h_qv);
                    Kokkos::deep_copy(ws.sfc.t2m, h_t2);

                    echo::io::Balanced3DVarConfig w3cfg{};
                    w3cfg.syn_horiz_loc_m  = 40000.0;
                    w3cfg.sfc_horiz_loc_m  = 32000.0;
                    w3cfg.hybrid_beta      = 0.5;
                    w3cfg.var_topo_scale_m = 300.0;
                    w3cfg.var_coast_block  = true;

                    const double err_us = echo::io::verify_balanced_3dvar_adjoint(wg, wr, ws, w3cfg);
                    const auto adj_w54  = echo::io::verify_hybrid_envar_and_obs_adjoints(wg, wr, ws, w3cfg);
                    std::cout << "  [17A] W5.4 Terrain(1000m)+Coastline Adjoint: err_U_s="
                              << std::scientific << std::setprecision(3) << err_us
                              << ", B^1/2=" << adj_w54.err_B_half
                              << ", U_s=" << adj_w54.err_U_static
                              << ", U_e=" << adj_w54.err_U_ens
                              << ", U_hyb=" << adj_w54.err_U_hyb
                              << ", coast_leak=" << adj_w54.coast_leak_U_e << std::fixed << "\n";
                    check(err_us < 1.0e-12 && adj_w54.err_B_half < 1.0e-12 &&
                              adj_w54.err_U_static < 1.0e-12 && adj_w54.err_U_ens < 1.0e-12 &&
                              adj_w54.err_U_hyb < 1.0e-12 && adj_w54.coast_leak_U_e == 0.0,
                          "W5.4 (17A): Exact discrete adjoint <1e-12 with 1000 m terrain cliff AND coastline active");
                }

                // [17B] Coastline 0.000000 Leakage & >85% Suppression Across 1000 m Terrain Cliff
                {
                    // (B1) Coastline blocking: land obs adjacent to shoreline -> 0.000000 water leakage
                    echo::GridConfig ccfg = cfg;
                    ccfg.nx = 20; ccfg.ny = 12; ccfg.nz = 12; ccfg.n_ens = 1;
                    ccfg.dx = 8000.0; ccfg.dy = 8000.0; ccfg.z_top = 12000.0;
                    echo::Grid cg(ccfg);
                    echo::ReferenceState cr(cg);
                    cr.init_constant_N(cg, 288.0, 0.01);

                    auto make_coast_state = [&]() {
                        echo::State s(ccfg);
                        s.init_moisture_from_ref(cr);
                        s.sfc.init_defaults(288.0f, 288.0f);
                        auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
                        for (int j = 0; j < ccfg.ny_tot(); ++j) {
                            for (int i = 0; i < ccfg.nx_tot(); ++i) {
                                h_lm(j, i) = (i < ccfg.ng + 10) ? echo::Real(1.0) : echo::Real(0.0);
                            }
                        }
                        Kokkos::deep_copy(s.sfc.land_mask, h_lm);
                        return s;
                    };

                    echo::State s_cblk = make_coast_state();
                    echo::State s_cfree = make_coast_state();
                    auto h_zs_c = cg.host_z_s();
                    auto h_tb_c = cr.host_theta_bar();
                    const int jc_b = 6, ic_land = 9;  // Right next to coastline (i=10 is water!)
                    std::vector<echo::da::Observation> coast_obs;
                    {
                        echo::da::Observation ot2{};
                        ot2.x_m = static_cast<echo::Real>((ic_land + 0.5) * ccfg.dx);
                        ot2.y_m = static_cast<echo::Real>((jc_b + 0.5) * ccfg.dy);
                        ot2.z_m = echo::Real(2.0);
                        ot2.value = echo::Real(293.0);  // +5 K land T2m
                        ot2.error_std = echo::Real(0.6);
                        ot2.land_mask = echo::Real(1.0);
                        ot2.type = static_cast<int>(echo::da::ObsType::T2m);
                        coast_obs.push_back(ot2);

                        echo::da::Observation oth0{};
                        oth0.x_m = static_cast<echo::Real>((ic_land + 0.5) * ccfg.dx);
                        oth0.y_m = static_cast<echo::Real>((jc_b + 0.5) * ccfg.dy);
                        oth0.z_m = h_zs_c(0, ccfg.ng + jc_b, ccfg.ng + ic_land);
                        oth0.value = h_tb_c(0, ccfg.ng + jc_b, ccfg.ng + ic_land) + echo::Real(4.0);  // +4 K near-sfc Theta3D
                        oth0.error_std = echo::Real(0.6);
                        oth0.land_mask = echo::Real(1.0);
                        oth0.type = static_cast<int>(echo::da::ObsType::Theta3D);
                        coast_obs.push_back(oth0);
                    }

                    echo::io::Balanced3DVarConfig cfg_cb{};
                    cfg_cb.syn_horiz_loc_m  = 40000.0;
                    cfg_cb.sfc_horiz_loc_m  = 32000.0;
                    cfg_cb.var_topo_scale_m = 300.0;
                    cfg_cb.var_coast_block  = true;
                    cfg_cb.varqc_huber      = false;
                    cfg_cb.var_outer_loops  = 1;
                    echo::io::apply_balanced_3dvar_deterministic(cg, cr, coast_obs, s_cblk, nullptr, cfg_cb);

                    echo::io::Balanced3DVarConfig cfg_cf = cfg_cb;
                    cfg_cf.var_coast_block = false;
                    echo::io::apply_balanced_3dvar_deterministic(cg, cr, coast_obs, s_cfree, nullptr, cfg_cf);

                    auto ht2_b  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cblk.sfc.t2m);
                    auto hth_b  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cblk.theta_p);
                    auto ht2_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cfree.sfc.t2m);
                    auto hth_f  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cfree.theta_p);
                    double max_water_t2_blk = 0.0, max_water_th0_blk = 0.0;
                    double max_water_t2_free = 0.0, max_water_th0_free = 0.0;
                    for (int j = 0; j < ccfg.ny; ++j) {
                        for (int i = 10; i < ccfg.nx; ++i) {
                            const int gj = ccfg.ng + j, gi = ccfg.ng + i;
                            max_water_t2_blk   = std::max(max_water_t2_blk,   std::abs(static_cast<double>(ht2_b(0, gj, gi)) - 288.0));
                            max_water_th0_blk  = std::max(max_water_th0_blk,  std::abs(static_cast<double>(hth_b(0, 0, gj, gi))));
                            max_water_t2_free  = std::max(max_water_t2_free,  std::abs(static_cast<double>(ht2_f(0, gj, gi)) - 288.0));
                            max_water_th0_free = std::max(max_water_th0_free, std::abs(static_cast<double>(hth_f(0, 0, gj, gi))));
                        }
                    }
                    const double land_t2_blk  = static_cast<double>(ht2_b(0, ccfg.ng + jc_b, ccfg.ng + ic_land)) - 288.0;
                    const double land_th0_blk = static_cast<double>(hth_b(0, 0, ccfg.ng + jc_b, ccfg.ng + ic_land));

                    // (B2) 1000 m Terrain Cliff Suppression (>85% near-surface <=1 km AGL, <5% aloft 500 hPa!)
                    echo::Grid tg(ccfg);
                    auto h_ht_t = Kokkos::create_mirror_view(tg.h_topo);
                    for (int j = 0; j < ccfg.ny_tot(); ++j) {
                        for (int i = 0; i < ccfg.nx_tot(); ++i) {
                            h_ht_t(j, i) = (i >= ccfg.ng + 10) ? echo::Real(1000.0) : echo::Real(0.0);
                        }
                    }
                    tg.set_terrain(h_ht_t);
                    echo::ReferenceState tr(tg);
                    tr.init_constant_N(tg, 288.0, 0.01);

                    auto make_land_state = [&]() {
                        echo::State s(ccfg);
                        s.init_moisture_from_ref(tr);
                        s.sfc.init_defaults(288.0f, 288.0f);
                        Kokkos::deep_copy(s.sfc.land_mask, echo::Real(1.0));
                        return s;
                    };
                    echo::State s_topo_on   = make_land_state();
                    echo::State s_topo_off  = make_land_state();
                    echo::State s_aloft_on  = make_land_state();
                    echo::State s_aloft_off = make_land_state();

                    auto h_zs_t = tg.host_z_s();
                    auto h_tb_t = tr.host_theta_bar();
                    const int k_sfc   = 0;  // Near-surface (<= 1 km AGL, is_near_sfc_k == 1)
                    const int k_aloft = 5;  // Aloft (~5.5 km AGL, ~500 hPa, is_near_sfc_k == 0)
                    std::vector<echo::da::Observation> topo_sfc_obs, topo_aloft_obs;
                    {
                        echo::da::Observation ot2{};
                        ot2.x_m = static_cast<echo::Real>((ic_land + 0.5) * ccfg.dx);
                        ot2.y_m = static_cast<echo::Real>((jc_b + 0.5) * ccfg.dy);
                        ot2.z_m = echo::Real(2.0);
                        ot2.value = echo::Real(293.0);  // +5 K valley T2m
                        ot2.error_std = echo::Real(0.6);
                        ot2.land_mask = echo::Real(1.0);
                        ot2.type = static_cast<int>(echo::da::ObsType::T2m);
                        topo_sfc_obs.push_back(ot2);

                        echo::da::Observation oth0{};
                        oth0.x_m = static_cast<echo::Real>((ic_land + 0.5) * ccfg.dx);
                        oth0.y_m = static_cast<echo::Real>((jc_b + 0.5) * ccfg.dy);
                        oth0.z_m = h_zs_t(k_sfc, ccfg.ng + jc_b, ccfg.ng + ic_land);
                        oth0.value = h_tb_t(k_sfc, ccfg.ng + jc_b, ccfg.ng + ic_land) + echo::Real(5.0);  // +5 K near-sfc Theta3D
                        oth0.error_std = echo::Real(0.6);
                        oth0.land_mask = echo::Real(1.0);
                        oth0.type = static_cast<int>(echo::da::ObsType::Theta3D);
                        topo_sfc_obs.push_back(oth0);

                        echo::da::Observation otha{};
                        otha.x_m = static_cast<echo::Real>((ic_land + 0.5) * ccfg.dx);
                        otha.y_m = static_cast<echo::Real>((jc_b + 0.5) * ccfg.dy);
                        otha.z_m = h_zs_t(k_aloft, ccfg.ng + jc_b, ccfg.ng + ic_land);
                        otha.value = h_tb_t(k_aloft, ccfg.ng + jc_b, ccfg.ng + ic_land) + echo::Real(5.0);  // +5 K aloft Theta3D
                        otha.error_std = echo::Real(0.6);
                        otha.land_mask = echo::Real(1.0);
                        otha.type = static_cast<int>(echo::da::ObsType::Theta3D);
                        topo_aloft_obs.push_back(otha);
                    }

                    echo::io::Balanced3DVarConfig cfg_ton{};
                    cfg_ton.syn_horiz_loc_m  = 48000.0;
                    cfg_ton.sfc_horiz_loc_m  = 40000.0;
                    cfg_ton.var_topo_scale_m = 300.0;
                    cfg_ton.var_coast_block  = true;
                    cfg_ton.varqc_huber      = false;
                    cfg_ton.var_outer_loops  = 1;
                    echo::io::apply_balanced_3dvar_deterministic(tg, tr, topo_sfc_obs,   s_topo_on,  nullptr, cfg_ton);
                    echo::io::apply_balanced_3dvar_deterministic(tg, tr, topo_aloft_obs, s_aloft_on, nullptr, cfg_ton);

                    echo::io::Balanced3DVarConfig cfg_toff = cfg_ton;
                    cfg_toff.var_topo_scale_m = 0.0;  // Disabled
                    echo::io::apply_balanced_3dvar_deterministic(tg, tr, topo_sfc_obs,   s_topo_off,  nullptr, cfg_toff);
                    echo::io::apply_balanced_3dvar_deterministic(tg, tr, topo_aloft_obs, s_aloft_off, nullptr, cfg_toff);

                    auto ht2_on  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_topo_on.sfc.t2m);
                    auto hth_on  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_topo_on.theta_p);
                    auto ht2_off = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_topo_off.sfc.t2m);
                    auto hth_off = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_topo_off.theta_p);
                    auto ha_on   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_aloft_on.theta_p);
                    auto ha_off  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_aloft_off.theta_p);

                    const int gj_c = ccfg.ng + jc_b, gi_val = ccfg.ng + 9, gi_mtn = ccfg.ng + 10;
                    const double t2_val_on    = static_cast<double>(ht2_on(0, gj_c, gi_val)) - 288.0;
                    const double t2_mtn_on    = static_cast<double>(ht2_on(0, gj_c, gi_mtn)) - 288.0;
                    const double t2_mtn_off   = static_cast<double>(ht2_off(0, gj_c, gi_mtn)) - 288.0;
                    const double th_val_on    = static_cast<double>(hth_on(0, k_sfc, gj_c, gi_val));
                    const double th_mtn_on    = static_cast<double>(hth_on(0, k_sfc, gj_c, gi_mtn));
                    const double th_mtn_off   = static_cast<double>(hth_off(0, k_sfc, gj_c, gi_mtn));
                    const double tha_mtn_on   = static_cast<double>(ha_on(0, k_aloft, gj_c, gi_mtn));
                    const double tha_mtn_off  = static_cast<double>(ha_off(0, k_aloft, gj_c, gi_mtn));
                    const double sup_t2_pct   = 100.0 * (1.0 - std::abs(t2_mtn_on) / std::max(1.0e-12, std::abs(t2_mtn_off)));
                    const double sup_th_pct   = 100.0 * (1.0 - std::abs(th_mtn_on) / std::max(1.0e-12, std::abs(th_mtn_off)));
                    const double sup_aloft_pc = 100.0 * (1.0 - std::abs(tha_mtn_on) / std::max(1.0e-12, std::abs(tha_mtn_off)));

                    std::cout << std::fixed << std::setprecision(6)
                              << "  [17B] W5.4 Coastline & 1000m Cliff: water_leak(T2m=" << max_water_t2_blk
                              << ", Th0=" << max_water_th0_blk << ") [unblocked: T2m=" << std::setprecision(3)
                              << max_water_t2_free << ", Th0=" << max_water_th0_free << "]"
                              << " | 1000m cliff suppress: T2m=" << std::setprecision(2) << sup_t2_pct
                              << "% (" << std::setprecision(4) << t2_mtn_off << "->" << t2_mtn_on
                              << " K), Th_sfc=" << std::setprecision(2) << sup_th_pct
                              << "% (" << std::setprecision(4) << th_mtn_off << "->" << th_mtn_on
                              << " K), Th_aloft=" << std::setprecision(2) << sup_aloft_pc << "%\n";
                    check(land_t2_blk > 2.5 && land_th0_blk > 2.0 &&
                              max_water_t2_blk == 0.0 && max_water_th0_blk == 0.0 &&
                              max_water_t2_free > 1.0 && max_water_th0_free > 0.5 &&
                              t2_val_on > 2.5 && th_val_on > 2.5 &&
                              sup_t2_pct > 85.0 && sup_th_pct > 85.0 &&
                              tha_mtn_on > 2.5 && std::abs(sup_aloft_pc) < 5.0,
                          "W5.4+P1-2 (17B): 0.000000 coastline leakage, >85% near-sfc 1000 m cliff suppression & undamped aloft 500 hPa");
                }

                // [17C] Multi-Outer-Loop Incremental 3D-Var: Exact x_b Anchoring, Monotonic Cost Reduction & Tighter Nonlinear Fit
                {
                    // (C1) Linear x_b anchoring invariance: 2 outer loops == 1 outer loop on linear obs with Huber OFF
                    echo::GridConfig lcfg = cfg;
                    lcfg.nx = 14; lcfg.ny = 14; lcfg.nz = 10; lcfg.n_ens = 1;
                    lcfg.dx = 10000.0; lcfg.dy = 10000.0; lcfg.z_top = 10000.0;
                    echo::Grid lg(lcfg);
                    echo::ReferenceState lr(lg);
                    lr.init_constant_N(lg, 288.0, 0.01);
                    echo::State ls1(lcfg), ls2(lcfg);
                    ls1.init_moisture_from_ref(lr); ls2.init_moisture_from_ref(lr);
                    ls1.sfc.init_defaults(288.0f, 288.0f); ls2.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(ls1.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(ls2.sfc.land_mask, echo::Real(1.0));
                    auto h_zsl = lg.host_z_s();
                    auto h_tbl = lr.host_theta_bar();
                    std::vector<echo::da::Observation> lin_obs;
                    for (int oi : {4, 9}) {
                        echo::da::Observation o{};
                        o.x_m = static_cast<echo::Real>((oi + 0.5) * lcfg.dx);
                        o.y_m = static_cast<echo::Real>((7 + 0.5) * lcfg.dy);
                        o.z_m = h_zsl(4, lcfg.ng + 7, lcfg.ng + oi);
                        o.value = h_tbl(4, lcfg.ng + 7, lcfg.ng + oi) + echo::Real(3.0);
                        o.error_std = echo::Real(0.8);
                        o.land_mask = echo::Real(1.0);
                        o.type = static_cast<int>(echo::da::ObsType::Theta3D);
                        lin_obs.push_back(o);
                    }
                    echo::io::Balanced3DVarConfig cfg_l1{};
                    cfg_l1.var_outer_loops = 1; cfg_l1.varqc_huber = false; cfg_l1.cg_rel_tol = 1.0e-8;
                    echo::io::Balanced3DVarConfig cfg_l2 = cfg_l1;
                    cfg_l2.var_outer_loops = 2;
                    echo::io::Balanced3DVarStats stl1{}, stl2{};
                    echo::io::apply_balanced_3dvar_deterministic(lg, lr, lin_obs, ls1, nullptr, cfg_l1, &stl1);
                    echo::io::apply_balanced_3dvar_deterministic(lg, lr, lin_obs, ls2, nullptr, cfg_l2, &stl2);
                    auto hth1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls1.theta_p);
                    auto hth2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls2.theta_p);
                    double max_lin_diff = 0.0;
                    for (int k = 0; k < lcfg.nz; ++k)
                        for (int j = 0; j < lcfg.ny; ++j)
                            for (int i = 0; i < lcfg.nx; ++i)
                                max_lin_diff = std::max(max_lin_diff, std::abs(
                                    static_cast<double>(hth2(0, k, lcfg.ng + j, lcfg.ng + i)) -
                                    static_cast<double>(hth1(0, k, lcfg.ng + j, lcfg.ng + i))));

                    // (C2) Nonlinear GOES ABI WV62/WV69/WV73 moisture re-linearization: 2 outer loops vs 1 outer loop
                    echo::GridConfig ncfg;
                    ncfg.nx = 16; ncfg.ny = 16; ncfg.nz = 14; ncfg.n_ens = 1;
                    ncfg.dx = 12000.0; ncfg.dy = 12000.0; ncfg.z_top = 14000.0;
                    echo::Grid ng_nl(ncfg);
                    echo::ReferenceState nr_nl(ng_nl);
                    nr_nl.init_constant_N(ng_nl, 290.0, 0.01);
                    auto h_zsn = ng_nl.host_z_s();
                    auto h_dzn = ng_nl.host_dz_s();
                    auto h_tbn = nr_nl.host_theta_bar();
                    auto h_pbn = nr_nl.host_pi_bar();
                    auto h_rbn = nr_nl.host_rho_bar();

                    echo::State nl_truth(ncfg), nl_1(ncfg), nl_2(ncfg);
                    nl_truth.init_moisture_from_ref(nr_nl);
                    nl_1.init_moisture_from_ref(nr_nl);
                    nl_2.init_moisture_from_ref(nr_nl);
                    nl_truth.sfc.init_defaults(290.0f, 290.0f);
                    nl_1.sfc.init_defaults(290.0f, 290.0f);
                    nl_2.sfc.init_defaults(290.0f, 290.0f);
                    Kokkos::deep_copy(nl_truth.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(nl_1.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(nl_2.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(nl_truth.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(nl_1.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(nl_2.sfc.emiss_land, echo::Real(0.98));
                    {
                        // Strong nonlinear moist-plume truth (qv = 1.85 * qv_bg, clear-sky dBT ~ -6 K inside -8 K guard)
                        // where BT(qv) ~ -A ln(qv) has large curvature: 1 linear outer loop under-fits, while
                        // 2 outer loops re-linearize around x_1 for monotonic descent & strictly tighter fit!
                        auto hq_t = Kokkos::create_mirror_view(nl_truth.qv);
                        auto hq_b = Kokkos::create_mirror_view(nl_1.qv);
                        for (int k = 0; k < ncfg.nz; ++k) {
                            for (int j = 0; j < ncfg.ny_tot(); ++j) {
                                for (int i = 0; i < ncfg.nx_tot(); ++i) {
                                    const double zm = static_cast<double>(h_zsn(k, j, i));
                                    const double qv_bg = 0.0025 * std::exp(-zm / 3000.0) + 1.0e-5;
                                    hq_b(0, k, j, i) = static_cast<echo::Real>(qv_bg);
                                    hq_t(0, k, j, i) = static_cast<echo::Real>(1.85 * qv_bg);
                                }
                            }
                        }
                        Kokkos::deep_copy(nl_truth.qv, hq_t);
                        Kokkos::deep_copy(nl_1.qv, hq_b);
                        Kokkos::deep_copy(nl_2.qv, hq_b);
                    }

                    const double cp_rd_n = double(echo::phys::cp) / double(echo::phys::Rd);
                    auto eval_abi_bt_at = [&](const echo::State& st, int ch, int j, int i) {
                        auto hth = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                        auto hpi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                        auto hqv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto hts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t_skin);
                        const int gj = ncfg.ng + j, gi = ncfg.ng + i;
                        double Tc[echo::abi::kMaxLevels], qvc[echo::abi::kMaxLevels];
                        double qcc[echo::abi::kMaxLevels], qic[echo::abi::kMaxLevels];
                        double pfc[echo::abi::kMaxLevels], amc[echo::abi::kMaxLevels];
                        for (int k = 0; k < ncfg.nz; ++k) {
                            const double pk = static_cast<double>(h_pbn(k, gj, gi) + hpi(0, k, gj, gi));
                            Tc[k]  = static_cast<double>(h_tbn(k, gj, gi) + hth(0, k, gj, gi)) * pk;
                            qvc[k] = std::max(0.0, static_cast<double>(hqv(0, k, gj, gi)));
                            qcc[k] = 0.0; qic[k] = 0.0;
                            pfc[k] = std::pow(pk, cp_rd_n);
                            amc[k] = static_cast<double>(h_rbn(k, gj, gi)) * static_cast<double>(h_dzn(k, gj, gi));
                        }
                        return echo::abi::eval_column_bt(ch, ncfg.nz, Tc, qvc, qcc, qic, pfc, amc,
                                                         static_cast<double>(hts(0, gj, gi)), 0.98, 20.0);
                    };

                    std::vector<echo::da::Observation> nl_obs;
                    for (int j = 4; j <= 12; j += 4) {
                        for (int i = 4; i <= 12; i += 4) {
                            for (int ch = 0; ch < 3; ++ch) {
                                echo::da::Observation o{};
                                o.x_m = static_cast<echo::Real>((i + 0.5) * ncfg.dx);
                                o.y_m = static_cast<echo::Real>((j + 0.5) * ncfg.dy);
                                o.z_m = echo::Real(0.0);
                                o.value = static_cast<echo::Real>(eval_abi_bt_at(nl_truth, ch, j, i));
                                o.error_std = echo::Real(0.5);
                                o.land_mask = echo::Real(1.0);
                                o.type = static_cast<int>(echo::da::ObsType::ABI_WV62) + ch;
                                o.aux_param = echo::Real(20.0);
                                o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                                nl_obs.push_back(o);
                            }
                        }
                    }

                    echo::io::Balanced3DVarConfig cfg_nl_def{};
                    check(cfg_nl_def.var_outer_loops == 2 && cfg_nl_def.varqc_huber &&
                              std::abs(cfg_nl_def.varqc_huber_c - 2.5) < 1.0e-12 &&
                              std::abs(cfg_nl_def.var_topo_scale_m - 350.0) < 1.0e-12 &&
                              cfg_nl_def.var_coast_block,
                          "W5.4/W5.5 (17C-0): Balanced3DVarConfig defaults match v5.4.1 spec (outer=2, huber=true, c=2.5, topo=350m, coast=true)");

                    echo::io::Balanced3DVarConfig cfg_nl1{};
                    cfg_nl1.syn_horiz_loc_m   = 60000.0;
                    cfg_nl1.syn_vert_loc_m    = 3500.0;
                    cfg_nl1.bg_sigma_theta_k  = 0.4;
                    cfg_nl1.bg_sigma_qv       = 0.0025;
                    cfg_nl1.abi_r_inflate_max = 1.0;
                    cfg_nl1.enable_varbc      = false;
                    cfg_nl1.varqc_huber       = false;
                    cfg_nl1.var_outer_loops   = 1;
                    cfg_nl1.max_cg_iters      = 120;

                    echo::io::Balanced3DVarConfig cfg_nl2 = cfg_nl1;
                    cfg_nl2.var_outer_loops = 2;

                    echo::io::Balanced3DVarStats st_nl1{}, st_nl2{};
                    echo::io::apply_balanced_3dvar_deterministic(ng_nl, nr_nl, nl_obs, nl_1, nullptr, cfg_nl1, &st_nl1);
                    echo::io::apply_balanced_3dvar_deterministic(ng_nl, nr_nl, nl_obs, nl_2, nullptr, cfg_nl2, &st_nl2);

                    auto eval_nl_obs_rmse = [&](const echo::State& st) {
                        double s2 = 0.0;
                        int cnt = 0;
                        for (int j = 4; j <= 12; j += 4) {
                            for (int i = 4; i <= 12; i += 4) {
                                for (int ch = 0; ch < 3; ++ch) {
                                    const double d = eval_abi_bt_at(st, ch, j, i) - eval_abi_bt_at(nl_truth, ch, j, i);
                                    s2 += d * d; ++cnt;
                                }
                            }
                        }
                        return std::sqrt(s2 / static_cast<double>(cnt));
                    };
                    const double nl_rmse_1 = eval_nl_obs_rmse(nl_1);
                    const double nl_rmse_2 = eval_nl_obs_rmse(nl_2);

                    std::cout << std::scientific << std::setprecision(2)
                              << "  [17C] W5.5 Multi-Outer-Loop: lin_anchor_diff=" << max_lin_diff
                              << std::fixed << std::setprecision(3)
                              << " | NL ABI J: " << st_nl2.cost_initial << " -> " << st_nl2.cost_after_outer1
                              << " -> " << st_nl2.cost_final << " (mono=" << st_nl2.cost_monotone
                              << ", loops=" << st_nl2.outer_loops_run
                              << ") | NL_BT_RMSE: 1-loop=" << nl_rmse_1 << " K vs 2-loop=" << nl_rmse_2 << " K\n";
                    check(max_lin_diff < 1.0e-5 && std::abs(stl2.cost_final - stl1.cost_final) < 1.0e-5 &&
                              st_nl2.outer_loops_run == 2 && st_nl2.cost_monotone &&
                              st_nl2.cost_final < st_nl2.cost_after_outer1 &&
                              st_nl2.cost_after_outer1 < st_nl2.cost_initial &&
                              nl_rmse_2 < nl_rmse_1,
                          "W5.5 (17C): 2-outer-loop preserves exact x_b anchoring, decreases cost monotonically & beats 1-loop nonlinear fit");
                }

                // [17D] Huber VarQC Outlier Test: 6-sigma bad station smoothly down-weighted while 2.8-sigma real storm is preserved
                {
                    echo::GridConfig hcfg = cfg;
                    hcfg.nx = 20; hcfg.ny = 12; hcfg.nz = 10; hcfg.n_ens = 1;
                    hcfg.dx = 8000.0; hcfg.dy = 8000.0; hcfg.z_top = 10000.0;
                    echo::Grid hg(hcfg);
                    echo::ReferenceState hr(hg);
                    hr.init_constant_N(hg, 288.0, 0.01);

                    // Real storm anomaly (+3.96 K = 2.80 * sig_tot where sig_o=1.0 K, sig_b=1.0 K -> sig_tot=1.414 K)
                    // centered at (i=8, j=6), with an injected 6.0-sigma bad station (-8.48 K glitch) nearby at (i=11, j=6)!
                    const double sig_o_h = 1.0, sig_b_h = 1.0;
                    const double sig_tot_h = std::hypot(sig_o_h, sig_b_h);
                    const double storm_amp = 2.80 * sig_tot_h;  // +3.96 K real mesoscale storm
                    const double bad_glitch = -6.00 * sig_tot_h; // -8.48 K bad sensor glitch (6.0 sigma!)
                    const int i_storm = 8, j_storm = 6, i_bad = 12, j_bad = 6;

                    auto make_h_state = [&]() {
                        echo::State s(hcfg);
                        s.init_moisture_from_ref(hr);
                        s.sfc.init_defaults(288.0f, 288.0f);
                        Kokkos::deep_copy(s.sfc.land_mask, echo::Real(1.0));
                        return s;
                    };
                    echo::State s_huber = make_h_state();
                    echo::State s_hard  = make_h_state();
                    echo::State s_loose = make_h_state();

                    std::vector<echo::da::Observation> h_obs;
                    {
                        echo::da::Observation os{};
                        os.x_m = static_cast<echo::Real>((i_storm + 0.5) * hcfg.dx);
                        os.y_m = static_cast<echo::Real>((j_storm + 0.5) * hcfg.dy);
                        os.z_m = echo::Real(2.0);
                        os.value = static_cast<echo::Real>(288.0 + storm_amp);
                        os.error_std = static_cast<echo::Real>(sig_o_h);
                        os.land_mask = echo::Real(1.0);
                        os.type = static_cast<int>(echo::da::ObsType::T2m);
                        h_obs.push_back(os);

                        echo::da::Observation ob{};
                        ob.x_m = static_cast<echo::Real>((i_bad + 0.5) * hcfg.dx);
                        ob.y_m = static_cast<echo::Real>((j_bad + 0.5) * hcfg.dy);
                        ob.z_m = echo::Real(2.0);
                        ob.value = static_cast<echo::Real>(288.0 + bad_glitch);
                        ob.error_std = static_cast<echo::Real>(sig_o_h);
                        ob.land_mask = echo::Real(1.0);
                        ob.type = static_cast<int>(echo::da::ObsType::T2m);
                        h_obs.push_back(ob);
                    }

                    // (A) Smooth Huber VarQC (default: varqc_huber=true, c=2.5, gross=9.0, outer=2)
                    echo::io::Balanced3DVarConfig cfg_huber{};
                    cfg_huber.sfc_horiz_loc_m   = 24000.0;
                    cfg_huber.bg_sigma_t2m_k    = sig_b_h;
                    cfg_huber.var_outer_loops   = 2;
                    cfg_huber.varqc_huber       = true;
                    cfg_huber.varqc_huber_c     = 2.5;
                    cfg_huber.varqc_gross_sigma = 9.0;
                    echo::io::Balanced3DVarStats st_hub{}, st_hard{}, st_loose{};
                    echo::io::apply_balanced_3dvar_deterministic(hg, hr, h_obs, s_huber, nullptr, cfg_huber, &st_hub);

                    // (B) Strict hard-cutoff QC (varqc_huber=false, gross=2.5 -> cliff-rejects 2.8-sigma storm!)
                    echo::io::Balanced3DVarConfig cfg_hard = cfg_huber;
                    cfg_hard.varqc_huber       = false;
                    cfg_hard.varqc_gross_sigma = 2.5;
                    echo::io::apply_balanced_3dvar_deterministic(hg, hr, h_obs, s_hard, nullptr, cfg_hard, &st_hard);

                    // (C) Loose no-Huber QC (varqc_huber=false, gross=9.0 -> 6-sigma bad station gets w=1.0!)
                    echo::io::Balanced3DVarConfig cfg_loose = cfg_huber;
                    cfg_loose.varqc_huber       = false;
                    cfg_loose.varqc_gross_sigma = 9.0;
                    echo::io::apply_balanced_3dvar_deterministic(hg, hr, h_obs, s_loose, nullptr, cfg_loose, &st_loose);

                    auto eval_storm_field_rmse = [&](const echo::State& st, double& dt_storm_out, double& dt_bad_out) {
                        auto ht2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t2m);
                        dt_storm_out = static_cast<double>(ht2(0, hcfg.ng + j_storm, hcfg.ng + i_storm)) - 288.0;
                        dt_bad_out   = static_cast<double>(ht2(0, hcfg.ng + j_bad, hcfg.ng + i_bad)) - 288.0;
                        double s2 = 0.0;
                        int cnt = 0;
                        const double xs = (i_storm + 0.5) * hcfg.dx, ys = (j_storm + 0.5) * hcfg.dy;
                        for (int j = 0; j < hcfg.ny; ++j) {
                            const double y = (j + 0.5) * hcfg.dy;
                            for (int i = 0; i < hcfg.nx; ++i) {
                                const double x = (i + 0.5) * hcfg.dx;
                                const double r2 = ((x - xs) * (x - xs) + (y - ys) * (y - ys)) / (28000.0 * 28000.0);
                                const double t_true = 288.0 + storm_amp * std::exp(-0.5 * r2);
                                const double err = static_cast<double>(ht2(0, hcfg.ng + j, hcfg.ng + i)) - t_true;
                                s2 += err * err; ++cnt;
                            }
                        }
                        return std::sqrt(s2 / static_cast<double>(cnt));
                    };

                    double dts_hub = 0.0, dtb_hub = 0.0;
                    double dts_hrd = 0.0, dtb_hrd = 0.0;
                    double dts_lse = 0.0, dtb_lse = 0.0;
                    const double rmse_hub = eval_storm_field_rmse(s_huber, dts_hub, dtb_hub);
                    const double rmse_hrd = eval_storm_field_rmse(s_hard,  dts_hrd, dtb_hrd);
                    const double rmse_lse = eval_storm_field_rmse(s_loose, dts_lse, dtb_lse);

                    std::cout << std::fixed << std::setprecision(3)
                              << "  [17D] W5.5 Huber VarQC (2.8sig storm vs 6sig outlier): "
                              << "Huber(dw=" << st_hub.n_huber_downweighted << ", dT_storm=+" << dts_hub
                              << "K, dT_bad=" << dtb_hub << "K, RMSE=" << rmse_hub << "K) vs "
                              << "HardCut(used=" << st_hard.n_obs_used << ", dT_storm=" << dts_hrd
                              << "K, RMSE=" << rmse_hrd << "K) vs "
                              << "NoHuber(dT_storm=" << dts_lse << "K, dT_bad=" << dtb_lse
                              << "K, RMSE=" << rmse_lse << "K)\n";
                    check(st_hub.n_obs_used == 2 && st_hub.n_huber_downweighted >= 1 &&
                              st_hard.n_obs_used == 0 &&
                              dts_hub > 1.0 && dts_hub > dts_lse &&
                              std::abs(dtb_hub) < std::abs(dtb_lse) &&
                              rmse_hub < rmse_hrd && rmse_hub < rmse_lse,
                          "W5.5 (17D): Smooth Huber VarQC down-weights 6-sigma bad station, preserves 2.8-sigma storm & beats BOTH hard-cutoff & no-Huber QC");
                }

                // =============================================================
                // [18] ECHO DA & Boost Root-Cause Regression Guards
                // =============================================================
                // [18A] Negative-time_s Boost FGAT auto-detect + coast_block snap in eval_obs_operator
                {
                    echo::GridConfig pcfg_g = cfg;
                    pcfg_g.nx = 20; pcfg_g.ny = 10; pcfg_g.nz = 10; pcfg_g.n_ens = 1;
                    pcfg_g.dx = 2000.0; pcfg_g.dy = 2000.0; pcfg_g.z_top = 10000.0;
                    echo::Grid pg(pcfg_g);
                    echo::ReferenceState pr(pg);
                    pr.init_constant_N(pg, 285.0, 0.01);
                    echo::State ps(pcfg_g);
                    ps.init_moisture_from_ref(pr);
                    ps.sfc.init_defaults(285.0f, 285.0f);

                    // Split land/water grid: i < 10 land (T2m=270 K), i >= 10 water (T2m=285 K)
                    {
                        auto h_lm = Kokkos::create_mirror_view(ps.sfc.land_mask);
                        auto h_t2 = Kokkos::create_mirror_view(ps.sfc.t2m);
                        for (int j = 0; j < pcfg_g.ny_tot(); ++j) {
                            for (int i = 0; i < pcfg_g.nx_tot(); ++i) {
                                const bool is_land = (i < pcfg_g.ng + 10);
                                h_lm(j, i) = is_land ? echo::Real(1.0) : echo::Real(0.0);
                                h_t2(0, j, i) = is_land ? echo::Real(270.0) : echo::Real(285.0);
                            }
                        }
                        Kokkos::deep_copy(ps.sfc.land_mask, h_lm);
                        Kokkos::deep_copy(ps.sfc.t2m, h_t2);
                    }

                    // 1) Coastal snap check: land METAR on coastal water cell i=10 -> snaps to land i=9 (270 K);
                    //    coastal buoy on land cell i=9 -> snaps to water i=10 (285 K);
                    //    open-water buoy at i=15 (>4 km offshore) -> exact bilinear (285 K, 0-ULP).
                    std::vector<echo::da::Observation> coast_fgat_obs(3);
                    coast_fgat_obs[0].x_m = static_cast<echo::Real>(10.2 * pcfg_g.dx);
                    coast_fgat_obs[0].y_m = static_cast<echo::Real>(5.5 * pcfg_g.dy);
                    coast_fgat_obs[0].z_m = echo::Real(2.0);
                    coast_fgat_obs[0].type = static_cast<int>(echo::da::ObsType::T2m);
                    coast_fgat_obs[0].land_mask = echo::Real(1.0);
                    coast_fgat_obs[0].value = echo::Real(271.0);
                    coast_fgat_obs[0].error_std = echo::Real(1.0);
                    coast_fgat_obs[0].time_s = echo::Real(-3600.0);

                    coast_fgat_obs[1] = coast_fgat_obs[0];
                    coast_fgat_obs[1].x_m = static_cast<echo::Real>(9.8 * pcfg_g.dx);
                    coast_fgat_obs[1].land_mask = echo::Real(0.0);
                    coast_fgat_obs[1].value = echo::Real(285.0);
                    coast_fgat_obs[1].time_s = echo::Real(-1800.0);

                    coast_fgat_obs[2] = coast_fgat_obs[0];
                    coast_fgat_obs[2].x_m = static_cast<echo::Real>(15.5 * pcfg_g.dx);
                    coast_fgat_obs[2].land_mask = echo::Real(0.0);
                    coast_fgat_obs[2].value = echo::Real(285.0);
                    coast_fgat_obs[2].time_s = echo::Real(0.0);

                    const double leg_dur_s = 3600.0, dt_leg = 60.0;
                    double min_obs_t = 0.0;
                    for (const auto& ob : coast_fgat_obs) min_obs_t = std::min(min_obs_t, static_cast<double>(ob.time_s));
                    const bool end_rel = (min_obs_t < -0.5 * dt_leg);
                    echo::da::EnsembleObsTrajectory ftraj(coast_fgat_obs, 1);

                    // Record at t_leg = 0 (t_rec = -3600), t_leg = 1800 (t_rec = -1800), t_leg = 3600 (t_rec = 0)
                    // Simulate cooling land 270->265 K and water 285->283 K between t=0 and t=3600
                    (void)echo::da::record_obs_slot(pg, pr, ps, end_rel ? -leg_dur_s : 0.0, 0.5 * dt_leg, ftraj);
                    {
                        auto h_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps.sfc.t2m);
                        for (int j = 0; j < pcfg_g.ny_tot(); ++j)
                            for (int i = 0; i < pcfg_g.nx_tot(); ++i)
                                h_t2(0, j, i) = (i < pcfg_g.ng + 10) ? echo::Real(267.5) : echo::Real(284.0);
                        Kokkos::deep_copy(ps.sfc.t2m, h_t2);
                    }
                    (void)echo::da::record_obs_slot(pg, pr, ps, end_rel ? (1800.0 - leg_dur_s) : 1800.0, 0.5 * dt_leg, ftraj);
                    {
                        auto h_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps.sfc.t2m);
                        for (int j = 0; j < pcfg_g.ny_tot(); ++j)
                            for (int i = 0; i < pcfg_g.nx_tot(); ++i)
                                h_t2(0, j, i) = (i < pcfg_g.ng + 10) ? echo::Real(265.0) : echo::Real(283.0);
                        Kokkos::deep_copy(ps.sfc.t2m, h_t2);
                    }
                    (void)echo::da::record_obs_slot(pg, pr, ps, end_rel ? (3600.0 - leg_dur_s) : 3600.0, 0.5 * dt_leg, ftraj);

                    auto h_yb_f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ftraj.yb_vals);
                    const bool fgat_neg_ok = end_rel && (ftraj.count_recorded() == 3) &&
                        (std::abs(static_cast<double>(h_yb_f(0, 0)) - 270.0) < 1.0e-5) &&  // snapped to land at t=-3600
                        (std::abs(static_cast<double>(h_yb_f(1, 0)) - 284.0) < 1.0e-5) &&  // snapped to water at t=-1800
                        (std::abs(static_cast<double>(h_yb_f(2, 0)) - 283.0) < 1.0e-5);    // open water at t=0 (not stale 285!)
                    check(fgat_neg_ok,
                          "v5.3.3 P0-A (18A): Negative-time_s FGAT records 100% obs at exact arrival time & coast_block snaps without cross-coast leak");
                }

                // [18B] LH-IAU end_time_s decoupling (eliminates 4x storm warp when duration_s=900, end_time_s=3600)
                {
                    echo::GridConfig lhg_cfg = cfg;
                    lhg_cfg.nx = 16; lhg_cfg.ny = 8; lhg_cfg.nz = 12; lhg_cfg.n_ens = 1;
                    lhg_cfg.dx = 4000.0; lhg_cfg.dy = 4000.0; lhg_cfg.z_top = 12000.0;
                    echo::Grid lhg(lhg_cfg);
                    echo::ReferenceState lhr(lhg);
                    lhr.init_constant_N(lhg, 290.0, 0.01);

                    const std::string lh_s_nc = "/tmp/echo_v533_lh_start.nc";
                    const std::string lh_e_nc = "/tmp/echo_v533_lh_end.nc";
                    auto write_single_cell_rad = [&](const std::string& pth, int ic_cell) {
                        int ncid = -1;
                        nc_create(pth.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid);
                        int dz_id, dy_id, dx_id;
                        nc_def_dim(ncid, "z", lhg_cfg.nz, &dz_id);
                        nc_def_dim(ncid, "y", lhg_cfg.ny, &dy_id);
                        nc_def_dim(ncid, "x", lhg_cfg.nx, &dx_id);
                        int vz, vla, vlo, vdbz;
                        int d2[2] = {dy_id, dx_id}, d3[3] = {dz_id, dy_id, dx_id};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_id, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_enddef(ncid);
                        auto h_zs = lhg.host_z_s();
                        auto h_la = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lhg.lat);
                        auto h_lo = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lhg.lon);
                        std::vector<float> zv(lhg_cfg.nz), lav(lhg_cfg.ny * lhg_cfg.nx), lov(lhg_cfg.ny * lhg_cfg.nx);
                        std::vector<float> dbz(static_cast<size_t>(lhg_cfg.nz) * lhg_cfg.ny * lhg_cfg.nx, -99.0f);
                        for (int k = 0; k < lhg_cfg.nz; ++k) zv[k] = static_cast<float>(h_zs(k, lhg_cfg.ng, lhg_cfg.ng));
                        for (int j = 0; j < lhg_cfg.ny; ++j)
                            for (int i = 0; i < lhg_cfg.nx; ++i) {
                                lav[j * lhg_cfg.nx + i] = static_cast<float>(h_la(lhg_cfg.ng + j, lhg_cfg.ng + i));
                                lov[j * lhg_cfg.nx + i] = static_cast<float>(h_lo(lhg_cfg.ng + j, lhg_cfg.ng + i));
                            }
                        for (int k = 2; k <= 7; ++k) {
                            dbz[(static_cast<size_t>(k) * lhg_cfg.ny + 4) * lhg_cfg.nx + ic_cell] = 48.0f;
                        }
                        nc_put_var_float(ncid, vz, zv.data());
                        nc_put_var_float(ncid, vla, lav.data());
                        nc_put_var_float(ncid, vlo, lov.data());
                        nc_put_var_float(ncid, vdbz, dbz.data());
                        nc_close(ncid);
                    };
                    write_single_cell_rad(lh_s_nc, 4);
                    write_single_cell_rad(lh_e_nc, 12);

                    echo::State lhs_3600(lhg_cfg), lhs_def(lhg_cfg);
                    lhs_3600.init_moisture_from_ref(lhr);
                    lhs_def.init_moisture_from_ref(lhr);

                    echo::io::LatentHeatingIAUConfig lhc_3600{}, lhc_def{};
                    lhc_3600.duration_s = 900.0;
                    lhc_3600.end_time_s = 3600.0;  // 1-hour radar end snapshot -> frac_t in [0, 0.25]
                    lhc_def.duration_s  = 900.0;   // Default end_time_s = -1 -> frac_t == tau in [0, 1]

                    echo::io::RadarLatentHeatingIAU iau_3600, iau_def;
                    const bool init_ok = iau_3600.init(lh_s_nc, lhg, lhc_3600) &&
                                         iau_3600.set_end_reflectivity(lh_e_nc, lhg) &&
                                         iau_def.init(lh_s_nc, lhg, lhc_def) &&
                                         iau_def.set_end_reflectivity(lh_e_nc, lhg);
                    for (int s = 0; s < 15; ++s) {
                        (void)iau_3600.apply_step(s * 60.0, 60.0, lhg, lhr, lhs_3600);
                        (void)iau_def.apply_step(s * 60.0, 60.0, lhg, lhr, lhs_def);
                    }
                    auto h_th_3600 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lhs_3600.theta_p);
                    auto h_th_def  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lhs_def.theta_p);
                    const int gj4 = lhg_cfg.ng + 4;
                    const double dth_start_3600 = static_cast<double>(h_th_3600(0, 4, gj4, lhg_cfg.ng + 4));
                    const double dth_end_3600   = static_cast<double>(h_th_3600(0, 4, gj4, lhg_cfg.ng + 12));
                    const double dth_end_def    = static_cast<double>(h_th_def(0, 4, gj4, lhg_cfg.ng + 12));
                    std::remove(lh_s_nc.c_str());
                    std::remove(lh_e_nc.c_str());
                    // dBZ-space blend: with end_time_s=3600 (frac_t<=0.25), end-cell blended dBZ
                    // stays below heating threshold (<15 dBZ) while start cell heats cleanly (zero double-footprint).
                    check(init_ok && dth_start_3600 > 0.05 && dth_end_3600 < 1.0e-6 && dth_end_def > 0.05,
                          "v5.4.0 P2-DA5 (18B): dBZ-space LH-IAU blend eliminates moving-storm double-footprint at end_time_s=3600");
                }

                // [18C] GPS-RO sponge cap, VarBC pre-QC subtraction, WV c_tskin=0 & updated defaults
                {
                    echo::io::VarBCState vbc_def{};
                    echo::io::Balanced3DVarConfig vcfg_def{};
                    const bool cfg_v533_ok =
                        std::abs(vbc_def.bg_std[0][0] - 1.0) < 1.0e-12 &&
                        std::abs(vbc_def.bg_std[3][0] - 1.0) < 1.0e-12 &&
                        std::abs(vcfg_def.abi_corr_radius_m - 120000.0) < 1.0e-6 &&
                        std::abs(vcfg_def.abi_r_inflate_max - 12.0) < 1.0e-12 &&
                        vcfg_def.max_cg_iters == 80;
                    check(cfg_v533_ok,
                          "v5.3.4 P1-D4 (18C-0): VarBC bg_std=1.0 K, abi_corr_radius=120 km, r_inflate_max=12.0, max_cg_iters=80");

                    echo::GridConfig scfg_v = cfg;
                    scfg_v.nx = 12; scfg_v.ny = 12; scfg_v.nz = 24; scfg_v.n_ens = 1;
                    scfg_v.dx = 10000.0; scfg_v.dy = 10000.0; scfg_v.z_top = 32000.0;
                    echo::Grid sg(scfg_v);
                    echo::ReferenceState sr(sg);
                    sr.init_constant_N(sg, 288.0, 0.01);
                    echo::State ss(scfg_v);
                    ss.init_moisture_from_ref(sr);
                    ss.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(ss.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(ss.sfc.emiss_land, echo::Real(0.98));

                    // Build column to compute exact clear-sky ABI B08/B10 BT & GPS-RO bending angles at 18 km and 26 km
                    auto h_zs = sg.host_z_s();
                    auto h_dz = sg.host_dz_s();
                    auto h_tb = sr.host_theta_bar();
                    auto h_pb = sr.host_pi_bar();
                    auto h_rb = sr.host_rho_bar();
                    const int j0 = 6, i0 = 6, gj = scfg_v.ng + j0, gi = scfg_v.ng + i0;
                    const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                    std::vector<double> Tc(scfg_v.nz), qvc(scfg_v.nz), qcc(scfg_v.nz, 0.0), qic(scfg_v.nz, 0.0);
                    std::vector<double> pfc(scfg_v.nz), amc(scfg_v.nz), Pc(scfg_v.nz), zc(scfg_v.nz);
                    for (int k = 0; k < scfg_v.nz; ++k) {
                        const double pk = static_cast<double>(h_pb(k, gj, gi));
                        Tc[k]  = static_cast<double>(h_tb(k, gj, gi)) * pk;
                        qvc[k] = 0.002 * std::exp(-static_cast<double>(h_zs(k, gj, gi)) / 3000.0) + 1.0e-5;
                        pfc[k] = std::pow(pk, cp_rd);
                        Pc[k]  = double(echo::phys::p0) * pfc[k];
                        amc[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                        zc[k]  = static_cast<double>(h_zs(k, gj, gi));
                    }
                    {
                        auto h_qv = Kokkos::create_mirror_view(ss.qv);
                        for (int k = 0; k < scfg_v.nz; ++k)
                            for (int jj = 0; jj < scfg_v.ny_tot(); ++jj)
                                for (int ii = 0; ii < scfg_v.nx_tot(); ++ii)
                                    h_qv(0, k, jj, ii) = static_cast<echo::Real>(qvc[k]);
                        Kokkos::deep_copy(ss.qv, h_qv);
                    }

                    // (i) GPS-RO sponge cap check: 18 km accepted, 26 km (> z_sponge_cap=24 km) rejected!
                    const double a18 = echo::sat::GPSROOperator::impact_height_to_param(18000.0);
                    const double a26 = echo::sat::GPSROOperator::impact_height_to_param(26000.0);
                    const double al18 = echo::sat::GPSROOperator::eval_bending_angle(scfg_v.nz, Tc.data(), qvc.data(), Pc.data(), zc.data(), a18);
                    const double al26 = echo::sat::GPSROOperator::eval_bending_angle(scfg_v.nz, Tc.data(), qvc.data(), Pc.data(), zc.data(), a26);
                    std::vector<echo::da::Observation> ro_obs(2);
                    for (int r = 0; r < 2; ++r) {
                        ro_obs[r].x_m = static_cast<echo::Real>((i0 + 0.5) * scfg_v.dx);
                        ro_obs[r].y_m = static_cast<echo::Real>((j0 + 0.5) * scfg_v.dy);
                        ro_obs[r].z_m = echo::Real(r == 0 ? 18000.0 : 26000.0);
                        ro_obs[r].value = static_cast<echo::Real>(r == 0 ? (al18 * 1.02) : (al26 * 1.02));
                        ro_obs[r].error_std = static_cast<echo::Real>(1.0e-5);
                        ro_obs[r].type = static_cast<int>(echo::da::ObsType::GPSRO);
                        ro_obs[r].source_class = static_cast<int>(echo::da::ObsSourceClass::GpsRO);
                    }
                    echo::State ss_ro(scfg_v);
                    ss_ro.init_moisture_from_ref(sr);
                    Kokkos::deep_copy(ss_ro.qv, ss.qv);
                    ss_ro.sfc.init_defaults(288.0f, 288.0f);
                    echo::io::Balanced3DVarConfig cfg_ro{};
                    cfg_ro.enable_amv_meso_qc = false;
                    cfg_ro.project_helmholtz = false;
                    echo::io::Balanced3DVarStats st_ro{};
                    (void)echo::io::apply_balanced_3dvar_deterministic(sg, sr, ro_obs, ss_ro, nullptr, cfg_ro, &st_ro);
                    check(st_ro.n_gpsro_used == 1 && st_ro.n_obs_rejected == 1,
                          "v5.3.3 P0-B (18C-1): GPS-RO caps at z_sponge_cap=24 km (18 km accepted, 26 km rejected)");

                    // (ii) ABI VarBC pre-QC subtraction & WV c_tskin == 0 over dry land
                    const double bt_b08 = echo::abi::eval_column_bt(0, scfg_v.nz, Tc.data(), qvc.data(), qcc.data(), qic.data(), pfc.data(), amc.data(), 288.0, 0.98, 25.0);
                    const double bt_b10 = echo::abi::eval_column_bt(2, scfg_v.nz, Tc.data(), qvc.data(), qcc.data(), qic.data(), pfc.data(), amc.data(), 288.0, 0.98, 25.0);
                    echo::da::Observation ob_b08{};
                    ob_b08.x_m = static_cast<echo::Real>((i0 + 0.5) * scfg_v.dx);
                    ob_b08.y_m = static_cast<echo::Real>((j0 + 0.5) * scfg_v.dy);
                    ob_b08.value = static_cast<echo::Real>(bt_b08 - 10.0);  // Raw d = -10 K (< -8 K!) but bias_bg = -10 K -> d_bc = 0 K!
                    ob_b08.error_std = echo::Real(1.0);
                    ob_b08.aux_param = echo::Real(25.0);
                    ob_b08.land_mask = echo::Real(1.0);
                    ob_b08.type = static_cast<int>(echo::da::ObsType::ABI_WV62);
                    ob_b08.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);

                    echo::io::VarBCState vbc_pre{};
                    vbc_pre.beta[0][0] = -10.0;
                    echo::io::Balanced3DVarConfig cfg_abi_pre{};
                    cfg_abi_pre.enable_amv_meso_qc = false;
                    cfg_abi_pre.project_helmholtz = false;
                    cfg_abi_pre.enable_varbc = true;
                    echo::io::Balanced3DVarStats st_pre{};
                    echo::State ss_pre(scfg_v);
                    ss_pre.init_moisture_from_ref(sr);
                    Kokkos::deep_copy(ss_pre.qv, ss.qv);
                    ss_pre.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(ss_pre.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(ss_pre.sfc.emiss_land, echo::Real(0.98));
                    (void)echo::io::apply_balanced_3dvar_deterministic(
                        sg, sr, {ob_b08}, ss_pre, nullptr, cfg_abi_pre, &st_pre, nullptr, nullptr, nullptr, nullptr, &vbc_pre);

                    // B10 (+4 K) over dry land with VarBC OFF -> must update atmosphere without touching sfc T_skin via c_tskin!
                    echo::da::Observation ob_b10 = ob_b08;
                    ob_b10.type  = static_cast<int>(echo::da::ObsType::ABI_WV73);
                    ob_b10.value = static_cast<echo::Real>(bt_b10 + 4.0);
                    echo::io::Balanced3DVarConfig cfg_wv_ts = cfg_abi_pre;
                    cfg_wv_ts.enable_varbc = false;
                    cfg_wv_ts.var_outer_loops = 2;
                    echo::io::Balanced3DVarStats st_wv{};
                    echo::State ss_wv(scfg_v);
                    ss_wv.init_moisture_from_ref(sr);
                    Kokkos::deep_copy(ss_wv.qv, ss.qv);
                    ss_wv.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(ss_wv.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(ss_wv.sfc.emiss_land, echo::Real(0.98));
                    (void)echo::io::apply_balanced_3dvar_deterministic(
                        sg, sr, {ob_b10}, ss_wv, nullptr, cfg_wv_ts, &st_wv);
                    auto h_th_wv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss_wv.theta_p);
                    auto h_t2_wv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss_wv.sfc.t2m);
                    double max_dth_wv = 0.0;
                    for (int k = 0; k < scfg_v.nz; ++k) max_dth_wv = std::max(max_dth_wv, std::abs(static_cast<double>(h_th_wv(0, k, gj, gi))));
                    const double s_t0_wv = static_cast<double>(h_pb(0, gj, gi)) * static_cast<double>(h_th_wv(0, 0, gj, gi));
                    const double dt2_wv  = static_cast<double>(h_t2_wv(0, gj, gi)) - 288.0;
                    // With c_tskin == 0, sfc block increment t_t == 0, so dt2 equals synoptic s_t0_wv (within FP32 ULP at 288 K)
                    check(st_pre.n_abi_used == 1 && st_pre.n_obs_rejected == 0 &&
                              st_wv.n_abi_used == 1 && max_dth_wv > 1.0e-3 &&
                              std::abs(dt2_wv - s_t0_wv) < 5.0e-5,
                          "v5.3.3 P0-C (18C-2): ABI subtracts VarBC bias_bg before -8 K QC & zeros c_tskin on WV channels (ch < 3)");
                }

                // [18D] Shallow-snow (1 < swe <= 5 mm) CaLDAS & 3D-Var t_snow0/1 alignment
                {
                    echo::GridConfig sncfg = cfg;
                    sncfg.nx = 8; sncfg.ny = 8; sncfg.nz = 8; sncfg.n_ens = 1;
                    sncfg.dx = 4000.0; sncfg.dy = 4000.0; sncfg.z_top = 8000.0;
                    echo::Grid sng(sncfg);
                    echo::ReferenceState snr(sng);
                    snr.init_constant_N(sng, 268.0, 0.01);
                    echo::State sns(sncfg);
                    sns.init_moisture_from_ref(snr);
                    sns.sfc.init_defaults(268.0f, 268.0f);
                    Kokkos::deep_copy(sns.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(sns.sfc.snow_swe,  echo::Real(2.5));  // Shallow snow in (1, 5] mm!
                    Kokkos::deep_copy(sns.sfc.t_snow0,   echo::Real(265.0));
                    Kokkos::deep_copy(sns.sfc.t_snow1,   echo::Real(267.0));

                    echo::View3D<echo::Real> d_t2("v533.sn_dt2", 1, sncfg.ny, sncfg.nx);
                    echo::View3D<echo::Real> d_q2("v533.sn_dq2", 1, sncfg.ny, sncfg.nx);
                    Kokkos::deep_copy(d_t2, echo::Real(2.0));
                    Kokkos::deep_copy(d_q2, echo::Real(0.0));
                    (void)echo::io::apply_caldas_soil_moisture_feedback(sng, snr, d_t2, d_q2, sns);

                    auto h_sn0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sns.sfc.t_snow0);
                    auto h_sn1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sns.sfc.t_snow1);
                    const int gjs = sncfg.ng + 4, gis = sncfg.ng + 4;
                    const double sn0_cal = static_cast<double>(h_sn0(0, gjs, gis));
                    const double sn1_cal = static_cast<double>(h_sn1(0, gjs, gis));
                    // 0.95 * (2.0) = +1.9 K -> t_snow0 = 266.9 K, t_snow1 = 267.95 K
                    check(std::abs(sn0_cal - 266.9) < 1.0e-4 && std::abs(sn1_cal - 267.95) < 1.0e-4,
                          "v5.3.3 P1-1 (18D): Shallow snow (swe=2.5 mm > 1.0 mm) receives CaLDAS t_snow0/1 DA updates");
                }

                // [18E] RadarSpin damps spurious high-anvil unrimed qi (T < 253.15 K) in weak-echo
                //       MRMS columns when GOES IR confirms warm clear sky (bt >= T_skin - 10 K), while preserving
                //       unrimed cirrus when GOES IR confirms cold cloud (bt < T_skin - 10 K)
                {
                    const std::string orphan_nc = "/tmp/echo_p3_test_orphan_anvil.nc";
                    echo::GridConfig acfg = cfg;
                    acfg.nx = 8; acfg.ny = 6; acfg.nz = 14; acfg.n_ens = 1;
                    acfg.dx = 4000.0; acfg.dy = 4000.0; acfg.z_top = 14000.0; acfg.dz_stretch = 1.0;
                    echo::Grid ag(acfg);
                    echo::ReferenceState ar(ag);
                    ar.init_constant_N(ag, 290.0, 0.01);
                    echo::State as(acfg);
                    as.init_moisture_from_ref(ar);
                    as.sfc.init_defaults(290.0f, 290.0f);
                    Kokkos::deep_copy(as.sfc.t_skin, echo::Real(290.0));

                    const int k_hi = 10; // z ~ 10.5 km, T < 240 K (< 253.15 K)
                    {
                        auto h_qi = Kokkos::create_mirror_view(as.qi);
                        auto h_ni = Kokkos::create_mirror_view(as.ni);
                        for (int j = 0; j < acfg.ny_tot(); ++j) {
                            for (int i = 0; i < acfg.nx_tot(); ++i) {
                                h_qi(0, k_hi, j, i) = echo::StorageReal(2.0e-3f); // Unrimed (qir=0), dbz_mod > 15 dBZ
                                h_ni(0, k_hi, j, i) = echo::StorageReal(2.0e4f);
                            }
                        }
                        Kokkos::deep_copy(as.qi, h_qi);
                        Kokkos::deep_copy(as.ni, h_ni);
                    }

                    // Write MRMS grid with weak sub-threshold echo (-5 dBZ: > -50 so col_mrms_echo=1, < min_dbz=5 so weak-echo branch)
                    // West half (i < 4): warm clear GOES IR (288 K >= 280 K); East half (i >= 4): cold cirrus GOES IR (225 K < 280 K)
                    {
                        const int nzr = 14, nyr = 6, nxr = 8;
                        int ncid = -1, dz_id = -1, dy_id = -1, dx_id = -1;
                        nc_create(orphan_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", nzr, &dz_id);
                        nc_def_dim(ncid, "y", nyr, &dy_id);
                        nc_def_dim(ncid, "x", nxr, &dx_id);
                        int d2[2] = {dy_id, dx_id};
                        int d3[3] = {dz_id, dy_id, dx_id};
                        int vz = -1, vlat = -1, vlon = -1, vdbz = -1, vgoes = -1;
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_id, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vgoes);
                        nc_enddef(ncid);

                        std::vector<float> z_v(nzr);
                        for (int k = 0; k < nzr; ++k) z_v[static_cast<size_t>(k)] = static_cast<float>((k + 0.5) * 1000.0);
                        nc_put_var_float(ncid, vz, z_v.data());

                        std::vector<float> lat_v(nyr * nxr), lon_v(nyr * nxr), goes_v(nyr * nxr);
                        for (int j = 0; j < nyr; ++j) {
                            const double yc = (j + 0.5 - 0.5 * acfg.ny) * acfg.dy;
                            for (int i = 0; i < nxr; ++i) {
                                const double xc = (i + 0.5 - 0.5 * acfg.nx) * acfg.dx;
                                double la = 0.0, lo = 0.0, mf = 1.0, cf_p = 0.0;
                                ag.proj.xy_to_latlon(xc, yc, la, lo, mf, cf_p);
                                lat_v[static_cast<size_t>(j * nxr + i)]  = static_cast<float>(la);
                                lon_v[static_cast<size_t>(j * nxr + i)]  = static_cast<float>(lo);
                                goes_v[static_cast<size_t>(j * nxr + i)] = (i < nxr / 2) ? 288.0f : 225.0f;
                            }
                        }
                        nc_put_var_float(ncid, vlat, lat_v.data());
                        nc_put_var_float(ncid, vlon, lon_v.data());
                        nc_put_var_float(ncid, vgoes, goes_v.data());

                        std::vector<float> dbz_v(static_cast<size_t>(nzr * nyr * nxr), -5.0f);
                        nc_put_var_float(ncid, vdbz, dbz_v.data());
                        nc_close(ncid);
                    }

                    echo::io::FusedRadarConfig rcfg_o{};
                    rcfg_o.min_dbz = 5.0;
                    rcfg_o.nudge_weight = 0.5;
                    const bool ok_o = echo::io::apply_fused_radar_nudging(orphan_nc, ag, ar, rcfg_o, as);
                    std::remove(orphan_nc.c_str());

                    auto h_qi_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, as.qi);
                    const float qi_orig = static_cast<float>(echo::StorageReal(2.0e-3f));
                    const float qi_west_warm = static_cast<float>(h_qi_o(0, k_hi, acfg.ng + 2, acfg.ng + 1));
                    const float qi_east_cold = static_cast<float>(h_qi_o(0, k_hi, acfg.ng + 2, acfg.ng + 6));
                    check(ok_o && qi_west_warm < 0.60f * qi_orig && std::abs(qi_east_cold - qi_orig) < 1.0e-6f,
                          "v5.3.6 G-DA2 (18E): RadarSpin damps orphan high-anvil qi under warm clear GOES IR while preserving cold cirrus");
                }

                // [18F] Cold-Start Stratiform (15..25 dBZ) Shield Maintenance & High-CAPE Non-Detonation:
                //       (1) RadarSpin (w_nudge=0.85) floors aloft (z >= 1500 m) 20 dBZ stratiform qv to >= 0.86*qsat_eff (0 PBL touch)
                //       (2) 60-min LH-IAU gently maintains cold (< 0 C) 20 dBZ stratiform shield (0 < dth <= 0.25 K, dry-slot qv recovery)
                //           while guaranteeing exact 0.0 K warming in warm (> 0 C) high-CAPE air and at w >= 1.0 m/s!
                {
                    const std::string strat_nc = "/tmp/echo_p3_test_strat_shield.nc";
                    echo::GridConfig scfg_s = cfg;
                    scfg_s.nx = 8; scfg_s.ny = 6; scfg_s.nz = 14; scfg_s.n_ens = 1;
                    scfg_s.dx = 4000.0; scfg_s.dy = 4000.0; scfg_s.z_top = 14000.0; scfg_s.dz_stretch = 1.0;
                    echo::Grid sg_s(scfg_s);
                    echo::ReferenceState sr_s(sg_s);
                    sr_s.init_constant_N(sg_s, 278.0, 0.01); // 0 C level near ~1.8 km -> k=0 (500 m) > 0 C, k=4 (4500 m) < 0 C

                    auto qsat_eff_s = [](double T_k, double p_pa) {
                        const double tc = T_k - 273.15;
                        const double es_l = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
                        double es_eff = es_l;
                        if (T_k < 273.15) {
                            const double es_i = 611.2 * std::exp(21.875 * tc / std::max(30.0, T_k - 7.66));
                            const double fi = std::min(1.0, (273.15 - T_k) / 20.0);
                            es_eff = (1.0 - fi) * es_l + fi * es_i;
                        }
                        return double(echo::phys::eps_v) * es_eff / std::max(100.0, p_pa - es_eff);
                    };

                    echo::State ss_spin(scfg_s), ss_lh(scfg_s);
                    auto h_tb_s = sr_s.host_theta_bar();
                    auto h_pb_s = sr_s.host_pi_bar();
                    {
                        auto h_qv1 = Kokkos::create_mirror_view(ss_spin.qv);
                        auto h_qv2 = Kokkos::create_mirror_view(ss_lh.qv);
                        auto h_th2 = Kokkos::create_mirror_view(ss_lh.theta_p);
                        auto h_w2  = Kokkos::create_mirror_view(ss_lh.w);
                        Kokkos::deep_copy(h_th2, echo::Real(0.0));
                        Kokkos::deep_copy(h_w2,  echo::Real(0.0));
                        for (int k = 0; k < scfg_s.nz; ++k) {
                            for (int j = 0; j < scfg_s.ny_tot(); ++j) {
                                for (int i = 0; i < scfg_s.nx_tot(); ++i) {
                                    const int ii = i - scfg_s.ng;
                                    // Column ii=4: warm high-CAPE column (+38 K -> T > 278 K > 0 C even at k=4, 4.5 km!)
                                    const double th_add = (ii == 4) ? 38.0 : 0.0;
                                    h_th2(0, k, j, i) = static_cast<echo::Real>(th_add);
                                    const double pk  = static_cast<double>(h_pb_s(k, j, i));
                                    const double Tk1 = static_cast<double>(h_tb_s(k, j, i)) * pk;
                                    const double Tk2 = (static_cast<double>(h_tb_s(k, j, i)) + th_add) * pk;
                                    const double ppa = double(echo::phys::p0) * std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                                    h_qv1(0, k, j, i) = static_cast<echo::Real>(0.55 * qsat_eff_s(Tk1, ppa)); // Dry-slot 55% RH!
                                    h_qv2(0, k, j, i) = static_cast<echo::Real>(0.55 * qsat_eff_s(Tk2, ppa));
                                }
                            }
                        }
                        // Column ii=6: active updraft w = 1.2 m/s >= 1.0 m/s -> stratiform maintenance must shut off!
                        for (int k = 0; k <= scfg_s.nz; ++k)
                            for (int j = 0; j < scfg_s.ny_tot(); ++j)
                                h_w2(0, k, j, scfg_s.ng + 6) = echo::Real(1.2);
                        Kokkos::deep_copy(ss_spin.qv, h_qv1);
                        Kokkos::deep_copy(ss_lh.qv,   h_qv2);
                        Kokkos::deep_copy(ss_lh.theta_p, h_th2);
                        Kokkos::deep_copy(ss_lh.w,    h_w2);
                    }

                    // Write uniform 20 dBZ stratiform shield across all levels
                    {
                        const int nzr = 14, nyr = 6, nxr = 8;
                        int ncid = -1, dz_id = -1, dy_id = -1, dx_id = -1;
                        nc_create(strat_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", nzr, &dz_id);
                        nc_def_dim(ncid, "y", nyr, &dy_id);
                        nc_def_dim(ncid, "x", nxr, &dx_id);
                        int d2[2] = {dy_id, dx_id};
                        int d3[3] = {dz_id, dy_id, dx_id};
                        int vz = -1, vlat = -1, vlon = -1, vdbz = -1;
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_id, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_enddef(ncid);

                        std::vector<float> z_v(nzr);
                        for (int k = 0; k < nzr; ++k) z_v[static_cast<size_t>(k)] = static_cast<float>((k + 0.5) * 1000.0);
                        nc_put_var_float(ncid, vz, z_v.data());

                        std::vector<float> lat_v(nyr * nxr), lon_v(nyr * nxr);
                        for (int j = 0; j < nyr; ++j) {
                            const double yc = (j + 0.5 - 0.5 * scfg_s.ny) * scfg_s.dy;
                            for (int i = 0; i < nxr; ++i) {
                                const double xc = (i + 0.5 - 0.5 * scfg_s.nx) * scfg_s.dx;
                                double la = 0.0, lo = 0.0, mf = 1.0, cf_p = 0.0;
                                sg_s.proj.xy_to_latlon(xc, yc, la, lo, mf, cf_p);
                                lat_v[static_cast<size_t>(j * nxr + i)] = static_cast<float>(la);
                                lon_v[static_cast<size_t>(j * nxr + i)] = static_cast<float>(lo);
                            }
                        }
                        nc_put_var_float(ncid, vlat, lat_v.data());
                        nc_put_var_float(ncid, vlon, lon_v.data());

                        std::vector<float> dbz_v(static_cast<size_t>(nzr * nyr * nxr), 20.0f);
                        nc_put_var_float(ncid, vdbz, dbz_v.data());
                        nc_close(ncid);
                    }

                    echo::io::FusedRadarConfig rcfg_s{};
                    rcfg_s.nudge_weight = 0.85; // Cold-start spin-up >= 0.60
                    const bool ok_sp = echo::io::apply_fused_radar_nudging(strat_nc, sg_s, sr_s, rcfg_s, ss_spin);

                    echo::io::RadarLatentHeatingIAU lh_s;
                    echo::io::LatentHeatingIAUConfig lcfg_s{};
                    lcfg_s.duration_s = 3600.0; // Full 60-min moving-storm duty cycle!
                    const bool ok_lh = lh_s.init(strat_nc, sg_s, lcfg_s) && lh_s.is_active();
                    for (int step = 0; step < 60; ++step) {
                        (void)lh_s.apply_step(step * 60.0, 60.0, sg_s, sr_s, ss_lh);
                    }
                    std::remove(strat_nc.c_str());

                    auto h_qv_sp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss_spin.qv);
                    auto h_th_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss_lh.theta_p);
                    auto h_qv_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ss_lh.qv);
                    const int gjs = scfg_s.ng + 2;
                    const int gi_cold = scfg_s.ng + 2, gi_cape = scfg_s.ng + 4, gi_wup = scfg_s.ng + 6;
                    const int k_pbl_s = 0;  // 500 m (< 1500 m)
                    const int k_up_s  = 4;  // 4500 m (>= 1500 m)

                    const double pk0  = static_cast<double>(h_pb_s(k_pbl_s, gjs, gi_cold));
                    const double ppa0 = double(echo::phys::p0) * std::pow(pk0, double(echo::phys::cp) / double(echo::phys::Rd));
                    const double qs0  = qsat_eff_s(static_cast<double>(h_tb_s(k_pbl_s, gjs, gi_cold)) * pk0, ppa0);
                    const double rh_spin_pbl = static_cast<double>(h_qv_sp(0, k_pbl_s, gjs, gi_cold)) / qs0;

                    const double pk4  = static_cast<double>(h_pb_s(k_up_s, gjs, gi_cold));
                    const double ppa4 = double(echo::phys::p0) * std::pow(pk4, double(echo::phys::cp) / double(echo::phys::Rd));
                    const double qs4  = qsat_eff_s(static_cast<double>(h_tb_s(k_up_s, gjs, gi_cold)) * pk4, ppa4);
                    const double rh_spin_up = static_cast<double>(h_qv_sp(0, k_up_s, gjs, gi_cold)) / qs4;

                    const double dth_lh_pbl  = static_cast<double>(h_th_lh(0, k_pbl_s, gjs, gi_cold));
                    const double dth_lh_cold = static_cast<double>(h_th_lh(0, k_up_s, gjs, gi_cold));
                    const double dth_lh_cape = static_cast<double>(h_th_lh(0, k_up_s, gjs, gi_cape)) - 38.0;
                    const double dth_lh_wup  = static_cast<double>(h_th_lh(0, k_up_s, gjs, gi_wup));
                    const double qs4_lh      = qsat_eff_s((static_cast<double>(h_tb_s(k_up_s, gjs, gi_cold)) + dth_lh_cold) * pk4, ppa4);
                    const double rh_lh_cold  = static_cast<double>(h_qv_lh(0, k_up_s, gjs, gi_cold)) / qs4_lh;

                    check(ok_sp && ok_lh &&
                              std::abs(rh_spin_pbl - 0.55) < 1.0e-3 && rh_spin_up > 0.855 &&
                              dth_lh_pbl == 0.0 && dth_lh_cold > 0.03 && dth_lh_cold <= 0.25 + 1.0e-5 &&
                              dth_lh_cape == 0.0 && dth_lh_wup == 0.0 && rh_lh_cold > 0.78 && rh_lh_cold <= 0.90,
                          "v5.3.6 (18F): 15-25 dBZ stratiform shield maintenance recovers dry-slot qv & cold-shield ascent with 0.0 K high-CAPE/PBL warming");
                }
    }
}
#endif

}  // namespace echo_test_io
