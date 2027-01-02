#include "test_real_case_io_helpers.hpp"

namespace echo_test_io {

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
void run_real_case_io_multiscale_tests() {
                // (18G) Warm-Cycled RadarSpin Handoff (0.85 vs 0.55/0.48), LBCStreamer davies_width=24 on cached
                //       n_rim=4 compact LBC, and ForecastWriter 0-B permanent-VRAM full_prof WMO variables
                {
                    // (18G-1) Warm-cycled RadarSpin (w_nudge = 0.55 / 0.48 < 0.75) skips empty-cell 0.88 jump & 15-28 dBZ stratiform qv re-floor
                    const std::string warm_rad_nc = "/tmp/echo_test_v537_warm_radar.nc";
                    echo::GridConfig rcfg_w;
                    rcfg_w.nx = 6; rcfg_w.ny = 6; rcfg_w.nz = 8; rcfg_w.ng = 3; rcfg_w.n_ens = 1;
                    rcfg_w.dx = 2000.0; rcfg_w.dy = 2000.0; rcfg_w.z_top = 8000.0;
                    echo::Grid rg_w(rcfg_w);
                    echo::ReferenceState rr_w(rg_w);
                    rr_w.init_constant_N(rg_w, 286.0, 0.01);
                    auto h_tb_w = rr_w.host_theta_bar();
                    auto h_pb_w = rr_w.host_pi_bar();
                    auto qsat_w = [](double T, double p_pa) {
                        const double es_w = 610.94 * std::exp(17.625 * (T - 273.15) / std::max(30.0, T - 30.11));
                        const double es_i = 611.21 * std::exp(22.587 * (T - 273.15) / std::max(30.0, T + 0.7));
                        const double fi   = std::max(0.0, std::min(1.0, (273.15 - T) / 20.0));
                        const double es   = (1.0 - fi) * es_w + fi * es_i;
                        return 0.622 * es / std::max(100.0, p_pa - es);
                    };

                    auto make_rad_st = [&]() {
                        echo::State s(rcfg_w);
                        auto h_qv = Kokkos::create_mirror_view(s.qv);
                        for (int k = 0; k < rcfg_w.nz; ++k) {
                            for (int j = 0; j < rcfg_w.ny_tot(); ++j) {
                                for (int i = 0; i < rcfg_w.nx_tot(); ++i) {
                                    const double pk = static_cast<double>(h_pb_w(k, j, i));
                                    const double Tk = static_cast<double>(h_tb_w(k, j, i)) * pk;
                                    const double pp = double(echo::phys::p0) * std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                                    h_qv(0, k, j, i) = static_cast<echo::Real>(0.60 * qsat_w(Tk, pp));
                                }
                            }
                        }
                        Kokkos::deep_copy(s.qv, h_qv);
                        return s;
                    };

                    {
                        int ncid = -1, dz = -1, dy = -1, dx = -1, vz = -1, vlat = -1, vlon = -1, vdbz = -1;
                        nc_create(warm_rad_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", rcfg_w.nz, &dz);
                        nc_def_dim(ncid, "y", rcfg_w.ny, &dy);
                        nc_def_dim(ncid, "x", rcfg_w.nx, &dx);
                        const int d2[2] = {dy, dx};
                        const int d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_enddef(ncid);
                        std::vector<float> zv(static_cast<size_t>(rcfg_w.nz));
                        for (int k = 0; k < rcfg_w.nz; ++k) zv[static_cast<size_t>(k)] = static_cast<float>((k + 0.5) * 1000.0);
                        nc_put_var_float(ncid, vz, zv.data());
                        std::vector<float> latv(static_cast<size_t>(rcfg_w.ny * rcfg_w.nx)), lonv(static_cast<size_t>(rcfg_w.ny * rcfg_w.nx));
                        for (int j = 0; j < rcfg_w.ny; ++j) {
                            const double yc = (j + 0.5 - 0.5 * rcfg_w.ny) * rcfg_w.dy;
                            for (int i = 0; i < rcfg_w.nx; ++i) {
                                const double xc = (i + 0.5 - 0.5 * rcfg_w.nx) * rcfg_w.dx;
                                double la = 0.0, lo = 0.0, mf = 1.0, cf_p = 0.0;
                                rg_w.proj.xy_to_latlon(xc, yc, la, lo, mf, cf_p);
                                latv[static_cast<size_t>(j * rcfg_w.nx + i)] = static_cast<float>(la);
                                lonv[static_cast<size_t>(j * rcfg_w.nx + i)] = static_cast<float>(lo);
                            }
                        }
                        nc_put_var_float(ncid, vlat, latv.data());
                        nc_put_var_float(ncid, vlon, lonv.data());
                        std::vector<float> dbzv(static_cast<size_t>(rcfg_w.nz * rcfg_w.ny * rcfg_w.nx), 22.0f);
                        nc_put_var_float(ncid, vdbz, dbzv.data());
                        nc_close(ncid);
                    }

                    echo::State s_cold_r = make_rad_st(), s_warm_48 = make_rad_st();
                    echo::io::FusedRadarConfig fc_cold{}, fc_w48{};
                    fc_cold.nudge_weight = 0.85;
                    fc_w48.nudge_weight  = 0.48;
                    const bool ok_rc = echo::io::apply_fused_radar_nudging(warm_rad_nc, rg_w, rr_w, fc_cold, s_cold_r);
                    const bool ok_rw = echo::io::apply_fused_radar_nudging(warm_rad_nc, rg_w, rr_w, fc_w48,  s_warm_48);
                    std::remove(warm_rad_nc.c_str());

                    auto h_qi_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_r.qi);
                    auto h_qi_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_warm_48.qi);
                    auto h_qv_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_r.qv);
                    auto h_qv_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_warm_48.qv);
                    const int gjw = rcfg_w.ng + 3, giw = rcfg_w.ng + 3, kw = 4; // 4.5 km AGL
                    const double qi_cold = static_cast<double>(static_cast<float>(h_qi_c(0, kw, gjw, giw)));
                    const double qi_warm = static_cast<double>(static_cast<float>(h_qi_w(0, kw, gjw, giw)));
                    const double pkw     = static_cast<double>(h_pb_w(kw, gjw, giw));
                    const double ppw     = double(echo::phys::p0) * std::pow(pkw, double(echo::phys::cp) / double(echo::phys::Rd));
                    const double qsw     = qsat_w(static_cast<double>(h_tb_w(kw, gjw, giw)) * pkw, ppw);
                    const double rh_c_up = static_cast<double>(h_qv_c(0, kw, gjw, giw)) / qsw;
                    const double rh_w_up = static_cast<double>(h_qv_w(0, kw, gjw, giw)) / qsw;

                    check(ok_rc && ok_rw && qi_cold > 0.0 && qi_warm > 0.0 &&
                              qi_warm < 0.62 * qi_cold && rh_c_up > 0.855 && std::abs(rh_w_up - 0.60) < 1.0e-3,
                          "v5.3.7 (18G-1): Warm-cycled RadarSpin handoff (w=0.48) avoids empty-cell 0.88 jump & 15-28 dBZ stratiform qv re-floor");

                    // (18G-2) LBCStreamer::open(..., davies_width=24) with cached n_rim=4 compact LBC expands rim_w to ng+30=33
                    const std::string comp_lbc_nc = "/tmp/echo_test_v537_compact_lbc24.nc";
                    echo::GridConfig lcfg24;
                    lcfg24.nx = 64; lcfg24.ny = 16; lcfg24.nz = 4; lcfg24.ng = 3; lcfg24.n_ens = 1;
                    lcfg24.dx = 2000.0; lcfg24.dy = 2000.0; lcfg24.z_top = 8000.0;
                    echo::Grid lg24(lcfg24);
                    echo::ReferenceState lr24(lg24);
                    lr24.init_constant_N(lg24, 290.0, 0.01);
                    echo::State ls24(lcfg24);
                    ls24.init_moisture_from_ref(lr24);
                    ls24.sfc.init_defaults(290.0f, 290.0f);
                    {
                        int ncid = -1, dt_id = -1, dz_id = -1, dye = -1, dxe = -1, dys = -1, dxs = -1, drim = -1, vt = -1;
                        nc_create(comp_lbc_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        const char* fmt_s = "ECHO_COMPACT_LBC_V1";
                        nc_put_att_text(ncid, NC_GLOBAL, "format", std::strlen(fmt_s), fmt_s);
                        nc_def_dim(ncid, "time", 2, &dt_id);
                        nc_def_dim(ncid, "z", lcfg24.nz, &dz_id);
                        nc_def_dim(ncid, "y_e", lcfg24.ny, &dye);
                        nc_def_dim(ncid, "x_e", lcfg24.nx, &dxe);
                        nc_def_dim(ncid, "y_syn", 4, &dys);
                        nc_def_dim(ncid, "x_syn", 9, &dxs);
                        nc_def_dim(ncid, "rim", 4, &drim);
                        nc_def_var(ncid, "time_s", NC_DOUBLE, 1, &dt_id, &vt);
                        auto def_cvar = [&](const char* base, float fill_val) {
                            int vs = -1, vw = -1, ve = -1, vso = -1, vno = -1;
                            const int ds[4]  = {dt_id, dz_id, dys, dxs};
                            const int dwe[4] = {dt_id, dz_id, dye, drim};
                            const int dsn[4] = {dt_id, dz_id, drim, dxe};
                            nc_def_var(ncid, (std::string(base) + "_syn").c_str(),   NC_FLOAT, 4, ds,  &vs);
                            nc_def_var(ncid, (std::string(base) + "_west").c_str(),  NC_FLOAT, 4, dwe, &vw);
                            nc_def_var(ncid, (std::string(base) + "_east").c_str(),  NC_FLOAT, 4, dwe, &ve);
                            nc_def_var(ncid, (std::string(base) + "_south").c_str(), NC_FLOAT, 4, dsn, &vso);
                            nc_def_var(ncid, (std::string(base) + "_north").c_str(), NC_FLOAT, 4, dsn, &vno);
                            (void)fill_val;
                        };
                        def_cvar("u", 6.0f);
                        def_cvar("v", 2.0f);
                        def_cvar("theta", 295.0f);
                        def_cvar("qv", 0.005f);
                        nc_enddef(ncid);
                        const double ts[2] = {0.0, 3600.0};
                        nc_put_var_double(ncid, vt, ts);
                        auto put_all = [&](const char* base, float val) {
                            int vs = -1, vw = -1, ve = -1, vso = -1, vno = -1;
                            nc_inq_varid(ncid, (std::string(base) + "_syn").c_str(),   &vs);
                            nc_inq_varid(ncid, (std::string(base) + "_west").c_str(),  &vw);
                            nc_inq_varid(ncid, (std::string(base) + "_east").c_str(),  &ve);
                            nc_inq_varid(ncid, (std::string(base) + "_south").c_str(), &vso);
                            nc_inq_varid(ncid, (std::string(base) + "_north").c_str(), &vno);
                            std::vector<float> bs(static_cast<size_t>(2 * lcfg24.nz * 4 * 9), val);
                            std::vector<float> bwe(static_cast<size_t>(2 * lcfg24.nz * lcfg24.ny * 4), val);
                            std::vector<float> bsn(static_cast<size_t>(2 * lcfg24.nz * 4 * lcfg24.nx), val);
                            nc_put_var_float(ncid, vs, bs.data());
                            nc_put_var_float(ncid, vw, bwe.data());
                            nc_put_var_float(ncid, ve, bwe.data());
                            nc_put_var_float(ncid, vso, bsn.data());
                            nc_put_var_float(ncid, vno, bsn.data());
                        };
                        put_all("u", 6.0f);
                        put_all("v", 2.0f);
                        put_all("theta", 295.0f);
                        put_all("qv", 0.005f);
                        nc_close(ncid);
                    }
                    echo::io::LBCStreamer lbc24;
                    const bool ok_lbc24 = lbc24.open(comp_lbc_nc, lg24, /*davies_width=*/24) &&
                                          lbc24.update(1800.0, lr24, ls24);
                    lbc24.close();
                    std::remove(comp_lbc_nc.c_str());
                    const int rim_x_got = ls24.lbc.u_tgt.n_rim_x;
                    // Verify cell d=20 inside the expanded 24-cell Davies zone (beyond n_rim=4!) sits inside the full-res rim strip!
                    double th_d20 = 0.0;
                    Kokkos::parallel_reduce(
                        "test.lbc24_d20", 1,
                        KOKKOS_LAMBDA(int, double& lsum) {
                            lsum += static_cast<double>(ls24.lbc.theta_p_tgt(2, lcfg24.ng + 8, lcfg24.ng + 20));
                        }, th_d20);
                    check(ok_lbc24 && rim_x_got == lcfg24.ng + 30 && std::isfinite(th_d20),
                          "v5.3.7 (18G-2): LBCStreamer::open(..., davies_width=24) expands cached n_rim=4 compact LBC rim_w to ng+30=33 cleanly");

                    // (18G-3) ForecastWriter 0-B permanent-VRAM full_prof WMO vars (lw_down_mean, olr_mean, p_sfc_mean, mslp_mean, snow_depth_m_mean)
                    const std::string fcst_core_nc = "/tmp/echo_test_v537_fcst_core.nc";
                    const std::string fcst_full_nc = "/tmp/echo_test_v537_fcst_full.nc";
                    echo::GridConfig fcfg;
                    fcfg.nx = 8; fcfg.ny = 6; fcfg.nz = 36; fcfg.ng = 3; fcfg.n_ens = 1;
                    fcfg.dx = 2000.0; fcfg.dy = 2000.0; fcfg.z_top = 12000.0; fcfg.dz_stretch = 4.0;
                    echo::Grid fg(fcfg);
                    {
                        auto h_ht = Kokkos::create_mirror_view(fg.h_topo);
                        for (int j = 0; j < fcfg.ny_tot(); ++j) {
                            for (int i = 0; i < fcfg.nx_tot(); ++i) {
                                // East half i >= ng + 4 is a 1200 m elevated plateau; west half is 0 m sea level
                                h_ht(j, i) = (i >= fcfg.ng + 4) ? echo::Real(1200.0) : echo::Real(0.0);
                            }
                        }
                        Kokkos::deep_copy(fg.h_topo, h_ht);
                        fg.rebuild_metrics();
                    }
                    echo::ReferenceState fr(fg);
                    fr.init_constant_N(fg, 288.0, 0.01);
                    echo::State fs(fcfg);
                    fs.init_moisture_from_ref(fr);
                    fs.sfc.init_defaults(285.0f, 285.0f);
                    {
                        auto h_tb_f = fr.host_theta_bar();
                        auto h_pb_f = fr.host_pi_bar();
                        auto h_qv_f = Kokkos::create_mirror_view(fs.qv);
                        for (int k = 0; k < fcfg.nz; ++k) {
                            for (int j = 0; j < fcfg.ny_tot(); ++j) {
                                for (int i = 0; i < fcfg.nx_tot(); ++i) {
                                    const double pk = static_cast<double>(h_pb_f(k, j, i));
                                    const double tk = static_cast<double>(h_tb_f(k, j, i)) * pk;
                                    const double pp = double(echo::phys::p0) * std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                                    h_qv_f(0, k, j, i) = static_cast<echo::Real>(0.45 * qsat_w(tk, pp)); // 45% RH clear troposphere
                                }
                            }
                        }
                        Kokkos::deep_copy(fs.qv, h_qv_f);
                        auto h_lm   = Kokkos::create_mirror_view(fs.sfc.land_mask);
                        auto h_lw   = Kokkos::create_mirror_view(fs.sfc.lw_down);
                        auto h_swe  = Kokkos::create_mirror_view(fs.sfc.snow_swe);
                        auto h_rsno = Kokkos::create_mirror_view(fs.sfc.rho_snow);
                        auto h_ts   = Kokkos::create_mirror_view(fs.sfc.t_skin);
                        auto h_thp  = Kokkos::create_mirror_view(fs.theta_p);
                        auto h_qi   = Kokkos::create_mirror_view(fs.qi);
                        auto h_ni   = Kokkos::create_mirror_view(fs.ni);
                        for (int j = 0; j < fcfg.ny_tot(); ++j) {
                            for (int i = 0; i < fcfg.nx_tot(); ++i) {
                                const bool is_water = (i == fcfg.ng + 0);
                                h_lm(j, i)      = is_water ? echo::Real(0.0) : echo::Real(1.0);
                                h_lw(0, j, i)   = echo::Real(315.0);
                                h_swe(0, j, i)  = echo::Real(30.0);  // 30 kg/m^2 SWE
                                h_rsno(0, j, i) = echo::Real(200.0); // 200 kg/m^3 -> 0.150 m on land, 0.0 m on water!
                                h_ts(0, j, i)   = echo::Real(286.0);
                                // Impose strong -10 K shallow nocturnal k=0 valley skin inversion on plateau:
                                // 150 m AGL Shuell/Benjamin-Miller MSLP must stay immune to k=0 skin inversion!
                                if (i >= fcfg.ng + 4) h_thp(0, 0, j, i) = echo::Real(-10.0);
                            }
                        }
                        // Place cold high ice anvil cloud at (j = ng+2, i = ng+2) -> OLR must drop vs clear-sky (ng+2, ng+1)!
                        for (int k = 24; k < fcfg.nz; ++k) {
                            h_qi(0, k, fcfg.ng + 2, fcfg.ng + 2) = echo::StorageReal(4.0e-4f);
                            h_ni(0, k, fcfg.ng + 2, fcfg.ng + 2) = echo::StorageReal(1.5e5f);
                        }
                        Kokkos::deep_copy(fs.sfc.land_mask, h_lm);
                        Kokkos::deep_copy(fs.sfc.lw_down,   h_lw);
                        Kokkos::deep_copy(fs.sfc.snow_swe,  h_swe);
                        Kokkos::deep_copy(fs.sfc.rho_snow,  h_rsno);
                        Kokkos::deep_copy(fs.sfc.t_skin,    h_ts);
                        Kokkos::deep_copy(fs.theta_p,       h_thp);
                        Kokkos::deep_copy(fs.qi,            h_qi);
                        Kokkos::deep_copy(fs.ni,            h_ni);
                    }
                    echo::ensemble::EnsembleDiagnostics fdiag(fcfg);
                    echo::io::CaseMetadata fmeta{};
                    fmeta.valid_time_utc = "2026-12-05T03:00:00Z";

                    {
                        echo::io::ForecastWriter wc, wf;
                        echo::io::ForecastWriterOptions oc{}, of{};
                        oc.out_profile = echo::OutputProfile::Core;
                        of.out_profile = echo::OutputProfile::Full;
                        const bool ok_c = wc.create(fcst_core_nc, fmeta, fg, fs, oc) &&
                                          wc.append_step(0.0, fg, fr, fs, fdiag);
                        wc.close();
                        const bool ok_f = wf.create(fcst_full_nc, fmeta, fg, fs, of) &&
                                          wf.append_step(0.0, fg, fr, fs, fdiag);
                        wf.close();
                        check(ok_c && ok_f, "v5.3.7 (18G-3a): ForecastWriter Core & Full profiles created & flushed cleanly");
                    }

                    {
                        int ncc = -1, ncf = -1, vid = -1;
                        nc_open(fcst_core_nc.c_str(), NC_NOWRITE, &ncc);
                        nc_open(fcst_full_nc.c_str(), NC_NOWRITE, &ncf);
                        const char* v537_vars[5] = {
                            "lw_down_mean", "olr_mean", "p_sfc_mean", "mslp_mean", "snow_depth_m_mean"
                        };
                        bool absent_in_core = true, present_in_full = true;
                        for (const char* vn : v537_vars) {
                            if (nc_inq_varid(ncc, vn, &vid) == NC_NOERR) absent_in_core = false;
                            if (nc_inq_varid(ncf, vn, &vid) != NC_NOERR) present_in_full = false;
                        }
                        auto read_field = [&](const char* vn) {
                            std::vector<float> buf(static_cast<size_t>(fcfg.ny * fcfg.nx), -999.0f);
                            int v = -1;
                            if (nc_inq_varid(ncf, vn, &v) == NC_NOERR) {
                                const size_t st[3] = {0, 0, 0};
                                const size_t ct[3] = {1, static_cast<size_t>(fcfg.ny), static_cast<size_t>(fcfg.nx)};
                                nc_get_vara_float(ncf, v, st, ct, buf.data());
                            }
                            return buf;
                        };
                        const auto b_lwd  = read_field("lw_down_mean");
                        const auto b_olr  = read_field("olr_mean");
                        const auto b_psfc = read_field("p_sfc_mean");
                        const auto b_mslp = read_field("mslp_mean");
                        const auto b_snod = read_field("snow_depth_m_mean");
                        nc_close(ncc);
                        nc_close(ncf);
                        std::remove(fcst_core_nc.c_str());
                        std::remove(fcst_full_nc.c_str());

                        const size_t idx_wat = 2 * static_cast<size_t>(fcfg.nx) + 0;
                        const size_t idx_clr = 2 * static_cast<size_t>(fcfg.nx) + 1;
                        const size_t idx_cld = 2 * static_cast<size_t>(fcfg.nx) + 2;
                        const size_t idx_mtn = 2 * static_cast<size_t>(fcfg.nx) + 6; // 1200 m plateau with -10 K k=0 inversion

                        std::cout << std::fixed << std::setprecision(2)
                                  << "  [18G-3] WMO full_prof: lw_dn=" << b_lwd[idx_clr]
                                  << " W/m2, olr(clr/cld)=" << b_olr[idx_clr] << "/" << b_olr[idx_cld]
                                  << " W/m2, psfc(0m/1200m)=" << b_psfc[idx_clr] << "/" << b_psfc[idx_mtn]
                                  << " Pa, mslp(0m/1200m)=" << b_mslp[idx_clr] << "/" << b_mslp[idx_mtn]
                                  << " Pa, snod(lnd/wat)=" << std::setprecision(3)
                                  << b_snod[idx_clr] << "/" << b_snod[idx_wat] << " m\n";

                        check(absent_in_core && present_in_full &&
                                  std::abs(b_lwd[idx_clr] - 315.0f) < 1.0e-3f &&
                                  b_olr[idx_clr] > 180.0f && b_olr[idx_clr] < 320.0f &&
                                  b_olr[idx_cld] < b_olr[idx_clr] - 25.0f &&
                                  b_psfc[idx_clr] > 98000.0f && b_psfc[idx_clr] < 103000.0f &&
                                  std::abs(b_mslp[idx_clr] - b_psfc[idx_clr]) < 5.0f &&
                                  b_psfc[idx_mtn] < 90000.0f &&
                                  std::abs(b_mslp[idx_mtn] - b_psfc[idx_clr]) < 1500.0f &&
                                  std::abs(b_snod[idx_clr] - 0.150f) < 1.0e-4f &&
                                  b_snod[idx_wat] == 0.0f,
                              "v5.3.7 (18G-3b): ForecastWriter full_prof lw_down/olr/p_sfc/mslp/snow_depth_m physics & Core-omission verified");
                    }

                    // (18H) RadarSpin Split-3 (!is_wet +3..+8 dBZ ramp, cold-anvil 12 dBZ cap),
                    //       LH-IAU clear_air_mod_min_dbz=15.0, and warm-leg de-stacking (core_qv_weight & seed_updraft_qc gate)
                    {
                        const std::string s3_nc = "/tmp/echo_test_v543_split3_radar.nc";
                        echo::GridConfig scfg;
                        scfg.nx = 8; scfg.ny = 6; scfg.nz = 10; scfg.ng = 3; scfg.n_ens = 1;
                        scfg.dx = 2000.0; scfg.dy = 2000.0; scfg.z_top = 10000.0;
                        echo::Grid sg(scfg);
                        echo::ReferenceState sr(sg);
                        sr.init_constant_N(sg, 286.0, 0.01);

                        auto h_pb_s = sr.host_pi_bar();
                        auto h_tb_s = sr.host_theta_bar();
                        auto h_zs_s = sg.host_z_s();
                        {
                            int ncid = -1, dz = -1, dy = -1, dx = -1;
                            int vz = -1, vlat = -1, vlon = -1, vdbz = -1, vbt = -1;
                            nc_create(s3_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                            nc_def_dim(ncid, "z", scfg.nz, &dz);
                            nc_def_dim(ncid, "y", scfg.ny, &dy);
                            nc_def_dim(ncid, "x", scfg.nx, &dx);
                            const int d2[2] = {dy, dx};
                            const int d3[3] = {dz, dy, dx};
                            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                            nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                            nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                            nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vbt);
                            nc_enddef(ncid);

                            std::vector<float> zv(static_cast<size_t>(scfg.nz));
                            for (int k = 0; k < scfg.nz; ++k) {
                                zv[static_cast<size_t>(k)] = static_cast<float>(h_zs_s(k, scfg.ng, scfg.ng));
                            }
                            nc_put_var_float(ncid, vz, zv.data());

                            std::vector<float> latv(static_cast<size_t>(scfg.ny * scfg.nx));
                            std::vector<float> lonv(static_cast<size_t>(scfg.ny * scfg.nx));
                            std::vector<float> btv(static_cast<size_t>(scfg.ny * scfg.nx), 285.0f);
                            for (int j = 0; j < scfg.ny; ++j) {
                                const double yc = (j + 0.5 - 0.5 * scfg.ny) * scfg.dy;
                                for (int i = 0; i < scfg.nx; ++i) {
                                    const double xc = (i + 0.5 - 0.5 * scfg.nx) * scfg.dx;
                                    double la = 0.0, lo = 0.0, mf = 1.0, cf_p = 0.0;
                                    sg.proj.xy_to_latlon(xc, yc, la, lo, mf, cf_p);
                                    latv[static_cast<size_t>(j * scfg.nx + i)] = static_cast<float>(la);
                                    lonv[static_cast<size_t>(j * scfg.nx + i)] = static_cast<float>(lo);
                                    // Col i=2: cold GOES cirrus BT=225 K over confirmed clear air
                                    if (i == 2) btv[static_cast<size_t>(j * scfg.nx + i)] = 225.0f;
                                }
                            }
                            nc_put_var_float(ncid, vlat, latv.data());
                            nc_put_var_float(ncid, vlon, lonv.data());
                            nc_put_var_float(ncid, vbt, btv.data());

                            // Col i=0: halo obs=8 dBZ (excess +8 -> heavy damping w=0.85)
                            // Col i=1: halo obs=8 dBZ (excess +2 -> untouched!)
                            // Col i=2: clear-air obs=-99 dBZ + cold GOES cirrus (capped to 12 dBZ, optics kept!)
                            // Col i=3: is_wet obs=35 dBZ (excess +7 < +10 -> NOT damped!)
                            // Col i=4: is_wet obs=40 dBZ (empty bg -> seed_updraft_qc fires)
                            // Col i=5: is_wet obs=40 dBZ (mature bg >= 0.5*tgt -> seed_updraft_qc skipped)
                            // Col i=6,7: clear-air obs=0 dBZ (for LH-IAU clear_air_mod_min_dbz=15.0 check)
                            std::vector<float> dbzv(static_cast<size_t>(scfg.nz * scfg.ny * scfg.nx), 0.0f);
                            for (int k = 0; k < scfg.nz; ++k) {
                                for (int j = 0; j < scfg.ny; ++j) {
                                    for (int i = 0; i < scfg.nx; ++i) {
                                        float v = 0.0f;
                                        if (i == 0 || i == 1) v = 8.0f;
                                        else if (i == 2) v = -99.0f;
                                        else if (i == 3) v = 35.0f;
                                        else if (i == 4 || i == 5) v = 40.0f;
                                        dbzv[static_cast<size_t>((k * scfg.ny + j) * scfg.nx + i)] = v;
                                    }
                                }
                            }
                            nc_put_var_float(ncid, vdbz, dbzv.data());
                            nc_close(ncid);
                        }

                        auto make_s3_state = [&]() {
                            echo::State s(scfg);
                            s.init_moisture_from_ref(sr);
                            s.sfc.init_defaults(285.0f, 285.0f);
                            auto h_qr  = Kokkos::create_mirror_view(s.qr);
                            auto h_nr  = Kokkos::create_mirror_view(s.nr);
                            auto h_qi  = Kokkos::create_mirror_view(s.qi);
                            auto h_ni  = Kokkos::create_mirror_view(s.ni);
                            auto h_qv  = Kokkos::create_mirror_view(s.qv);
                            auto h_thp = Kokkos::create_mirror_view(s.theta_p);
                            Kokkos::deep_copy(h_qr, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_nr, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_qi, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_ni, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_thp, echo::Real(0.0));

                            const int kw_rain = 2; // ~2.5 km AGL (warm rain)
                            const int kw_ice  = 7; // ~7.5 km AGL (cold cirrus T < 253 K)
                            for (int j = 0; j < scfg.ny; ++j) {
                                const int gj = scfg.ng + j;
                                // Ensure kw_rain is warm (285 K) and kw_ice is cold (< 240 K) BEFORE setting qv!
                                const double pi_r = static_cast<double>(h_pb_s(kw_rain, gj, scfg.ng));
                                const double p_r  = double(echo::phys::p0) * std::pow(pi_r, double(echo::phys::cp) / double(echo::phys::Rd));
                                const double rho_r = p_r / (double(echo::phys::Rd) * 285.0);
                                const double thp_r = 285.0 / pi_r - static_cast<double>(h_tb_s(kw_rain, gj, scfg.ng));

                                const double pi_i = static_cast<double>(h_pb_s(kw_ice, gj, scfg.ng));
                                const double p_i  = double(echo::phys::p0) * std::pow(pi_i, double(echo::phys::cp) / double(echo::phys::Rd));
                                const double rho_i = p_i / (double(echo::phys::Rd) * 235.0);
                                const double thp_i = 235.0 / pi_i - static_cast<double>(h_tb_s(kw_ice, gj, scfg.ng));
                                for (int i = 0; i < scfg.nx; ++i) {
                                    h_thp(0, kw_rain, gj, scfg.ng + i) = static_cast<echo::Real>(thp_r);
                                    h_thp(0, kw_ice,  gj, scfg.ng + i) = static_cast<echo::Real>(thp_i);
                                }
                                // Set low-RH background (60%) for core_qv test and high-RH (95%) at i=6 for LH-IAU clear-air test
                                for (int k = 0; k < scfg.nz; ++k) {
                                    const double pk = static_cast<double>(h_pb_s(k, gj, scfg.ng));
                                    const double pp = double(echo::phys::p0) * std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                                    for (int i = 0; i < scfg.nx; ++i) {
                                        const double Tk = (static_cast<double>(h_tb_s(k, gj, scfg.ng)) +
                                                           static_cast<double>(h_thp(0, k, gj, scfg.ng + i))) * pk;
                                        const double qsk = qsat_w(Tk, pp);
                                        const double rh0 = (i == 6) ? 0.95 : 0.60;
                                        h_qv(0, k, gj, scfg.ng + i) = static_cast<echo::Real>(rh0 * qsk);
                                    }
                                }

                                double q_val = 0.0, n_val = 0.0;
                                // Col 0: 16 dBZ rain over 8 dBZ halo (+8 dBZ excess)
                                echo::radar_p3::invert_dbz_to_p3_rain(16.0, rho_r, q_val, n_val);
                                h_qr(0, kw_rain, gj, scfg.ng + 0) = echo::StorageReal(static_cast<float>(q_val));
                                h_nr(0, kw_rain, gj, scfg.ng + 0) = echo::StorageReal(static_cast<float>(n_val));
                                // Col 1: 10 dBZ rain over 8 dBZ halo (+2 dBZ <= +3 dBZ)
                                echo::radar_p3::invert_dbz_to_p3_rain(10.0, rho_r, q_val, n_val);
                                h_qr(0, kw_rain, gj, scfg.ng + 1) = echo::StorageReal(static_cast<float>(q_val));
                                h_nr(0, kw_rain, gj, scfg.ng + 1) = echo::StorageReal(static_cast<float>(n_val));
                                // Col 2: 22 dBZ unrimed cold cirrus over -99 dBZ clear air
                                echo::radar_p3::invert_dbz_to_p3_ice(22.0, rho_i, 0.0, q_val, n_val, 300.0, 235.0, 0.0);
                                h_qi(0, kw_ice, gj, scfg.ng + 2) = echo::StorageReal(static_cast<float>(q_val));
                                h_ni(0, kw_ice, gj, scfg.ng + 2) = echo::StorageReal(static_cast<float>(n_val));
                                // Col 3: 42 dBZ rain over 35 dBZ is_wet (+7 dBZ < +10 dBZ)
                                echo::radar_p3::invert_dbz_to_p3_rain(42.0, rho_r, q_val, n_val);
                                h_qr(0, kw_rain, gj, scfg.ng + 3) = echo::StorageReal(static_cast<float>(q_val));
                                h_nr(0, kw_rain, gj, scfg.ng + 3) = echo::StorageReal(static_cast<float>(n_val));
                                // Col 5: mature rain >= 0.70 * tgt(40 dBZ) -> seed_updraft_qc must skip
                                echo::radar_p3::invert_dbz_to_p3_rain(40.0, rho_r, q_val, n_val);
                                h_qr(0, kw_rain, gj, scfg.ng + 5) = echo::StorageReal(static_cast<float>(0.75 * q_val));
                                h_nr(0, kw_rain, gj, scfg.ng + 5) = echo::StorageReal(static_cast<float>(echo::radar_p3::diagnose_mp_nr(0.75 * q_val, rho_r)));
                                // Col 6: 19 dBZ false rain aloft over 0 dBZ clear air (for LH-IAU 15 dBZ check)
                                echo::radar_p3::invert_dbz_to_p3_rain(19.0, rho_r, q_val, n_val);
                                h_qr(0, kw_rain, gj, scfg.ng + 6) = echo::StorageReal(static_cast<float>(q_val));
                                h_nr(0, kw_rain, gj, scfg.ng + 6) = echo::StorageReal(static_cast<float>(n_val));
                            }
                            Kokkos::deep_copy(s.qr, h_qr);
                            Kokkos::deep_copy(s.nr, h_nr);
                            Kokkos::deep_copy(s.qi, h_qi);
                            Kokkos::deep_copy(s.ni, h_ni);
                            Kokkos::deep_copy(s.qv, h_qv);
                            Kokkos::deep_copy(s.theta_p, h_thp);
                            return s;
                        };

                        echo::State s_s3_25 = make_s3_state();
                        echo::State s_s3_55 = make_s3_state();
                        const int gjc = scfg.ng + 3;
                        const int kw_rain = 2, kw_ice = 7;
                        double qr0_pre = 0.0, qr1_pre = 0.0, qi2_pre = 0.0, qr3_pre = 0.0, qv4_pre = 0.0;
                        {
                            auto h_qr_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qr);
                            auto h_qi_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qi);
                            auto h_qv_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qv);
                            qr0_pre = static_cast<double>(static_cast<float>(h_qr_pre(0, kw_rain, gjc, scfg.ng + 0)));
                            qr1_pre = static_cast<double>(static_cast<float>(h_qr_pre(0, kw_rain, gjc, scfg.ng + 1)));
                            qi2_pre = static_cast<double>(static_cast<float>(h_qi_pre(0, kw_ice,  gjc, scfg.ng + 2)));
                            qr3_pre = static_cast<double>(static_cast<float>(h_qr_pre(0, kw_rain, gjc, scfg.ng + 3)));
                            qv4_pre = static_cast<double>(h_qv_pre(0, kw_rain, gjc, scfg.ng + 4));
                        }

                        echo::io::FusedRadarConfig fc_25{}, fc_55{};
                        fc_25.nudge_weight = 0.55; fc_25.stratiform_qv_weight = 0.0; fc_25.core_qv_weight = 0.25;
                        fc_55.nudge_weight = 0.55; fc_55.stratiform_qv_weight = 0.0; fc_55.core_qv_weight = 0.55;

                        const bool ok_25 = echo::io::apply_fused_radar_nudging(s3_nc, sg, sr, fc_25, s_s3_25);
                        const bool ok_55 = echo::io::apply_fused_radar_nudging(s3_nc, sg, sr, fc_55, s_s3_55);

                        auto h_qr_p = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qr);
                        auto h_qi_p = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qi);
                        auto h_qc_p = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qc);
                        auto h_qv_25 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_25.qv);
                        auto h_qv_55 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_s3_55.qv);

                        const double qr0_pos = static_cast<double>(static_cast<float>(h_qr_p(0, kw_rain, gjc, scfg.ng + 0)));
                        const double qr1_pos = static_cast<double>(static_cast<float>(h_qr_p(0, kw_rain, gjc, scfg.ng + 1)));
                        const double qi2_pos = static_cast<double>(static_cast<float>(h_qi_p(0, kw_ice,  gjc, scfg.ng + 2)));
                        const double qr3_pos = static_cast<double>(static_cast<float>(h_qr_p(0, kw_rain, gjc, scfg.ng + 3)));
                        const double qc4_pos = static_cast<double>(static_cast<float>(h_qc_p(0, kw_rain, gjc, scfg.ng + 4)));
                        const double qc5_pos = static_cast<double>(static_cast<float>(h_qc_p(0, kw_rain, gjc, scfg.ng + 5)));
                        const double dqv_25  = static_cast<double>(h_qv_25(0, kw_rain, gjc, scfg.ng + 4)) - qv4_pre;
                        const double dqv_55  = static_cast<double>(h_qv_55(0, kw_rain, gjc, scfg.ng + 4)) - qv4_pre;

                        // Verify Split-3:
                        //  - Col 0 (+8 dBZ halo excess): qr damped by ~85% (qr_pos / qr_pre ~ 0.15)
                        //  - Col 1 (+2 dBZ halo excess): untouched (qr_pos == qr_pre)
                        //  - Col 2 (cold anvil cirrus 22 dBZ over -99 dBZ): capped to 12 dBZ (0 < qi_pos < 0.35*qi_pre)
                        //  - Col 3 (is_wet 42 vs 35 dBZ, +7 < +10): untouched (qr_pos == qr_pre)
                        check(ok_25 && ok_55 &&
                                  qr0_pos < 0.25 * qr0_pre &&
                                  std::abs(qr1_pos - qr1_pre) <= 1.0e-7 &&
                                  qi2_pos > 1.0e-7 && qi2_pos < 0.40 * qi2_pre &&
                                  std::abs(qr3_pos - qr3_pre) <= 1.0e-7,
                              "v5.4.3 (18H-1): RadarSpin Split-3 damps +8 dBZ halo (w=0.85), preserves <=+3 dBZ halo & is_wet <+10 dBZ, and caps cold-anvil cirrus to 12 dBZ");

                        // Verify warm-leg de-stacking: core_qv_weight=0.25 vs 0.55 and seed_updraft_qc gating
                        const double qv_ratio = (dqv_55 > 1.0e-8) ? (dqv_25 / dqv_55) : 0.0;
                        check(qc4_pos > 1.0e-6 && qc5_pos <= 1.0e-9 &&
                                  qv_ratio > 0.40 && qv_ratio < 0.50,
                              "v5.4.3 (18H-2): Warm-leg core_qv_weight=0.25 scales qv increment & seed_updraft_qc gates on q_bg < 0.5*(qr_tgt+qi_tgt)");

                        // (18H-3) Sub-anvil frontal cloud preservation: lightly rimed cold ice (T=235 K, fr=0.25)
                        // and mid-level frontal cloud ice (T=260 K, -13 C) over MRMS clear air (-99 dBZ) with
                        // cold GOES IR (225 K) are derimed & capped <= 12 dBZ rather than zeroed (no circular
                        // NEXRAD cutout in IR13), while melting-zone ice (T=271 K) is still stripped.
                        {
                            echo::State s_ir = make_s3_state();
                            auto h_qi_i  = Kokkos::create_mirror_view(s_ir.qi);
                            auto h_qir_i = Kokkos::create_mirror_view(s_ir.qir);
                            auto h_bir_i = Kokkos::create_mirror_view(s_ir.bir);
                            auto h_ni_i  = Kokkos::create_mirror_view(s_ir.ni);
                            auto h_thp_i = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ir.theta_p);
                            Kokkos::deep_copy(h_qi_i,  echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_qir_i, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_bir_i, echo::StorageReal(0.0f));
                            Kokkos::deep_copy(h_ni_i,  echo::StorageReal(0.0f));

                            const int k_melt = 3; // T = 271 K (melting zone >= 268.15 K)
                            const int k_mid  = 5; // T = 260 K (-13 C mid-level frontal cloud)
                            const int k_cold = 7; // T = 235 K (lightly rimed frontal anvil)
                            for (int j = 0; j < scfg.ny; ++j) {
                                const int gj = scfg.ng + j;
                                const int gi = scfg.ng + 2; // Col 2: MRMS=-99 dBZ, GOES BT=225 K
                                auto set_T = [&](int k, double T_tgt) {
                                    const double pk = static_cast<double>(h_pb_s(k, gj, scfg.ng));
                                    h_thp_i(0, k, gj, gi) = static_cast<echo::Real>(T_tgt / pk - static_cast<double>(h_tb_s(k, gj, scfg.ng)));
                                };
                                set_T(k_melt, 271.0);
                                set_T(k_mid,  260.0);
                                set_T(k_cold, 235.0);
                                // Non-precipitating mid-level frontal cloud (0.12 g/kg, fr=0.20 -> < 12 dBZ unrimed)
                                h_qi_i(0, k_mid, gj, gi)  = echo::StorageReal(1.2e-4f);
                                h_qir_i(0, k_mid, gj, gi) = echo::StorageReal(2.4e-5f);
                                h_bir_i(0, k_mid, gj, gi) = echo::StorageReal(2.4e-5f / 400.0f);
                                h_ni_i(0, k_mid, gj, gi)  = echo::StorageReal(1.0e5f);
                                // Lightly rimed cold frontal anvil (0.18 g/kg, fr=0.25)
                                h_qi_i(0, k_cold, gj, gi)  = echo::StorageReal(1.8e-4f);
                                h_qir_i(0, k_cold, gj, gi) = echo::StorageReal(4.5e-5f);
                                h_bir_i(0, k_cold, gj, gi) = echo::StorageReal(4.5e-5f / 400.0f);
                                h_ni_i(0, k_cold, gj, gi)  = echo::StorageReal(1.5e5f);
                                // Melting-zone precipitating ice (0.20 g/kg at T=271 K -> must still be cleared!)
                                h_qi_i(0, k_melt, gj, gi)  = echo::StorageReal(2.0e-4f);
                                h_ni_i(0, k_melt, gj, gi)  = echo::StorageReal(2.0e4f);
                            }
                            Kokkos::deep_copy(s_ir.theta_p, h_thp_i);
                            Kokkos::deep_copy(s_ir.qi,  h_qi_i);
                            Kokkos::deep_copy(s_ir.qir, h_qir_i);
                            Kokkos::deep_copy(s_ir.bir, h_bir_i);
                            Kokkos::deep_copy(s_ir.ni,  h_ni_i);

                            const bool ok_ir = echo::io::apply_fused_radar_nudging(s3_nc, sg, sr, fc_25, s_ir);
                            auto h_qi_out  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ir.qi);
                            auto h_qir_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ir.qir);
                            auto h_bir_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ir.bir);
                            auto h_ni_out  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ir.ni);
                            const int gi2 = scfg.ng + 2;
                            const double qi_melt_o = static_cast<double>(static_cast<float>(h_qi_out(0, k_melt, gjc, gi2)));
                            const double qi_mid_o  = static_cast<double>(static_cast<float>(h_qi_out(0, k_mid,  gjc, gi2)));
                            const double qir_mid_o = static_cast<double>(static_cast<float>(h_qir_out(0, k_mid, gjc, gi2)));
                            const double qi_cld_o  = static_cast<double>(static_cast<float>(h_qi_out(0, k_cold, gjc, gi2)));
                            const double qir_cld_o = static_cast<double>(static_cast<float>(h_qir_out(0, k_cold, gjc, gi2)));
                            const double bir_cld_o = static_cast<double>(static_cast<float>(h_bir_out(0, k_cold, gjc, gi2)));
                            const double ni_cld_o  = static_cast<double>(static_cast<float>(h_ni_out(0, k_cold, gjc, gi2)));
                            const double pi_cld = static_cast<double>(h_pb_s(k_cold, gjc, scfg.ng));
                            const double rho_cld = double(echo::phys::p0) * std::pow(pi_cld, double(echo::phys::cp) / double(echo::phys::Rd)) /
                                                   (double(echo::phys::Rd) * 235.0);
                            const double dbz_cld = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                                static_cast<echo::Real>(rho_cld), echo::Real(0.0), echo::Real(0.0),
                                static_cast<echo::Real>(qi_cld_o), static_cast<echo::Real>(qir_cld_o),
                                static_cast<echo::Real>(bir_cld_o), static_cast<echo::Real>(ni_cld_o),
                                echo::Real(235.0)));
                            check(ok_ir &&
                                      qi_melt_o <= 1.0e-9 &&
                                      qi_mid_o > 8.0e-5 && qir_mid_o <= 1.0e-9 &&
                                      qi_cld_o > 1.2e-4 && qir_cld_o <= 1.0e-9 &&
                                      ni_cld_o > 5.0e4 &&
                                      dbz_cld <= 13.0,
                                  "RadarSpin sub-anvil (18H-3): preserves mid/upper rimed frontal cloud ice + cirrus ni (derimed, <=12 dBZ) without NEXRAD IR cutout while clearing T>=268 K ice");
                        }

                        // (18H-3b) Overshooting far-range coastal NEXRAD beam (valid MRMS only at >=5 km MSL):
                        // sub-anvil must NOT wipe unseen low-level maritime warm rain (qr/nr at ~2.5 km) below the radar horizon!
                        {
                            const std::string s3_hi_nc = "/tmp/echo_test_v544_highbeam_radar.nc";
                            {
                                int ncid = -1, dz = -1, dy = -1, dx = -1;
                                int vz = -1, vlat = -1, vlon = -1, vdbz = -1, vbt = -1;
                                nc_create(s3_hi_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                                nc_def_dim(ncid, "z", scfg.nz, &dz);
                                nc_def_dim(ncid, "y", scfg.ny, &dy);
                                nc_def_dim(ncid, "x", scfg.nx, &dx);
                                const int d2[2] = {dy, dx};
                                const int d3[3] = {dz, dy, dx};
                                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                                nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vbt);
                                nc_enddef(ncid);

                                std::vector<float> zv(static_cast<size_t>(scfg.nz));
                                for (int k = 0; k < scfg.nz; ++k) {
                                    zv[static_cast<size_t>(k)] = static_cast<float>(h_zs_s(k, scfg.ng, scfg.ng));
                                }
                                std::vector<float> latv(static_cast<size_t>(scfg.ny * scfg.nx));
                                std::vector<float> lonv(static_cast<size_t>(scfg.ny * scfg.nx));
                                std::vector<float> btv(static_cast<size_t>(scfg.ny * scfg.nx), 225.0f);
                                std::vector<float> dbzv(static_cast<size_t>(scfg.nz * scfg.ny * scfg.nx), -9999.0f);
                                for (int j = 0; j < scfg.ny; ++j) {
                                    const double yc = (j + 0.5 - 0.5 * scfg.ny) * scfg.dy;
                                    for (int i = 0; i < scfg.nx; ++i) {
                                        const double xc = (i + 0.5 - 0.5 * scfg.nx) * scfg.dx;
                                        double la = 0.0, lo = 0.0, mf = 1.0, cf_p = 0.0;
                                        sg.proj.xy_to_latlon(xc, yc, la, lo, mf, cf_p);
                                        latv[static_cast<size_t>(j * scfg.nx + i)] = static_cast<float>(la);
                                        lonv[static_cast<size_t>(j * scfg.nx + i)] = static_cast<float>(lo);
                                        // Far-range NEXRAD beam: -9999 below 5 km (k < 5), -99 clear air aloft (k >= 5)
                                        for (int k = 5; k < scfg.nz; ++k) {
                                            dbzv[static_cast<size_t>((k * scfg.ny + j) * scfg.nx + i)] = -99.0f;
                                        }
                                    }
                                }
                                nc_put_var_float(ncid, vz, zv.data());
                                nc_put_var_float(ncid, vlat, latv.data());
                                nc_put_var_float(ncid, vlon, lonv.data());
                                nc_put_var_float(ncid, vbt, btv.data());
                                nc_put_var_float(ncid, vdbz, dbzv.data());
                                nc_close(ncid);
                            }
                            echo::State s_hb = make_s3_state();
                            const int gi_hb = scfg.ng + 3; // Warm rain at kw_rain (~2.5 km < z_beam_floor ~5.25 km)
                            double qr_hb_pre = 0.0;
                            {
                                auto h_qr_hb0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_hb.qr);
                                qr_hb_pre = static_cast<double>(static_cast<float>(h_qr_hb0(0, kw_rain, gjc, gi_hb)));
                            }
                            const bool ok_hb = echo::io::apply_fused_radar_nudging(s3_hi_nc, sg, sr, fc_25, s_hb);
                            std::remove(s3_hi_nc.c_str());
                            auto h_qr_hb1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_hb.qr);
                            const double qr_hb_pos = static_cast<double>(static_cast<float>(h_qr_hb1(0, kw_rain, gjc, gi_hb)));
                            check(ok_hb && qr_hb_pre > 1.0e-4 && std::abs(qr_hb_pos - qr_hb_pre) <= 1.0e-7,
                                  "RadarSpin sub-anvil (18H-3b): overshooting far-range radar beam preserves unseen low-level warm rain below radar horizon");
                        }

                        // Verify LH-IAU default clear_air_mod_min_dbz == 15.0 suppresses a 19 dBZ warm false storm
                        // over 0 dBZ clear air, protects a 19 dBZ cold upper-level stratiform ice cloud (T=235 K < 258 K),
                        // and still dries a 28 dBZ spurious cold convective core (T=235 K)!
                        echo::io::LatentHeatingIAUConfig lh_def_cfg{};
                        echo::State s_lh = make_s3_state();
                        double dbz_cold19_init = -30.0, dbz_cold28_init = -30.0;
                        {
                            auto h_qi_lh  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.qi);
                            auto h_qir_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.qir);
                            auto h_bir_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.bir);
                            auto h_ni_lh  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.ni);
                            auto h_qv_lh  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.qv);
                            const double pi_i = static_cast<double>(h_pb_s(kw_ice, gjc, scfg.ng));
                            const double p_i  = double(echo::phys::p0) * std::pow(pi_i, double(echo::phys::cp) / double(echo::phys::Rd));
                            const double rho_i = p_i / (double(echo::phys::Rd) * 235.0);
                            double q19 = 0.0, n19 = 0.0, q28 = 0.0, n28 = 0.0;
                            // Use realistic rimed ice (fr=0.60 / 0.70) so actual compute_p3_reflectivity_dbz
                            // at T=235 K sits squarely inside (15, 25) dBZ for Col 6 and >25 dBZ for Col 7.
                            const double fr19 = 0.60, rr19 = 550.0;
                            const double fr28 = 0.70, rr28 = 600.0;
                            echo::radar_p3::invert_dbz_to_p3_ice(19.0, rho_i, fr19, q19, n19, rr19, 235.0, 0.0);
                            echo::radar_p3::invert_dbz_to_p3_ice(28.0, rho_i, fr28, q28, n28, rr28, 235.0, 0.0);
                            const double qir19 = fr19 * q19, bir19 = qir19 / rr19;
                            const double qir28 = fr28 * q28, bir28 = qir28 / rr28;
                            dbz_cold19_init = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                                static_cast<echo::Real>(rho_i), echo::Real(0.0), echo::Real(0.0),
                                static_cast<echo::Real>(q19), static_cast<echo::Real>(qir19),
                                static_cast<echo::Real>(bir19), static_cast<echo::Real>(n19), echo::Real(235.0)));
                            dbz_cold28_init = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                                static_cast<echo::Real>(rho_i), echo::Real(0.0), echo::Real(0.0),
                                static_cast<echo::Real>(q28), static_cast<echo::Real>(qir28),
                                static_cast<echo::Real>(bir28), static_cast<echo::Real>(n28), echo::Real(235.0)));
                            const double qsi = qsat_w(235.0, p_i);
                            // Col 6 at kw_ice: ~19 dBZ cold frontal ice (protected by 25 dBZ cold-cloud guard)
                            h_qi_lh(0, kw_ice, gjc, scfg.ng + 6)  = echo::StorageReal(static_cast<float>(q19));
                            h_qir_lh(0, kw_ice, gjc, scfg.ng + 6) = echo::StorageReal(static_cast<float>(qir19));
                            h_bir_lh(0, kw_ice, gjc, scfg.ng + 6) = echo::StorageReal(static_cast<float>(bir19));
                            h_ni_lh(0, kw_ice, gjc, scfg.ng + 6)  = echo::StorageReal(static_cast<float>(n19));
                            h_qv_lh(0, kw_ice, gjc, scfg.ng + 6)  = static_cast<echo::Real>(0.95 * qsi);
                            // Col 7 at kw_ice: ~28 dBZ spurious cold convective core (still dried!)
                            h_qi_lh(0, kw_ice, gjc, scfg.ng + 7)  = echo::StorageReal(static_cast<float>(q28));
                            h_qir_lh(0, kw_ice, gjc, scfg.ng + 7) = echo::StorageReal(static_cast<float>(qir28));
                            h_bir_lh(0, kw_ice, gjc, scfg.ng + 7) = echo::StorageReal(static_cast<float>(bir28));
                            h_ni_lh(0, kw_ice, gjc, scfg.ng + 7)  = echo::StorageReal(static_cast<float>(n28));
                            h_qv_lh(0, kw_ice, gjc, scfg.ng + 7)  = static_cast<echo::Real>(0.95 * qsi);
                            Kokkos::deep_copy(s_lh.qi,  h_qi_lh);
                            Kokkos::deep_copy(s_lh.qir, h_qir_lh);
                            Kokkos::deep_copy(s_lh.bir, h_bir_lh);
                            Kokkos::deep_copy(s_lh.ni,  h_ni_lh);
                            Kokkos::deep_copy(s_lh.qv,  h_qv_lh);
                        }
                        double qv6_lh0 = 0.0, qv6_ice0 = 0.0, qv7_ice0 = 0.0;
                        {
                            auto h_qv_lh0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.qv);
                            qv6_lh0  = static_cast<double>(h_qv_lh0(0, kw_rain, gjc, scfg.ng + 6));
                            qv6_ice0 = static_cast<double>(h_qv_lh0(0, kw_ice,  gjc, scfg.ng + 6));
                            qv7_ice0 = static_cast<double>(h_qv_lh0(0, kw_ice,  gjc, scfg.ng + 7));
                        }
                        echo::io::RadarLatentHeatingIAU lh_s3;
                        lh_def_cfg.duration_s = 1800.0;
                        lh_def_cfg.end_time_s = 1800.0;
                        const bool ok_lh_init = lh_s3.init(s3_nc, sg, lh_def_cfg);
                        const bool ok_lh_step = ok_lh_init && lh_s3.apply_step(600.0, 60.0, sg, sr, s_lh);
                        auto h_qv_lh1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lh.qv);
                        const double dqv_clr19     = static_cast<double>(h_qv_lh1(0, kw_rain, gjc, scfg.ng + 6)) - qv6_lh0;
                        const double dqv_cold19    = static_cast<double>(h_qv_lh1(0, kw_ice,  gjc, scfg.ng + 6)) - qv6_ice0;
                        const double dqv_cold28    = static_cast<double>(h_qv_lh1(0, kw_ice,  gjc, scfg.ng + 7)) - qv7_ice0;
                        std::remove(s3_nc.c_str());

                        check(std::abs(lh_def_cfg.clear_air_mod_min_dbz - 15.0) < 1.0e-9 &&
                                  dbz_cold19_init > 16.0 && dbz_cold19_init < 24.0 &&
                                  dbz_cold28_init > 26.0 &&
                                  ok_lh_step && dqv_clr19 < -1.0e-6 &&
                                  std::abs(dqv_cold19) <= 1.0e-12 &&
                                  dqv_cold28 < -1.0e-8,
                              "v5.4.3 (18H-3): LH-IAU dries 19 dBZ warm storm & 28 dBZ cold core over clear air while protecting 19 dBZ cold stratiform cloud (T<258 K)");
                    }

                    // (18H-4) OutputProfile::Subhourly 15-min lean 6-var NetCDF-4 writer (n_ens=2 exercises ens guard too)
                    {
                        const std::string sh_nc = "/tmp/echo_test_subhourly_15m.nc";
                        echo::GridConfig shcfg;
                        shcfg.nx = 6; shcfg.ny = 6; shcfg.nz = 8; shcfg.ng = 3; shcfg.n_ens = 2;
                        shcfg.dx = 2000.0; shcfg.dy = 2000.0; shcfg.z_top = 8000.0;
                        echo::Grid shg(shcfg);
                        echo::ReferenceState shr(shg);
                        shr.init_constant_N(shg, 288.0, 0.01);
                        echo::State shs(shcfg);
                        shs.init_moisture_from_ref(shr);
                        shs.sfc.init_defaults(288.0f, 288.0f);
                        Kokkos::deep_copy(shs.sfc.t2m, echo::Real(287.5));
                        Kokkos::deep_copy(shs.sfc.q2m, echo::Real(0.0085));
                        Kokkos::deep_copy(shs.sfc.u10m, echo::Real(9.0));
                        Kokkos::deep_copy(shs.sfc.v10m, echo::Real(-4.0));
                        echo::ensemble::EnsembleDiagnostics shd(shcfg);
                        echo::io::CaseMetadata sh_meta{};
                        sh_meta.valid_time_utc = "2026-12-28T03:00:00Z";
                        sh_meta.source_model   = "ECMWF_IFS_0p1";

                        echo::io::ForecastWriter sh_writer;
                        echo::io::ForecastWriterOptions sh_opts{};
                        sh_opts.out_profile   = echo::OutputProfile::Subhourly;
                        sh_opts.members_mode  = echo::MembersExportMode::None;
                        sh_opts.compress      = echo::ForecastCompression::Deflate;
                        sh_opts.sync_interval = 1;
                        const bool ok_sh = sh_writer.create(sh_nc, sh_meta, shg, shs, sh_opts) &&
                                           sh_writer.append_step(0.0, shg, shr, shs, shd) &&
                                           sh_writer.append_step(900.0, shg, shr, shs, shd) &&
                                           sh_writer.append_step(1800.0, shg, shr, shs, shd);
                        sh_writer.close();

                        int ncid = -1;
                        bool vars_ok = false;
                        size_t nt_read = 0;
                        double t_vals[3] = {-1.0, -1.0, -1.0};
                        float gust0 = -1.0f, pwat0 = -1.0f, psfc0 = -1.0f;
                        if (ok_sh && nc_open(sh_nc.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
                            int tid = -1;
                            nc_inq_dimid(ncid, "time", &tid);
                            nc_inq_dimlen(ncid, tid, &nt_read);
                            int vid = -1;
                            auto has_var = [&](const char* nm) { return nc_inq_varid(ncid, nm, &vid) == NC_NOERR; };
                            vars_ok = has_var("t2m_mean") && has_var("q2m_mean") && has_var("p_sfc_mean") &&
                                      has_var("dbz_comp_mean") && has_var("pwat_mm_mean") && has_var("gust_10m_mean") &&
                                      !has_var("bt_ir103_mean") && !has_var("uh_2_5_mean") && !has_var("olr_mean") &&
                                      !has_var("u500_mean");
                            if (nt_read == 3 && nc_inq_varid(ncid, "time_s", &vid) == NC_NOERR) {
                                nc_get_var_double(ncid, vid, t_vals);
                            }
                            const size_t st0[3] = {0, 2, 2}, ct0[3] = {1, 1, 1};
                            if (nc_inq_varid(ncid, "gust_10m_mean", &vid) == NC_NOERR) nc_get_vara_float(ncid, vid, st0, ct0, &gust0);
                            if (nc_inq_varid(ncid, "pwat_mm_mean", &vid) == NC_NOERR)  nc_get_vara_float(ncid, vid, st0, ct0, &pwat0);
                            if (nc_inq_varid(ncid, "p_sfc_mean", &vid) == NC_NOERR)    nc_get_vara_float(ncid, vid, st0, ct0, &psfc0);
                            nc_close(ncid);
                        }
                        std::remove(sh_nc.c_str());
                        check(ok_sh && vars_ok && nt_read == 3 &&
                                  std::abs(t_vals[0] - 0.0) < 1e-6 &&
                                  std::abs(t_vals[1] - 900.0) < 1e-6 &&
                                  std::abs(t_vals[2] - 1800.0) < 1e-6 &&
                                  std::isfinite(gust0) && gust0 >= 0.0f &&
                                  std::isfinite(pwat0) && pwat0 >= 0.0f &&
                                  std::isfinite(psfc0) && psfc0 > 50000.0f,
                              "(18H-4): OutputProfile::Subhourly writes 6 lean 15-min fields (t2m,q2m,p_sfc,dbz_comp,pwat,gust_10m) and omits hourly-only vars");
                    }

                    // ---------------------------------------------------------
                    // (18I-1) Cold-only stratiform LH-IAU (strat_qv_cold_only)
                    // ---------------------------------------------------------
                    {
                        echo::io::LatentHeatingIAUConfig def_lh{};
                        check(!def_lh.strat_qv_cold_only,
                              "(18I-1a): LatentHeatingIAUConfig::strat_qv_cold_only defaults to false");

                        echo::GridConfig ccfg;
                        ccfg.nx = 6; ccfg.ny = 6; ccfg.nz = 12; ccfg.ng = 3; ccfg.n_ens = 1;
                        ccfg.dx = 2000.0; ccfg.dy = 2000.0; ccfg.z_top = 12000.0; ccfg.dz_stretch = 1.0;
                        echo::Grid cg(ccfg);
                        echo::ReferenceState cr(cg);
                        cr.init_constant_N(cg, 295.0, 0.01);

                        const std::string strat_nc = "/tmp/echo_test_18i1_pure_strat.nc";
                        auto h_zs_c = cg.host_z_s();
                        auto h_tb_c = cr.host_theta_bar();
                        auto h_pb_c = cr.host_pi_bar();
                        auto h_lat_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cg.lat);
                        auto h_lon_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cg.lon);
                        {
                            int ncid = -1, dz_d = -1, dy_d = -1, dx_d = -1, vz = -1, vla = -1, vlo = -1, vd = -1;
                            nc_create(strat_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                            nc_def_dim(ncid, "z", ccfg.nz, &dz_d);
                            nc_def_dim(ncid, "y", ccfg.ny, &dy_d);
                            nc_def_dim(ncid, "x", ccfg.nx, &dx_d);
                            int d2[2] = {dy_d, dx_d};
                            int d3[3] = {dz_d, dy_d, dx_d};
                            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                            nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vla);
                            nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlo);
                            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vd);
                            nc_enddef(ncid);
                            std::vector<float> z_vec(static_cast<size_t>(ccfg.nz));
                            for (int k = 0; k < ccfg.nz; ++k) {
                                z_vec[static_cast<size_t>(k)] = static_cast<float>(h_zs_c(k, ccfg.ng, ccfg.ng));
                            }
                            std::vector<float> lat_vec(static_cast<size_t>(ccfg.ny * ccfg.nx));
                            std::vector<float> lon_vec(static_cast<size_t>(ccfg.ny * ccfg.nx));
                            for (int j = 0; j < ccfg.ny; ++j) {
                                for (int i = 0; i < ccfg.nx; ++i) {
                                    lat_vec[static_cast<size_t>(j * ccfg.nx + i)] =
                                        static_cast<float>(h_lat_c(ccfg.ng + j, ccfg.ng + i));
                                    lon_vec[static_cast<size_t>(j * ccfg.nx + i)] =
                                        static_cast<float>(h_lon_c(ccfg.ng + j, ccfg.ng + i));
                                }
                            }
                            // Pure stratiform 20 dBZ frame (no convective >= 25 dBZ cells!)
                            std::vector<float> dbz_vec(static_cast<size_t>(ccfg.nz * ccfg.ny * ccfg.nx), 20.0f);
                            nc_put_var_float(ncid, vz, z_vec.data());
                            nc_put_var_float(ncid, vla, lat_vec.data());
                            nc_put_var_float(ncid, vlo, lon_vec.data());
                            nc_put_var_float(ncid, vd, dbz_vec.data());
                            nc_close(ncid);
                        }

                        auto make_strat_state = [&]() {
                            echo::State s(ccfg);
                            s.init_moisture_from_ref(cr);
                            s.sfc.init_defaults(290.0f, 290.0f);
                            auto h_qv = Kokkos::create_mirror_view(s.qv);
                            for (int k = 0; k < ccfg.nz; ++k) {
                                for (int j = 0; j < ccfg.ny_tot(); ++j) {
                                    for (int i = 0; i < ccfg.nx_tot(); ++i) {
                                        const double pk = static_cast<double>(h_pb_c(k, j, i));
                                        const double tk = static_cast<double>(h_tb_c(k, j, i)) * pk;
                                        const double pp = double(echo::phys::p0) *
                                                          std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                                        const double es = 611.2 * std::exp(17.67 * (tk - 273.15) / (tk - 29.65));
                                        const double qs = double(echo::phys::eps_v) * es / std::max(1.0, pp - es);
                                        h_qv(0, k, j, i) = static_cast<echo::Real>(0.45 * qs);
                                    }
                                }
                            }
                            Kokkos::deep_copy(s.qv, h_qv);
                            return s;
                        };

                        // Locate one warm level (z_agl >= 2000 m, T > 274 K) and one sub-freezing level (T < 265 K)
                        const int gjc = ccfg.ng + 2, gic = ccfg.ng + 2;
                        int k_warm = -1, k_cold = -1;
                        for (int k = 0; k < ccfg.nz; ++k) {
                            const double z_m = static_cast<double>(h_zs_c(k, gjc, gic));
                            const double t_k = static_cast<double>(h_tb_c(k, gjc, gic)) *
                                               static_cast<double>(h_pb_c(k, gjc, gic));
                            if (k_warm < 0 && z_m >= 2000.0 && t_k > 274.0) k_warm = k;
                            if (k_cold < 0 && z_m >= 2000.0 && z_m <= 9000.0 && t_k < 265.0) k_cold = k;
                        }

                        echo::State s_cold_only = make_strat_state();
                        echo::State s_all_temps = make_strat_state();
                        auto h_qv_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_only.qv);
                        const double qv_warm_pre = static_cast<double>(h_qv_pre(0, k_warm, gjc, gic));
                        const double qv_cold_pre = static_cast<double>(h_qv_pre(0, k_cold, gjc, gic));

                        echo::io::LatentHeatingIAUConfig cfg_cold{};
                        cfg_cold.duration_s              = 1800.0;
                        cfg_cold.end_time_s              = 1800.0;
                        cfg_cold.enable_stratiform_maint = true;
                        cfg_cold.strat_rate_scale        = 0.0;
                        cfg_cold.strat_max_cum_dth_k     = 0.0;
                        cfg_cold.strat_qv_tau_s          = 3600.0;
                        cfg_cold.strat_qv_cold_only      = true;

                        echo::io::LatentHeatingIAUConfig cfg_all = cfg_cold;
                        cfg_all.strat_qv_cold_only = false;

                        echo::io::RadarLatentHeatingIAU lh_cold, lh_all;
                        const bool ok_c = lh_cold.init(strat_nc, cg, cfg_cold) && lh_cold.is_active() &&
                                          lh_cold.apply_step(600.0, 60.0, cg, cr, s_cold_only);
                        const bool ok_a = lh_all.init(strat_nc, cg, cfg_all) && lh_all.is_active() &&
                                          lh_all.apply_step(600.0, 60.0, cg, cr, s_all_temps);
                        std::remove(strat_nc.c_str());

                        auto h_qv_c  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_only.qv);
                        auto h_th_c  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_only.theta_p);
                        auto h_qv_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_all_temps.qv);
                        double max_abs_dth = 0.0;
                        for (int k = 0; k < ccfg.nz; ++k) {
                            for (int j = 0; j < ccfg.ny_tot(); ++j) {
                                for (int i = 0; i < ccfg.nx_tot(); ++i) {
                                    max_abs_dth = std::max(max_abs_dth, std::abs(static_cast<double>(h_th_c(0, k, j, i))));
                                }
                            }
                        }
                        const double dqv_warm_coldonly = static_cast<double>(h_qv_c(0, k_warm, gjc, gic)) - qv_warm_pre;
                        const double dqv_cold_coldonly = static_cast<double>(h_qv_c(0, k_cold, gjc, gic)) - qv_cold_pre;
                        const double dqv_warm_all      = static_cast<double>(h_qv_a(0, k_warm, gjc, gic)) - qv_warm_pre;

                        check(k_warm >= 0 && k_cold >= 0 && ok_c && ok_a &&
                                  max_abs_dth == 0.0 &&
                                  dqv_warm_coldonly == 0.0 &&
                                  dqv_cold_coldonly > 1.0e-7 &&
                                  dqv_warm_all > 1.0e-7,
                              "(18I-1b): Warm-leg cold-only stratiform LH-IAU applies 0 K warming, 0-ULP zero warm-level qv, and active T<0C moistening");
                    }

                    // ---------------------------------------------------------
                    // (18I-2) B13 clean-window predictors (2 outer loops) + symmetric land guard
                    // ---------------------------------------------------------
                    {
                        echo::GridConfig bcfg;
                        bcfg.nx = 16; bcfg.ny = 16; bcfg.nz = 14; bcfg.n_ens = 1;
                        bcfg.dx = 12000.0; bcfg.dy = 12000.0; bcfg.z_top = 14000.0;
                        bcfg.bc_x = echo::BoundaryType::Open; bcfg.bc_y = echo::BoundaryType::Open;
                        echo::Grid bgrid(bcfg);
                        echo::ReferenceState bref(bgrid);
                        bref.init_constant_N(bgrid, 290.0, 0.01);

                        auto make_b13_state = [&]() {
                            echo::State st(bcfg);
                            st.init_moisture_from_ref(bref);
                            st.sfc.init_defaults(290.0f, 290.0f);
                            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
                            Kokkos::deep_copy(st.sfc.emiss_land, echo::Real(0.98));
                            auto h_zs = bgrid.host_z_s();
                            auto h_th = Kokkos::create_mirror_view(st.theta_p);
                            auto h_qv = Kokkos::create_mirror_view(st.qv);
                            for (int k = 0; k < bcfg.nz; ++k) {
                                for (int j = 0; j < bcfg.ny; ++j) {
                                    const int gj = bcfg.ng + j;
                                    const double yn = (j + 0.5) / static_cast<double>(bcfg.ny);
                                    for (int i = 0; i < bcfg.nx; ++i) {
                                        const int gi = bcfg.ng + i;
                                        const double xn = (i + 0.5) / static_cast<double>(bcfg.nx);
                                        const double zm = static_cast<double>(h_zs(k, gj, gi));
                                        // Strong spatial gradients in PW and mid-level T to expose any B13 predictor leakage
                                        h_th(0, k, gj, gi) = static_cast<echo::Real>(4.0 * (xn - 0.5));
                                        h_qv(0, k, gj, gi) = static_cast<echo::Real>(
                                            (0.005 + 0.008 * yn) * std::exp(-zm / 2800.0) + 1.0e-5);
                                    }
                                }
                            }
                            Kokkos::deep_copy(st.theta_p, h_th);
                            Kokkos::deep_copy(st.qv, h_qv);
                            return st;
                        };

                        auto eval_b13_at = [&](const echo::State& st, int j, int i, double zen_deg) {
                            auto h_dz = bgrid.host_dz_s();
                            auto h_tb = bref.host_theta_bar();
                            auto h_pb = bref.host_pi_bar();
                            auto h_rb = bref.host_rho_bar();
                            auto h_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                            auto h_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                            auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                            auto h_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t_skin);
                            const int gj = bcfg.ng + j, gi = bcfg.ng + i;
                            const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                            double Tc[echo::abi::kMaxLevels], qvc[echo::abi::kMaxLevels];
                            double qcc[echo::abi::kMaxLevels], qic[echo::abi::kMaxLevels];
                            double pfc[echo::abi::kMaxLevels], amc[echo::abi::kMaxLevels];
                            for (int k = 0; k < bcfg.nz; ++k) {
                                const double pk = static_cast<double>(h_pb(k, gj, gi) + h_pi(0, k, gj, gi));
                                Tc[k]  = static_cast<double>(h_tb(k, gj, gi) + h_th(0, k, gj, gi)) * pk;
                                qvc[k] = static_cast<double>(h_qv(0, k, gj, gi));
                                qcc[k] = 0.0; qic[k] = 0.0;
                                pfc[k] = std::pow(pk, cp_rd);
                                amc[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                            }
                            return echo::abi::eval_column_bt(
                                3, bcfg.nz, Tc, qvc, qcc, qic, pfc, amc,
                                static_cast<double>(h_ts(0, gj, gi)), 0.98, zen_deg);
                        };

                        // Part A: 2-outer-loop B13 VarBC must leave beta[3][1] == 0 and beta[3][2] == 0 identically
                        echo::State st_p = make_b13_state();
                        std::vector<echo::da::Observation> b13_obs;
                        for (int j = 2; j < bcfg.ny - 2; j += 2) {
                            for (int i = 2; i < bcfg.nx - 2; i += 2) {
                                const double zen_v = 15.0 + 20.0 * (static_cast<double>(i) / bcfg.nx);
                                const double bt_bg = eval_b13_at(st_p, j, i, zen_v);
                                echo::da::Observation o;
                                o.x_m = static_cast<echo::Real>((i + 0.5) * bcfg.dx);
                                o.y_m = static_cast<echo::Real>((j + 0.5) * bcfg.dy);
                                o.z_m = echo::Real(0.0);
                                o.value = static_cast<echo::Real>(bt_bg + 2.0);
                                o.error_std = echo::Real(0.8);
                                o.land_mask = echo::Real(1.0);
                                o.type = static_cast<int>(echo::da::ObsType::ABI_IR103);
                                o.aux_param = static_cast<echo::Real>(zen_v);
                                o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                                b13_obs.push_back(o);
                            }
                        }
                        echo::io::Balanced3DVarConfig vcfg_b13{};
                        vcfg_b13.enable_varbc    = true;
                        vcfg_b13.var_outer_loops = 2;
                        vcfg_b13.project_helmholtz = false;
                        echo::io::VarBCState vbc_p{};
                        echo::io::Balanced3DVarStats vst_p{};
                        const int n_p = echo::io::apply_balanced_3dvar_deterministic(
                            bgrid, bref, b13_obs, st_p, nullptr, vcfg_b13, &vst_p,
                            nullptr, nullptr, nullptr, nullptr, &vbc_p);
                        check(n_p > 0 && vst_p.outer_loops_run == 2 &&
                                  vbc_p.beta[3][1] == 0.0 && vbc_p.beta[3][2] == 0.0 &&
                                  vbc_p.beta[3][0] > 1.0,
                              "(18I-2a): B13 clean-window zeros abi_pred[1..2] in both eval and re_eval outer loops (beta[3][1..2]==0)");

                        // Part B: Symmetric B13 land guard (b13_sym_guard) + Leg-1 +5.0 K bare-soil spike guard
                        auto run_single_b13 = [&](double d_raw, double init_beta0) {
                            echo::State st = make_b13_state();
                            const double bt_bg = eval_b13_at(st, 8, 8, 20.0);
                            echo::da::Observation o;
                            o.x_m = static_cast<echo::Real>(8.5 * bcfg.dx);
                            o.y_m = static_cast<echo::Real>(8.5 * bcfg.dy);
                            o.z_m = echo::Real(0.0);
                            o.value = static_cast<echo::Real>(bt_bg + d_raw);
                            o.error_std = echo::Real(0.8);
                            o.land_mask = echo::Real(1.0);
                            o.type = static_cast<int>(echo::da::ObsType::ABI_IR103);
                            o.aux_param = echo::Real(20.0);
                            o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                            echo::io::Balanced3DVarConfig vc{};
                            vc.enable_varbc      = true;
                            vc.var_outer_loops   = 1;
                            vc.varqc_huber       = false;
                            vc.project_helmholtz = false;
                            echo::io::VarBCState vbc{};
                            vbc.beta[3][0] = init_beta0;
                            (void)echo::io::apply_balanced_3dvar_deterministic(
                                bgrid, bref, {o}, st, nullptr, vc, nullptr,
                                nullptr, nullptr, nullptr, nullptr, &vbc);
                            return vbc.beta[3][0] - init_beta0;
                        };
                        const double db_leg1_3p5  = run_single_b13(3.5, 0.0);  // Cold Leg 1, d_bc=+3.5 (<=6 K -> unguarded)
                        const double db_leg1_7p5  = run_single_b13(7.5, 0.0);  // Cold Leg 1, d_bc=+7.5 (>6 K -> guarded!)
                        const double db_warm_3p5  = run_single_b13(4.0, 0.5);  // Warm beta!=0, d_bc=+3.5 (>2 K -> sym guarded!)
                        check(db_leg1_3p5 > 0.5 &&
                                  std::abs(db_leg1_7p5) < 0.25 * db_leg1_3p5 &&
                                  std::abs(db_warm_3p5) < 0.25 * db_leg1_3p5,
                              "(18I-2b): B13 land guard protects >+6 K spikes on cold Leg 1 and enforces symmetric |d_bc|>2 K when spun up");
                    }

                    // ---------------------------------------------------------
                    // (18I-3) HostView3D u_bg0/v_bg0/w_bg0 0-ULP parity (n_ens=1 & n_ens=2 with Helmholtz)
                    // ---------------------------------------------------------
                    {
                        auto make_helm_case = [](int n_ens_in, echo::GridConfig& gcfg_out) {
                            gcfg_out = echo::GridConfig{};
                            gcfg_out.nx = 12; gcfg_out.ny = 12; gcfg_out.nz = 10; gcfg_out.ng = 3;
                            gcfg_out.n_ens = n_ens_in;
                            gcfg_out.dx = 6000.0; gcfg_out.dy = 6000.0; gcfg_out.z_top = 10000.0;
                            gcfg_out.bc_x = echo::BoundaryType::Open;
                            gcfg_out.bc_y = echo::BoundaryType::Open;
                        };
                        echo::GridConfig hcfg1, hcfg2;
                        make_helm_case(1, hcfg1);
                        make_helm_case(2, hcfg2);

                        echo::Grid hg1(hcfg1), hg2(hcfg2);
                        echo::ReferenceState hr1(hg1), hr2(hg2);
                        hr1.init_constant_N(hg1, 290.0, 0.01);
                        hr2.init_constant_N(hg2, 290.0, 0.01);

                        echo::ffsl::Ffsl3DHelmholtz hhelm1, hhelm2;
                        echo::ffsl::FfslSettings hset;
                        hset.cheb_outer_iters = 8;
                        hhelm1.init_from_echo_grid(hg1, hr1, 30.0, 0.0, 0.0, hset);
                        hhelm2.init_from_echo_grid(hg2, hr2, 30.0, 0.0, 0.0, hset);

                        auto populate_wind_bg = [](const echo::GridConfig& c, echo::State& st) {
                            auto hu = Kokkos::create_mirror_view(st.u);
                            auto hv = Kokkos::create_mirror_view(st.v);
                            auto hw = Kokkos::create_mirror_view(st.w);
                            for (int e = 0; e < c.n_ens; ++e) {
                                for (int k = 0; k < c.nz; ++k) {
                                    for (int j = 0; j < c.ny_tot(); ++j) {
                                        for (int i = 0; i < c.nx_tot() + 1; ++i) {
                                            // West half: identical across members for 0-ULP bit parity; east half: distinct offset
                                            const double eo = (i >= c.ng + c.nx / 2) ? (2.5 * e) : 0.0;
                                            hu(e, k, j, i) = static_cast<echo::Real>(12.0 + 0.2 * k + 0.05 * i + eo);
                                        }
                                    }
                                    for (int j = 0; j < c.ny_tot() + 1; ++j) {
                                        for (int i = 0; i < c.nx_tot(); ++i) {
                                            const double eo = (i >= c.ng + c.nx / 2) ? (-1.75 * e) : 0.0;
                                            hv(e, k, j, i) = static_cast<echo::Real>(-7.0 - 0.15 * k + 0.04 * j + eo);
                                        }
                                    }
                                    for (int j = 0; j < c.ny_tot(); ++j) {
                                        for (int i = 0; i < c.nx_tot(); ++i) {
                                            const double eo = (i >= c.ng + c.nx / 2) ? (0.125 * e) : 0.0;
                                            hw(e, k, j, i) = static_cast<echo::Real>(0.35 + 0.02 * k + eo);
                                        }
                                    }
                                }
                                for (int j = 0; j < c.ny_tot(); ++j) {
                                    for (int i = 0; i < c.nx_tot(); ++i) {
                                        hw(e, c.nz, j, i) = static_cast<echo::Real>(0.75 + 0.25 * e);
                                    }
                                }
                            }
                            Kokkos::deep_copy(st.u, hu);
                            Kokkos::deep_copy(st.v, hv);
                            Kokkos::deep_copy(st.w, hw);
                        };

                        echo::State hs1(hcfg1), hs2(hcfg2);
                        hs1.init_moisture_from_ref(hr1);
                        hs2.init_moisture_from_ref(hr2);
                        hs1.sfc.init_defaults(290.0f, 290.0f);
                        hs2.sfc.init_defaults(290.0f, 290.0f);
                        populate_wind_bg(hcfg1, hs1);
                        populate_wind_bg(hcfg2, hs2);

                        // Save exact initial wind snapshots on host
                        echo::HostView4D<echo::Real> h_u2_pre(
                            Kokkos::view_alloc(Kokkos::WithoutInitializing, "t18i3.u2pre"),
                            hcfg2.n_ens, hcfg2.nz, hcfg2.ny_tot(), hcfg2.nx_tot() + 1);
                        echo::HostView4D<echo::Real> h_v2_pre(
                            Kokkos::view_alloc(Kokkos::WithoutInitializing, "t18i3.v2pre"),
                            hcfg2.n_ens, hcfg2.nz, hcfg2.ny_tot() + 1, hcfg2.nx_tot());
                        echo::HostView4D<echo::Real> h_w2_pre(
                            Kokkos::view_alloc(Kokkos::WithoutInitializing, "t18i3.w2pre"),
                            hcfg2.n_ens, hcfg2.nz + 1, hcfg2.ny_tot(), hcfg2.nx_tot());
                        Kokkos::deep_copy(h_u2_pre, hs2.u);
                        Kokkos::deep_copy(h_v2_pre, hs2.v);
                        Kokkos::deep_copy(h_w2_pre, hs2.w);

                        // 4 synoptic U3D/V3D obs in west half (identical ensemble mean between n_ens=1 and n_ens=2!)
                        auto h_zs_h = hg1.host_z_s();
                        std::vector<echo::da::Observation> wind_obs;
                        const int wij[2][2] = {{4, 3}, {7, 4}};
                        for (int p = 0; p < 2; ++p) {
                            const int j = wij[p][0], i = wij[p][1], k = 4;
                            const double z_m = static_cast<double>(h_zs_h(k, hcfg1.ng + j, hcfg1.ng + i));
                            echo::da::Observation ou, ov;
                            ou.x_m = static_cast<echo::Real>((i + 0.5) * hcfg1.dx);
                            ou.y_m = static_cast<echo::Real>((j + 0.5) * hcfg1.dy);
                            ou.z_m = static_cast<echo::Real>(z_m);
                            ou.value = echo::Real(18.0);
                            ou.error_std = echo::Real(1.5);
                            ou.land_mask = echo::Real(1.0);
                            ou.type = static_cast<int>(echo::da::ObsType::U3D);
                            ov = ou;
                            ov.value = echo::Real(-2.0);
                            ov.type = static_cast<int>(echo::da::ObsType::V3D);
                            wind_obs.push_back(ou);
                            wind_obs.push_back(ov);
                        }

                        echo::io::Balanced3DVarConfig vcfg_h{};
                        vcfg_h.project_helmholtz = true;
                        vcfg_h.hybrid_beta       = 0.0;
                        vcfg_h.enable_amv_meso_qc = false;

                        const int na1 = echo::io::apply_balanced_3dvar_deterministic(
                            hg1, hr1, wind_obs, hs1, &hhelm1, vcfg_h);
                        const int na2 = echo::io::apply_balanced_3dvar_deterministic(
                            hg2, hr2, wind_obs, hs2, &hhelm2, vcfg_h);

                        auto hu1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs1.u);
                        auto hv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs1.v);
                        auto hw1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs1.w);
                        auto hu2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs2.u);
                        auto hv2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs2.v);
                        auto hw2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs2.w);

                        bool bg_preserved = true;
                        bool zero_ulp_e0_vs_e1_west = true;
                        bool zero_ulp_n1_vs_n2 = true;
                        bool distinct_offset_ok = true;
                        bool top_w_zero = true;
                        double max_du_mag = 0.0;

                        const int mid_i = hcfg2.ng + hcfg2.nx / 2;
                        for (int k = 0; k < hcfg2.nz; ++k) {
                            for (int j = hcfg2.ng; j < hcfg2.ng + hcfg2.ny; ++j) {
                                for (int i = hcfg2.ng; i <= hcfg2.ng + hcfg2.nx; ++i) {
                                    const double du0 = static_cast<double>(hu2(0, k, j, i)) - static_cast<double>(h_u2_pre(0, k, j, i));
                                    const double du1 = static_cast<double>(hu2(1, k, j, i)) - static_cast<double>(h_u2_pre(1, k, j, i));
                                    max_du_mag = std::max(max_du_mag, std::abs(du0));
                                    if (static_cast<double>(hu2(0, k, j, i)) < 8.0) bg_preserved = false;
                                    if (i < mid_i && hu2(1, k, j, i) != hu2(0, k, j, i)) zero_ulp_e0_vs_e1_west = false;
                                    if (i >= mid_i && std::abs(du1 - du0) > 1.0e-5) distinct_offset_ok = false;
                                    if (hu1(0, k, j, i) != hu2(0, k, j, i)) zero_ulp_n1_vs_n2 = false;
                                }
                            }
                            for (int j = hcfg2.ng; j <= hcfg2.ng + hcfg2.ny; ++j) {
                                for (int i = hcfg2.ng; i < hcfg2.ng + hcfg2.nx; ++i) {
                                    const double dv0 = static_cast<double>(hv2(0, k, j, i)) - static_cast<double>(h_v2_pre(0, k, j, i));
                                    const double dv1 = static_cast<double>(hv2(1, k, j, i)) - static_cast<double>(h_v2_pre(1, k, j, i));
                                    if (static_cast<double>(hv2(0, k, j, i)) > -1.0) bg_preserved = false;
                                    if (i < mid_i && hv2(1, k, j, i) != hv2(0, k, j, i)) zero_ulp_e0_vs_e1_west = false;
                                    if (i >= mid_i && std::abs(dv1 - dv0) > 1.0e-5) distinct_offset_ok = false;
                                    if (hv1(0, k, j, i) != hv2(0, k, j, i)) zero_ulp_n1_vs_n2 = false;
                                }
                            }
                            for (int j = hcfg2.ng; j < hcfg2.ng + hcfg2.ny; ++j) {
                                for (int i = hcfg2.ng; i < hcfg2.ng + hcfg2.nx; ++i) {
                                    const double dw0 = static_cast<double>(hw2(0, k, j, i)) - static_cast<double>(h_w2_pre(0, k, j, i));
                                    const double dw1 = static_cast<double>(hw2(1, k, j, i)) - static_cast<double>(h_w2_pre(1, k, j, i));
                                    if (i < mid_i && hw2(1, k, j, i) != hw2(0, k, j, i)) zero_ulp_e0_vs_e1_west = false;
                                    if (i >= mid_i && std::abs(dw1 - dw0) > 1.0e-5) distinct_offset_ok = false;
                                    if (hw1(0, k, j, i) != hw2(0, k, j, i)) zero_ulp_n1_vs_n2 = false;
                                }
                            }
                        }
                        for (int j = 0; j < hcfg2.ny_tot(); ++j) {
                            for (int i = 0; i < hcfg2.nx_tot(); ++i) {
                                if (hw1(0, hcfg1.nz, j, i) != echo::Real(0.0) ||
                                    hw2(0, hcfg2.nz, j, i) != echo::Real(0.0) ||
                                    hw2(1, hcfg2.nz, j, i) != echo::Real(0.0)) {
                                    top_w_zero = false;
                                }
                            }
                        }

                        check(na1 == 4 && na2 == 4 && max_du_mag > 0.5 &&
                                  bg_preserved && zero_ulp_e0_vs_e1_west && zero_ulp_n1_vs_n2 &&
                                  distinct_offset_ok && top_w_zero,
                              "(18I-3): HostView3D u_bg0/v_bg0/w_bg0 1-k-slab restore has exact 0-ULP parity for n_ens=1 & n_ens=2 with Helmholtz");
                    }

                    // 18J-1. O(N) spatial-bin abi_r_inf exact 0-ULP parity vs brute-force O(N^2) + dense ABI scaling
                    {
                        struct SatPt { double x, y; int ch; };
                        std::vector<SatPt> pts;
                        const double r_sat = 25000.0;
                        const double r_sat2 = r_sat * r_sat;
                        // Deterministic pseudo-random cloud + exact boundary pairs (d == R, d == R +/- 1e-6)
                        uint64_t rng = 0x517cc1b727220a95ULL;
                        auto next_u = [&]() -> double {
                            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
                            return static_cast<double>((rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
                        };
                        for (int idx = 0; idx < 220; ++idx) {
                            pts.push_back({next_u() * 180000.0, next_u() * 180000.0, idx % 10});
                        }
                        // Exact boundary probes on ch=3
                        pts.push_back({50000.0, 50000.0, 3});
                        pts.push_back({50000.0 + r_sat, 50000.0, 3});
                        pts.push_back({50000.0 + r_sat - 1.0e-5, 50000.0, 3});
                        pts.push_back({50000.0 + r_sat + 1.0e-5, 50000.0, 3});
                        pts.push_back({50000.0, 50000.0 + r_sat, 3});
                        pts.push_back({50000.0, 50000.0, 3}); // Exact duplicate point

                        const int n_p = static_cast<int>(pts.size());
                        std::vector<double> ref_inf(static_cast<size_t>(n_p), 1.0);
                        for (int m = 0; m < n_p; ++m) {
                            double n_eff = 0.0;
                            for (int j = 0; j < n_p; ++j) {
                                if (pts[j].ch != pts[m].ch) continue;
                                const double dx = pts[j].x - pts[m].x;
                                const double dy = pts[j].y - pts[m].y;
                                const double d2 = dx * dx + dy * dy;
                                if (d2 <= r_sat2) n_eff += 1.0 - std::sqrt(d2) / r_sat;
                            }
                            if (n_eff > 1.0) ref_inf[m] = std::sqrt(n_eff);
                        }

                        // Exact mirror of O(N) spatial-bin algorithm in real_case_io.cpp
                        std::vector<double> bin_inf(static_cast<size_t>(n_p), 1.0);
                        std::vector<std::vector<int>> by_ch(10);
                        for (int m = 0; m < n_p; ++m) by_ch[static_cast<size_t>(pts[m].ch)].push_back(m);
                        for (int c = 0; c < 10; ++c) {
                            const auto& idx_list = by_ch[static_cast<size_t>(c)];
                            if (idx_list.size() <= 1u) continue;
                            double xmin = 1.0e30, ymin = 1.0e30, xmax = -1.0e30, ymax = -1.0e30;
                            for (int m : idx_list) {
                                xmin = std::min(xmin, pts[m].x); xmax = std::max(xmax, pts[m].x);
                                ymin = std::min(ymin, pts[m].y); ymax = std::max(ymax, pts[m].y);
                            }
                            const double inv_h = 1.0 / r_sat;
                            const int nbx = std::max(1, static_cast<int>(std::floor((xmax - xmin) * inv_h)) + 1);
                            const int nby = std::max(1, static_cast<int>(std::floor((ymax - ymin) * inv_h)) + 1);
                            std::vector<int> cell_head(static_cast<size_t>(nbx * nby), -1);
                            std::vector<int> next_node(idx_list.size(), -1);
                            for (size_t a = 0; a < idx_list.size(); ++a) {
                                const int m = idx_list[a];
                                const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor((pts[m].x - xmin) * inv_h))));
                                const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor((pts[m].y - ymin) * inv_h))));
                                const int bid = by * nbx + bx;
                                next_node[a] = cell_head[static_cast<size_t>(bid)];
                                cell_head[static_cast<size_t>(bid)] = static_cast<int>(a);
                            }
                            for (size_t a = 0; a < idx_list.size(); ++a) {
                                const int m = idx_list[a];
                                const int bx = std::max(0, std::min(nbx - 1, static_cast<int>(std::floor((pts[m].x - xmin) * inv_h))));
                                const int by = std::max(0, std::min(nby - 1, static_cast<int>(std::floor((pts[m].y - ymin) * inv_h))));
                                double n_eff = 0.0;
                                const int y0 = std::max(0, by - 1), y1 = std::min(nby - 1, by + 1);
                                const int x0 = std::max(0, bx - 1), x1 = std::min(nbx - 1, bx + 1);
                                for (int cy = y0; cy <= y1; ++cy) {
                                    for (int cx = x0; cx <= x1; ++cx) {
                                        for (int cur = cell_head[static_cast<size_t>(cy * nbx + cx)]; cur >= 0; cur = next_node[static_cast<size_t>(cur)]) {
                                            const int j = idx_list[static_cast<size_t>(cur)];
                                            const double dx = pts[j].x - pts[m].x;
                                            const double dy = pts[j].y - pts[m].y;
                                            const double d2 = dx * dx + dy * dy;
                                            if (d2 <= r_sat2) n_eff += 1.0 - std::sqrt(d2) / r_sat;
                                        }
                                    }
                                }
                                if (n_eff > 1.0) bin_inf[m] = std::sqrt(n_eff);
                            }
                        }
                        double max_rel = 0.0;
                        double max_inf_val = 0.0;
                        for (int m = 0; m < n_p; ++m) {
                            max_rel = std::max(max_rel, std::abs(bin_inf[m] - ref_inf[m]));
                            max_inf_val = std::max(max_inf_val, bin_inf[m]);
                        }
                        check(max_rel < 1.0e-14 && max_inf_val > 1.5,
                              "(18J-1): O(N) spatial-bin abi_r_inf matches O(N^2) brute-force to <1e-14 across random & exact-boundary pairs");
                    }

                    // 18J-2. MW VarBC learning + Geer-Bauer cloudy downweight + v1 JSON backward compat + enable_mw_tb=false 0-ULP + MwConical CSV
                    {
                        echo::GridConfig mcfg{};
                        mcfg.nx = 10; mcfg.ny = 10; mcfg.nz = 16; mcfg.ng = 3; mcfg.n_ens = 1;
                        mcfg.dx = 4000.0; mcfg.dy = 4000.0; mcfg.z_top = 18000.0;
                        mcfg.ref_lat = 35.0; mcfg.ref_lon = -95.0;
                        echo::Grid mgrid(mcfg);
                        echo::ReferenceState mref(mgrid);
                        mref.init_from_profile(
                            mgrid,
                            [](double z) { return 292.0 + 0.004 * z; },
                            [](double z) { return 0.010 * std::exp(-z / 2800.0); },
                            echo::phys::p0);

                        // (a) CSV parsing of MwConical (gmi*/gpm* station auto-detect & explicit col 12 mw_conical)
                        const std::string mw_csv = "/tmp/echo_18j2_mw_obs.csv";
                        {
                            std::ofstream f(mw_csv);
                            f << "station_id,lat,lon,z_m,type,value,error_std,land_mask,is_holdout,time_s,quality,aux_param,source_class\n";
                            f << "atms_01,35.0,-95.0,1,MW_TB,160.0,2.0,0.0,0,0.0,100.0,32.0,mw\n";
                            f << "gmi_01,35.0,-95.0,1,MW_TB,210.0,2.0,0.0,0,0.0,100.0,52.8,\n";
                            f << "mhs_01,35.0,-95.0,4,MW_TB,240.0,2.5,0.0,0,0.0,100.0,52.8,mw_conical\n";
                        }
                        std::vector<echo::da::Observation> csv_obs;
                        const bool ok_csv = echo::io::load_obs_csv(mw_csv, mgrid, csv_obs);
                        std::remove(mw_csv.c_str());
                        const bool conical_ok = ok_csv && csv_obs.size() == 3u &&
                            csv_obs[0].source_class == static_cast<int>(echo::da::ObsSourceClass::MwSounder) &&
                            csv_obs[1].source_class == static_cast<int>(echo::da::ObsSourceClass::MwConical) &&
                            csv_obs[2].source_class == static_cast<int>(echo::da::ObsSourceClass::MwConical);

                        auto make_mw_state = [&](bool cloudy) {
                            echo::State s(mcfg);
                            s.init_moisture_from_ref(mref);
                            s.sfc.init_defaults(290.0f, 290.0f);
                            Kokkos::deep_copy(s.sfc.land_mask, echo::Real(0.0));
                            Kokkos::deep_copy(s.sfc.t_skin, echo::Real(290.0));
                            Kokkos::deep_copy(s.u, echo::Real(6.0));
                            Kokkos::deep_copy(s.sfc.u10m, echo::Real(6.0));
                            if (cloudy) {
                                auto h_qc = Kokkos::create_mirror_view(s.qc);
                                auto h_qi = Kokkos::create_mirror_view(s.qi);
                                auto h_zs = mgrid.host_z_s();
                                for (int k = 0; k < mcfg.nz; ++k) {
                                    for (int j = 0; j < mcfg.ny_tot(); ++j) {
                                        for (int i = 0; i < mcfg.nx_tot(); ++i) {
                                            const double zk = static_cast<double>(h_zs(k, j, i));
                                            if (zk >= 1500.0 && zk <= 5000.0) h_qc(0, k, j, i) = echo::StorageReal(1.2e-3f);
                                            if (zk >= 5500.0 && zk <= 11000.0) h_qi(0, k, j, i) = echo::StorageReal(1.4e-3f);
                                        }
                                    }
                                }
                                Kokkos::deep_copy(s.qc, h_qc);
                                Kokkos::deep_copy(s.qi, h_qi);
                            }
                            return s;
                        };

                        auto eval_col_mw_bg = [&](const echo::State& s, int ch, double zen_deg) {
                            auto h_thb = mref.host_theta_bar();
                            auto h_pib = mref.host_pi_bar();
                            auto h_rb  = mref.host_rho_bar();
                            auto h_dz  = mgrid.host_dz_s();
                            auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qv);
                            auto h_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qc);
                            auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qi);
                            auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qr);
                            const int gj = mcfg.ng + 5, gi = mcfg.ng + 5;
                            const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                            std::vector<double> T(mcfg.nz), qv(mcfg.nz), qc(mcfg.nz), qi(mcfg.nz), qr(mcfg.nz), pf(mcfg.nz), am(mcfg.nz);
                            for (int k = 0; k < mcfg.nz; ++k) {
                                const double pk = static_cast<double>(h_pib(k, gj, gi));
                                T[k]  = static_cast<double>(h_thb(k, gj, gi)) * pk;
                                qv[k] = std::max(0.0, static_cast<double>(h_qv(0, k, gj, gi)));
                                qc[k] = std::max(0.0, static_cast<double>(static_cast<float>(h_qc(0, k, gj, gi))));
                                qi[k] = std::max(0.0, static_cast<double>(static_cast<float>(h_qi(0, k, gj, gi))));
                                qr[k] = std::max(0.0, static_cast<double>(static_cast<float>(h_qr(0, k, gj, gi))));
                                pf[k] = std::pow(pk, cp_rd);
                                am[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                            }
                            return echo::sat::MicrowaveSounderOp::eval_column_tb_allsky(
                                ch, mcfg.nz, T.data(), qv.data(), qc.data(), qi.data(), qr.data(),
                                pf.data(), am.data(), 290.0, zen_deg, 6.0, 0.0);
                        };

                        echo::State st_clr = make_mw_state(false);
                        echo::State st_cld = make_mw_state(true);
                        const double tb_clr_ch1 = eval_col_mw_bg(st_clr, 1, 25.0);
                        const double tb_clr_ch4 = eval_col_mw_bg(st_clr, 4, 25.0);
                        const double tb_cld_ch4 = eval_col_mw_bg(st_cld, 4, 25.0);

                        std::vector<echo::da::Observation> mw_obs_clr1, mw_obs_clr4, mw_obs_cld4;
                        for (int j = 2; j <= 7; ++j) {
                            for (int i = 2; i <= 7; i += 2) {
                                echo::da::Observation o1{};
                                o1.x_m = static_cast<echo::Real>((i + 0.5) * mcfg.dx);
                                o1.y_m = static_cast<echo::Real>((j + 0.5) * mcfg.dy);
                                o1.z_m = echo::Real(1.0); // Ch 1 (31.4 GHz)
                                o1.value = static_cast<echo::Real>(tb_clr_ch1 + 4.0);
                                o1.error_std = echo::Real(1.8);
                                o1.land_mask = echo::Real(0.0);
                                o1.aux_param = echo::Real(25.0);
                                o1.type = static_cast<int>(echo::da::ObsType::MW_TB);
                                mw_obs_clr1.push_back(o1);

                                echo::da::Observation o4 = o1;
                                o4.z_m = echo::Real(4.0); // Ch 4 (89.0 GHz)
                                o4.value = static_cast<echo::Real>(tb_clr_ch4 + 4.0);
                                o4.error_std = echo::Real(2.0);
                                mw_obs_clr4.push_back(o4);

                                echo::da::Observation o4c = o4;
                                o4c.value = static_cast<echo::Real>(tb_cld_ch4 + 4.0);
                                mw_obs_cld4.push_back(o4c);
                            }
                        }

                        // (b) enable_mw_tb=false exact 0-ULP parity on mixed (Sfc + MW_TB) vs Sfc-only
                        echo::da::Observation o_t2m{};
                        o_t2m.x_m = static_cast<echo::Real>(5.5 * mcfg.dx);
                        o_t2m.y_m = static_cast<echo::Real>(5.5 * mcfg.dy);
                        o_t2m.z_m = echo::Real(2.0);
                        o_t2m.value = echo::Real(291.5);
                        o_t2m.error_std = echo::Real(1.0);
                        o_t2m.land_mask = echo::Real(0.0);
                        o_t2m.type = static_cast<int>(echo::da::ObsType::T2m);
                        std::vector<echo::da::Observation> mix_obs = mw_obs_clr1;
                        mix_obs.push_back(o_t2m);
                        echo::State s_off_mix = make_mw_state(false);
                        echo::State s_off_ref = make_mw_state(false);
                        echo::io::Balanced3DVarConfig vc_off{};
                        vc_off.project_helmholtz = false;
                        vc_off.enable_mw_tb = false;
                        echo::io::Balanced3DVarStats vs_off_mix{}, vs_off_ref{};
                        (void)echo::io::apply_balanced_3dvar_deterministic(mgrid, mref, mix_obs, s_off_mix, nullptr, vc_off, &vs_off_mix);
                        (void)echo::io::apply_balanced_3dvar_deterministic(mgrid, mref, {o_t2m}, s_off_ref, nullptr, vc_off, &vs_off_ref);
                        auto h_th_m = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off_mix.theta_p);
                        auto h_th_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_off_ref.theta_p);
                        bool off_zero_ulp = (vs_off_mix.n_mw_used == 0 && vs_off_mix.n_obs_used == vs_off_ref.n_obs_used);
                        for (size_t idx = 0; idx < h_th_m.size(); ++idx) {
                            if (h_th_m.data()[idx] != h_th_r.data()[idx]) off_zero_ulp = false;
                        }

                        // (c) enable_mw_tb=true + VarBC learns +4 K clear-sky bias (Ch 1 & Ch 4); Geer-Bauer downweights cloudy Ch 4
                        echo::io::Balanced3DVarConfig vc_mw{};
                        vc_mw.project_helmholtz = false;
                        vc_mw.enable_mw_tb      = true;
                        vc_mw.var_outer_loops   = 2;
                        vc_mw.varqc_huber       = false;
                        vc_mw.syn_horiz_loc_m   = 4000.0; // Multiple independent correlation cells for VarBC observability
                        echo::State st_clr4 = make_mw_state(false);
                        echo::io::VarBCState vbc_clr1{}, vbc_clr4{}, vbc_cld4{};
                        vbc_clr1.enabled = true;
                        vbc_clr4.enabled = true;
                        vbc_cld4.enabled = true;
                        echo::io::Balanced3DVarStats vst_clr1{}, vst_clr4{}, vst_cld4{};
                        (void)echo::io::apply_balanced_3dvar_deterministic(
                            mgrid, mref, mw_obs_clr1, st_clr, nullptr, vc_mw, &vst_clr1, nullptr, nullptr, nullptr, nullptr, &vbc_clr1);
                        (void)echo::io::apply_balanced_3dvar_deterministic(
                            mgrid, mref, mw_obs_clr4, st_clr4, nullptr, vc_mw, &vst_clr4, nullptr, nullptr, nullptr, nullptr, &vbc_clr4);
                        (void)echo::io::apply_balanced_3dvar_deterministic(
                            mgrid, mref, mw_obs_cld4, st_cld, nullptr, vc_mw, &vst_cld4, nullptr, nullptr, nullptr, nullptr, &vbc_cld4);

                        // (d) v1 ABI-only JSON backward compatibility + full ABI+MW round-trip
                        const std::string v1_json = "/tmp/echo_18j2_varbc_v1.json";
                        {
                            std::ofstream f(v1_json);
                            f << "{\n"
                              << "  \"enabled\": true,\n"
                              << "  \"beta\": [[1.25, 0.1, -0.2, 0.05], [0.5, 0.0, 0.0, 0.0], [-0.4, 0.02, 0.0, 0.0], [0.8, 0.0, 0.0, 0.0]],\n"
                              << "  \"bg_std\": [[2.0, 0.5, 0.5, 0.5], [2.0, 0.5, 0.5, 0.5], [2.0, 0.5, 0.5, 0.5], [2.0, 0.5, 0.5, 0.5]]\n"
                              << "}\n";
                        }
                        echo::io::VarBCState vbc_v1{};
                        vbc_v1.mw_beta[1][0] = 9.99; // Must be cleanly reset to 0 on v1 load!
                        const bool ok_v1 = echo::io::load_varbc_state(v1_json, vbc_v1);
                        std::remove(v1_json.c_str());
                        const bool v1_compat_ok = ok_v1 && vbc_v1.enabled &&
                            std::abs(vbc_v1.beta[0][0] - 1.25) < 1.0e-12 &&
                            std::abs(vbc_v1.mw_beta[1][0]) == 0.0 &&
                            std::abs(vbc_v1.mw_bg_std[1][0] - 1.5) < 1.0e-12;

                        const bool mw_vbc_ok = (vst_clr1.n_mw_used == static_cast<int>(mw_obs_clr1.size()) &&
                                                vst_clr1.cost_monotone &&
                                                vst_clr4.n_mw_used == static_cast<int>(mw_obs_clr4.size()) &&
                                                vst_clr4.cost_monotone &&
                                                vbc_clr1.mw_beta[1][0] > 0.5 && vbc_clr4.mw_beta[4][0] > 0.5 &&
                                                vst_cld4.n_mw_used == static_cast<int>(mw_obs_cld4.size()) &&
                                                std::abs(vbc_cld4.mw_beta[4][0]) < 0.5 * std::abs(vbc_clr4.mw_beta[4][0]));
                        if (!(conical_ok && off_zero_ulp && mw_vbc_ok && v1_compat_ok)) {
                            std::cout << "  [18J-2 diag] conical_ok=" << conical_ok << " (n=" << csv_obs.size()
                                      << "), off_0ulp=" << off_zero_ulp << ", v1_ok=" << v1_compat_ok
                                      << ", n_clr1=" << vst_clr1.n_mw_used << ", n_clr4=" << vst_clr4.n_mw_used
                                      << ", n_cld4=" << vst_cld4.n_mw_used
                                      << ", b1=" << vbc_clr1.mw_beta[1][0]
                                      << ", b4_clr=" << vbc_clr4.mw_beta[4][0]
                                      << ", b4_cld=" << vbc_cld4.mw_beta[4][0] << "\n";
                        }
                        check(conical_ok && off_zero_ulp && mw_vbc_ok && v1_compat_ok,
                              "(18J-2): MW VarBC bias learning, Geer-Bauer cloudy downweight, v1 JSON compat, enable_mw_tb=false 0-ULP & MwConical CSV");
                    }

                    // 18J-3. FGAT (letkf.cpp) vs 3D-Var coastal +-3 snap, interior bilinear & single-column bilinear ABI parity
                    {
                        echo::GridConfig ccfg{};
                        ccfg.nx = 12; ccfg.ny = 10; ccfg.nz = 14; ccfg.ng = 3; ccfg.n_ens = 1;
                        ccfg.dx = 3000.0; ccfg.dy = 3000.0; ccfg.z_top = 15000.0;
                        ccfg.ref_lat = 36.0; ccfg.ref_lon = -96.0;
                        echo::Grid cgrid(ccfg);
                        echo::ReferenceState cref(cgrid);
                        cref.init_from_profile(
                            cgrid,
                            [](double z) { return 290.0 + 0.004 * z; },
                            [](double z) { return 0.008 * std::exp(-z / 3000.0); },
                            echo::phys::p0);
                        echo::State cst(ccfg);
                        cst.init_moisture_from_ref(cref);
                        cst.sfc.init_defaults(285.0f, 285.0f);
                        {
                            auto h_lm = Kokkos::create_mirror_view(cst.sfc.land_mask);
                            auto h_t2 = Kokkos::create_mirror_view(cst.sfc.t2m);
                            auto h_ts = Kokkos::create_mirror_view(cst.sfc.t_skin);
                            auto h_qc = Kokkos::create_mirror_view(cst.qc);
                            auto h_qr = Kokkos::create_mirror_view(cst.qr);
                            auto h_zs = cgrid.host_z_s();
                            for (int j = 0; j < ccfg.ny_tot(); ++j) {
                                for (int i = 0; i < ccfg.nx_tot(); ++i) {
                                    const int ii = i - ccfg.ng;
                                    const int jj = j - ccfg.ng;
                                    const bool is_land = (ii >= 6);
                                    h_lm(j, i) = is_land ? echo::Real(1.0) : echo::Real(0.0);
                                    // Distinct water (280 K) vs land (290 + 0.5*ii + 0.25*jj K) gradient
                                    h_t2(0, j, i) = static_cast<echo::Real>(is_land ? (290.0 + 0.5 * ii + 0.25 * jj) : 280.0);
                                    h_ts(0, j, i) = h_t2(0, j, i);
                                    // Sharp cloud+rain edge between ii==7 (clear) and ii==8 (thick cloud+rain)
                                    for (int k = 0; k < ccfg.nz; ++k) {
                                        const double zk = static_cast<double>(h_zs(k, j, i));
                                        const bool wet = (ii >= 8 && zk >= 1500.0 && zk <= 5000.0);
                                        h_qc(0, k, j, i) = echo::StorageReal(wet ? 8.0e-4f : 0.0f);
                                        h_qr(0, k, j, i) = echo::StorageReal(wet ? 4.0e-4f : 0.0f);
                                    }
                                }
                            }
                            Kokkos::deep_copy(cst.sfc.land_mask, h_lm);
                            Kokkos::deep_copy(cst.sfc.t2m, h_t2);
                            Kokkos::deep_copy(cst.sfc.t_skin, h_ts);
                            Kokkos::deep_copy(cst.qc, h_qc);
                            Kokkos::deep_copy(cst.qr, h_qr);
                        }

                        // Obs 0: interior land bilinear at (ii=8.4, jj=5.3)
                        // Obs 1: coastal land METAR 3 cells over water at (ii=3.5, jj=5.5) -> snaps to (ii=6, jj=5)
                        // Obs 2: ABI B13 centered on sharp cloud edge (ii=7.5, jj=5.5)
                        echo::da::Observation o_int{};
                        o_int.x_m = static_cast<echo::Real>((8.4 + 0.5) * ccfg.dx);
                        o_int.y_m = static_cast<echo::Real>((5.3 + 0.5) * ccfg.dy);
                        o_int.z_m = echo::Real(2.0);
                        o_int.value = echo::Real(295.0);
                        o_int.error_std = echo::Real(1.0);
                        o_int.land_mask = echo::Real(1.0);
                        o_int.type = static_cast<int>(echo::da::ObsType::T2m);

                        echo::da::Observation o_c3 = o_int;
                        o_c3.x_m = static_cast<echo::Real>((3.0 + 0.5) * ccfg.dx); // 3 cells west of ii=6 shoreline!
                        o_c3.y_m = static_cast<echo::Real>((5.0 + 0.5) * ccfg.dy);

                        echo::da::Observation o_abi{};
                        o_abi.x_m = static_cast<echo::Real>((7.5 + 0.5) * ccfg.dx); // Exact midpoint of sharp cloud edge!
                        o_abi.y_m = static_cast<echo::Real>((5.0 + 0.5) * ccfg.dy);
                        o_abi.z_m = echo::Real(3.0); // Band 13
                        o_abi.value = echo::Real(260.0);
                        o_abi.error_std = echo::Real(2.0);
                        o_abi.land_mask = echo::Real(1.0);
                        o_abi.aux_param = echo::Real(35.0);
                        o_abi.type = static_cast<int>(echo::da::ObsType::ABI_IR103);

                        std::vector<echo::da::Observation> fg_obs = {o_int, o_c3, o_abi};
                        echo::da::EnsembleObsTrajectory traj(fg_obs, 1);
                        const int n_rec = echo::da::record_obs_slot(cgrid, cref, cst, 0.0, 60.0, traj);

                        const double yb_int = static_cast<double>(traj.yb_vals(0, 0));
                        const double yb_c3  = static_cast<double>(traj.yb_vals(1, 0));
                        const double yb_abi = static_cast<double>(traj.yb_vals(2, 0));
                        const double exp_int = 290.0 + 0.5 * 8.4 + 0.25 * 5.3; // Exact bilinear on linear field
                        const double exp_c3  = 290.0 + 0.5 * 6.0 + 0.25 * 5.0; // Exact +-3 coastal snap to ii=6

                        // Feed FGAT H(x_b) as exact observation values into 3D-Var -> initial cost J0 must be ~0!
                        std::vector<echo::da::Observation> zero_innov_obs = fg_obs;
                        zero_innov_obs[0].value = static_cast<echo::Real>(yb_int);
                        zero_innov_obs[1].value = static_cast<echo::Real>(yb_c3);
                        zero_innov_obs[2].value = static_cast<echo::Real>(yb_abi);
                        echo::io::Balanced3DVarConfig vc_p{};
                        vc_p.project_helmholtz = false;
                        vc_p.var_outer_loops   = 1;
                        echo::io::Balanced3DVarStats vst_p{};
                        (void)echo::io::apply_balanced_3dvar_deterministic(cgrid, cref, zero_innov_obs, cst, nullptr, vc_p, &vst_p);

                        const double tol_fg = (sizeof(echo::Real) == 8) ? 1.0e-10 : 1.0e-3;
                        check(n_rec == 3 &&
                              std::abs(yb_int - exp_int) < tol_fg &&
                              std::abs(yb_c3 - exp_c3) < tol_fg &&
                              vst_p.n_obs_used == 3 &&
                              vst_p.cost_initial < 1.0e-6,
                              "(18J-3): FGAT vs 3D-Var exact parity on interior bilinear, +-3 coastal snap & sharp-edge bilinear 5-field ABI");
                    }

                    // 18J-4. CaLDAS n_thermal_cols telemetry, real precip_1h_mm guard, exact solar_ephemeris & 3M zi1/zi2 floor
                    {
                        echo::GridConfig lcfg{};
                        lcfg.nx = 6; lcfg.ny = 6; lcfg.nz = 10; lcfg.ng = 3; lcfg.n_ens = 1;
                        lcfg.dx = 4000.0; lcfg.dy = 4000.0; lcfg.z_top = 12000.0;
                        lcfg.ref_lat = 35.0; lcfg.ref_lon = -97.0;
                        echo::Grid lgrid(lcfg);
                        Kokkos::deep_copy(lgrid.lat, echo::Real(35.0));
                        Kokkos::deep_copy(lgrid.lon, echo::Real(-97.0));
                        echo::ReferenceState lref(lgrid);
                        lref.init_constant_N(lgrid, 295.0, 0.01);

                        auto make_caldas_state = [&]() {
                            echo::State s(lcfg);
                            s.init_moisture_from_ref(lref);
                            s.sfc.init_defaults(295.0f, 295.0f);
                            Kokkos::deep_copy(s.sfc.land_mask, echo::Real(1.0));
                            Kokkos::deep_copy(s.sfc.snow_swe, echo::Real(0.0));
                            Kokkos::deep_copy(s.sfc.sw_down, echo::Real(0.0)); // Exercise solar_ephemeris fallback
                            Kokkos::deep_copy(s.sfc.q_soil, echo::Real(0.24));
                            Kokkos::deep_copy(s.sfc.t_soil, echo::Real(294.0));
                            Kokkos::deep_copy(s.sfc.t_skin, echo::Real(295.0));
                            Kokkos::deep_copy(s.sfc.t2m, echo::Real(295.0));
                            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.008));
                            Kokkos::deep_copy(s.sfc.u10m, echo::Real(3.0));
                            return s;
                        };
                        echo::View3D<echo::Real> d_t2("c18j4.dt2", 1, lcfg.ny, lcfg.nx);
                        echo::View3D<echo::Real> d_q2("c18j4.dq2", 1, lcfg.ny, lcfg.nx);
                        Kokkos::deep_copy(d_t2, echo::Real(1.5));
                        Kokkos::deep_copy(d_q2, echo::Real(-0.001));

                        // (a) Nighttime (06Z over -97 W, DOY=362): thermal updates logged, q_soil gated off
                        echo::State st_night = make_caldas_state();
                        const auto st_n = echo::io::apply_caldas_soil_moisture_feedback(
                            lgrid, lref, d_t2, d_q2, st_night, echo::View3D<echo::Real>{},
                            echo::Real(0.08), echo::Real(0.36), /*day_of_year=*/362, /*utc_hour=*/6.0);

                        // (b) Daytime clear dry (18Z over -97 W, DOY=172, precip_1h = 0): both thermal & q_soil update
                        echo::State st_dry = make_caldas_state();
                        echo::View3D<echo::Real> p1h_dry("c18j4.p_dry", 1, lcfg.ny_tot(), lcfg.nx_tot());
                        Kokkos::deep_copy(p1h_dry, echo::Real(0.0));
                        const auto st_d = echo::io::apply_caldas_soil_moisture_feedback(
                            lgrid, lref, d_t2, d_q2, st_dry, p1h_dry,
                            echo::Real(0.08), echo::Real(0.36), /*day_of_year=*/172, /*utc_hour=*/18.0);
                        auto h_qs_dry = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_dry.sfc.q_soil);

                        // (c) Daytime rainy (precip_1h = 1.2 mm >= 0.2 mm): q_soil blocked, thermal still updates
                        echo::State st_rain = make_caldas_state();
                        echo::View3D<echo::Real> p1h_rain("c18j4.p_rain", 1, lcfg.ny_tot(), lcfg.nx_tot());
                        Kokkos::deep_copy(p1h_rain, echo::Real(1.2));
                        const auto st_r = echo::io::apply_caldas_soil_moisture_feedback(
                            lgrid, lref, d_t2, d_q2, st_rain, p1h_rain,
                            echo::Real(0.08), echo::Real(0.36), /*day_of_year=*/172, /*utc_hour=*/18.0);
                        auto h_qs_rain = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_rain.sfc.q_soil);

                        // (d) 3M zi1/zi2 floor 1.0e-35f preserves realistic 1e-22 m^6/kg 6th-moment values
                        echo::View4D<echo::StorageReal> d_zi("c18j4.zi", 1, 1, 1, 1);
                        Kokkos::deep_copy(d_zi, echo::StorageReal(1.0e-22f));
                        Kokkos::parallel_for("c18j4.scale_zi", 1, KOKKOS_LAMBDA(int) {
                            echo::io::detail::scale_p3_moment_cell(d_zi, 0, 0, 0, 0, 0.5f);
                        });
                        Kokkos::fence();
                        auto h_zi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_zi);
                        const double zi_out = static_cast<double>(static_cast<float>(h_zi(0, 0, 0, 0)));
                        const double zi_rel = std::abs(zi_out - 0.5e-22) / 0.5e-22;

                        const int gjc = lcfg.ng + 2, gic = lcfg.ng + 2;
                        const bool j4_ok = (st_n.n_thermal_cols == lcfg.nx * lcfg.ny && st_n.n_soil_cols == 0 &&
                                            st_d.n_thermal_cols == lcfg.nx * lcfg.ny && st_d.n_soil_cols == lcfg.nx * lcfg.ny &&
                                            std::abs(static_cast<double>(h_qs_dry(0, 0, gjc, gic)) - 0.24) > 1.0e-5 &&
                                            st_r.n_thermal_cols == lcfg.nx * lcfg.ny && st_r.n_soil_cols == 0 &&
                                            h_qs_rain(0, 0, gjc, gic) == echo::Real(0.24) &&
                                            zi_out > 0.0 && zi_rel < 0.02);
                        if (!j4_ok) {
                            std::cout << "  [18J-4 diag] night=(" << st_n.n_thermal_cols << "," << st_n.n_soil_cols
                                      << ") dry=(" << st_d.n_thermal_cols << "," << st_d.n_soil_cols
                                      << ", qs=" << static_cast<double>(h_qs_dry(0, 0, gjc, gic))
                                      << ") rain=(" << st_r.n_thermal_cols << "," << st_r.n_soil_cols
                                      << ", qs=" << static_cast<double>(h_qs_rain(0, 0, gjc, gic))
                                      << ") zi_out=" << zi_out << " rel=" << zi_rel << "\n";
                        }
                        check(j4_ok,
                              "(18J-4): CaLDAS n_thermal_cols telemetry, real precip_1h rain guard, solar_ephemeris & 1e-35f 3M zi floor");
                    }

                    // 18J-5. 15-Minute MRMS LH-IAU Waypoints: manifest parsing, 5-waypoint moving-storm tracking,
                    //        0-realloc GPU pointer reuse, C^0 continuity & missing-:30 + clear-air-:00 bridging
                    {
                        // (a) load_boost_manifest parsing of object array, bare string array, and null waypoints
                        const std::string mf_path = "/tmp/echo_18j5_manifest.json";
                        {
                            std::ofstream f(mf_path);
                            f << "{\n"
                              << "  \"legs\": [\n"
                              << "    {\"duration_min\": 60, \"lh_iau_radar\": \"s0.nc\", \"lh_iau_radar_end\": \"s60.nc\", \"lh_iau_minutes\": 60,\n"
                              << "     \"lh_iau_radar_waypoints\": [\n"
                              << "       {\"time_min\": 0, \"path\": \"w0.nc\"},\n"
                              << "       {\"time_min\": 15, \"path\": \"w15.nc\"},\n"
                              << "       {\"time_min\": 30, \"path\": \"w30.nc\"},\n"
                              << "       {\"time_min\": 45, \"path\": \"w45.nc\"},\n"
                              << "       {\"time_min\": 60, \"path\": \"w60.nc\"}\n"
                              << "     ]},\n"
                              << "    {\"duration_min\": 60, \"lh_iau_radar_waypoints\": [\"a0.nc\", \"a30.nc\", \"a60.nc\"]},\n"
                              << "    {\"duration_min\": 60, \"lh_iau_radar\": \"legacy0.nc\", \"lh_iau_radar_end\": \"legacy60.nc\", \"lh_iau_radar_waypoints\": null}\n"
                              << "  ]\n"
                              << "}\n";
                        }
                        std::vector<echo::io::BoostLegConfig> mf_legs;
                        const bool ok_mf = echo::io::load_boost_manifest(mf_path, mf_legs);
                        std::remove(mf_path.c_str());
                        const bool mf_ok = ok_mf && mf_legs.size() == 3u &&
                            mf_legs[0].lh_iau_radar == "s0.nc" && mf_legs[0].lh_iau_radar_end == "s60.nc" &&
                            mf_legs[0].lh_iau_radar_waypoints.size() == 5u &&
                            std::abs(mf_legs[0].lh_iau_radar_waypoints[1].time_min - 15.0) < 1.0e-9 &&
                            mf_legs[0].lh_iau_radar_waypoints[2].path == "w30.nc" &&
                            mf_legs[1].lh_iau_radar_waypoints.size() == 3u &&
                            mf_legs[1].lh_iau_radar_waypoints[0].time_min < 0.0 &&
                            mf_legs[1].lh_iau_radar_waypoints[2].path == "a60.nc" &&
                            mf_legs[2].lh_iau_radar_waypoints.empty() &&
                            mf_legs[2].lh_iau_radar == "legacy0.nc" &&
                            mf_legs[2].lh_iau_radar_end == "legacy60.nc";

                        // (b) 5-waypoint moving-storm tracking (x = 2 -> 4 -> 6 -> 8 -> 10) over [0..60 min]
                        echo::GridConfig wcfg{};
                        wcfg.nx = 14; wcfg.ny = 6; wcfg.nz = 10; wcfg.ng = 3; wcfg.n_ens = 1;
                        wcfg.dx = 2000.0; wcfg.dy = 2000.0; wcfg.z_top = 10000.0;
                        wcfg.ref_lat = 35.0; wcfg.ref_lon = -97.0;
                        echo::Grid wgrid(wcfg);
                        echo::ReferenceState wref(wgrid);
                        wref.init_constant_N(wgrid, 290.0, 0.01);
                        auto h_zs_w = wgrid.host_z_s();
                        auto h_la_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wgrid.lat);
                        auto h_lo_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, wgrid.lon);

                        auto write_wp_nc = [&](const std::string& path, int core_i, float core_dbz) {
                            int ncid = -1;
                            if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return;
                            int dz, dy, dx;
                            nc_def_dim(ncid, "z", wcfg.nz, &dz);
                            nc_def_dim(ncid, "y", wcfg.ny, &dy);
                            nc_def_dim(ncid, "x", wcfg.nx, &dx);
                            int d3[3] = {dz, dy, dx};
                            int vz, vla, vlo, vdbz;
                            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                            nc_def_var(ncid, "lat", NC_FLOAT, 1, &dy, &vla);
                            nc_def_var(ncid, "lon", NC_FLOAT, 1, &dx, &vlo);
                            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                            nc_enddef(ncid);
                            std::vector<float> zv(static_cast<size_t>(wcfg.nz));
                            std::vector<float> lav(static_cast<size_t>(wcfg.ny));
                            std::vector<float> lov(static_cast<size_t>(wcfg.nx));
                            for (int k = 0; k < wcfg.nz; ++k) zv[static_cast<size_t>(k)] = static_cast<float>(h_zs_w(k, wcfg.ng, wcfg.ng));
                            for (int j = 0; j < wcfg.ny; ++j) lav[static_cast<size_t>(j)] = static_cast<float>(h_la_w(wcfg.ng + j, wcfg.ng));
                            for (int i = 0; i < wcfg.nx; ++i) lov[static_cast<size_t>(i)] = static_cast<float>(h_lo_w(wcfg.ng, wcfg.ng + i));
                            nc_put_var_float(ncid, vz, zv.data());
                            nc_put_var_float(ncid, vla, lav.data());
                            nc_put_var_float(ncid, vlo, lov.data());
                            std::vector<float> dbzv(static_cast<size_t>(wcfg.nz * wcfg.ny * wcfg.nx), -99.0f);
                            if (core_i >= 0 && core_i < wcfg.nx) {
                                for (int k = 2; k <= 6; ++k) {
                                    for (int j = 0; j < wcfg.ny; ++j) {
                                        dbzv[static_cast<size_t>((k * wcfg.ny + j) * wcfg.nx + core_i)] = core_dbz;
                                    }
                                }
                            }
                            nc_put_var_float(ncid, vdbz, dbzv.data());
                            nc_close(ncid);
                        };

                        std::vector<std::string> wp_paths(5);
                        const int core_xs[5] = {2, 4, 6, 8, 10};
                        for (int w = 0; w < 5; ++w) {
                            wp_paths[static_cast<size_t>(w)] = "/tmp/echo_18j5_wp_" + std::to_string(w) + ".nc";
                            write_wp_nc(wp_paths[static_cast<size_t>(w)], core_xs[w], 45.0f);
                        }
                        const std::string wp_clr0 = "/tmp/echo_18j5_wp_clr0.nc";
                        write_wp_nc(wp_clr0, -1, -99.0f); // Clear-air at t=0

                        echo::io::LatentHeatingIAUConfig lcfg_wp{};
                        lcfg_wp.duration_s = 3600.0;
                        lcfg_wp.tukey_frac = 0.0; // Constant envelope to isolate waypoint C^0 continuity cleanly
                        lcfg_wp.max_cum_dth_k = 0.95;
                        lcfg_wp.enable_clear_air_suppress = false;
                        lcfg_wp.enable_stratiform_maint = false;

                        std::vector<std::pair<double, std::string>> wps;
                        for (int w = 0; w < 5; ++w) wps.emplace_back(900.0 * w, wp_paths[static_cast<size_t>(w)]);

                        echo::io::RadarLatentHeatingIAU lh_wp;
                        const bool ok_wp_init = lh_wp.init_waypoints(wps, wgrid, lcfg_wp);
                        const void* p0_init = lh_wp.dbz_view().data();
                        const void* p1_init = lh_wp.dbz_end_view().data();

                        echo::State st_wp(wcfg);
                        st_wp.init_moisture_from_ref(wref);
                        st_wp.sfc.init_defaults(290.0f, 290.0f);

                        // Also run legacy 2-slice (x0 -> x4) for comparison on intermediate column i=6
                        echo::io::RadarLatentHeatingIAU lh_leg2;
                        lh_leg2.init(wp_paths[0], wgrid, lcfg_wp);
                        lh_leg2.set_end_reflectivity(wp_paths[4], wgrid);
                        echo::State st_leg2(wcfg);
                        st_leg2.init_moisture_from_ref(wref);
                        st_leg2.sfc.init_defaults(290.0f, 290.0f);

                        bool ptr_stable = (p0_init != nullptr && p1_init != nullptr && p0_init != p1_init);
                        bool cum_mono_cap = true;
                        float prev_cum_x4 = 0.0f;
                        double dth_step_840 = 0.0, dth_step_900 = 0.0;
                        const int k_mid = 4, j_mid = 3;

                        for (int step = 0; step < 60; ++step) {
                            const double t_s = 60.0 * step;
                            auto h_th_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_wp.theta_p);
                            const double th_x4_pre = static_cast<double>(h_th_pre(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 4));

                            lh_wp.apply_step(t_s, 60.0, wgrid, wref, st_wp);
                            lh_leg2.apply_step(t_s, 60.0, wgrid, wref, st_leg2);

                            const void* pa = lh_wp.dbz_view().data();
                            const void* pb = lh_wp.dbz_end_view().data();
                            if (!((pa == p0_init && pb == p1_init) || (pa == p1_init && pb == p0_init))) {
                                ptr_stable = false;
                            }
                            auto h_th_post = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_wp.theta_p);
                            const double dth_x4 = static_cast<double>(h_th_post(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 4)) - th_x4_pre;
                            if (step == 14) dth_step_840 = dth_x4; // t = 840..900 s (just before :15 swap)
                            if (step == 15) dth_step_900 = dth_x4; // t = 900..960 s (just after :15 swap)

                            auto h_cum = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lh_wp.cum_dth_view());
                            const float cur_cum_x4 = h_cum(0, k_mid, j_mid, 4);
                            if (cur_cum_x4 + 1.0e-6f < prev_cum_x4 || cur_cum_x4 > static_cast<float>(lcfg_wp.max_cum_dth_k) + 1.0e-4f) {
                                cum_mono_cap = false;
                            }
                            prev_cum_x4 = cur_cum_x4;
                        }

                        auto h_th_wp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_wp.theta_p);
                        auto h_th_l2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_leg2.theta_p);
                        const double w_x4 = static_cast<double>(h_th_wp(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 4));
                        const double w_x6 = static_cast<double>(h_th_wp(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 6));
                        const double w_x8 = static_cast<double>(h_th_wp(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 8));
                        const double l2_x6 = static_cast<double>(h_th_l2(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 6));
                        const bool c0_cont = (dth_step_840 > 0.01 && dth_step_900 > 0.01 &&
                                              std::abs(dth_step_900 - dth_step_840) < 0.025);

                        // (c) Clear-air (-99 dBZ) at :00 + missing/corrupt :30 waypoint graceful bridge [:15, :45]
                        std::vector<std::pair<double, std::string>> wps_gap = {
                            {0.0, wp_clr0},
                            {900.0, wp_paths[1]},
                            {1800.0, "/tmp/echo_18j5_nonexistent_corrupt_30.nc"},
                            {2700.0, wp_paths[3]},
                            {3600.0, wp_paths[4]}
                        };
                        echo::io::RadarLatentHeatingIAU lh_gap;
                        const bool ok_gap_init = lh_gap.init_waypoints(wps_gap, wgrid, lcfg_wp);
                        echo::State st_gap(wcfg);
                        st_gap.init_moisture_from_ref(wref);
                        st_gap.sfc.init_defaults(290.0f, 290.0f);
                        bool gap_finite = true;
                        for (int step = 0; step < 60; ++step) {
                            lh_gap.apply_step(60.0 * step, 60.0, wgrid, wref, st_gap);
                        }
                        auto h_th_gap = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_gap.theta_p);
                        for (size_t idx = 0; idx < h_th_gap.size(); ++idx) {
                            if (!std::isfinite(static_cast<double>(h_th_gap.data()[idx]))) gap_finite = false;
                        }
                        const double gap_x4 = static_cast<double>(h_th_gap(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 4));
                        const double gap_x8 = static_cast<double>(h_th_gap(0, k_mid, wcfg.ng + j_mid, wcfg.ng + 8));

                        for (const auto& p : wp_paths) std::remove(p.c_str());
                        std::remove(wp_clr0.c_str());

                        check(mf_ok && ok_wp_init && lh_wp.num_waypoints() == 5u &&
                              lh_wp.num_waypoint_swaps() == 3 && ptr_stable && cum_mono_cap && c0_cont &&
                              w_x4 > 0.20 && w_x6 > 0.20 && w_x8 > 0.20 && l2_x6 < 1.0e-3 &&
                              ok_gap_init && gap_finite && lh_gap.num_waypoint_swaps() == 2 &&
                              gap_x4 > 0.20 && gap_x8 > 0.20,
                              "(18J-5): 15-min MRMS LH-IAU waypoints (manifest parsing, 5-wp storm tracking, 0-realloc ptr reuse, C^0 continuity & missing-:30/clear-:00 bridge)");
                    }

                    // 18J-6. bin_radar_dbz_to_echo_grid best_dz<=1200m guard & 3M P3 reflectivity sync in LH-IAU clear-air suppression
                    {
                        echo::GridConfig rcfg_3m{};
                        rcfg_3m.nx = 6; rcfg_3m.ny = 6; rcfg_3m.nz = 4; rcfg_3m.ng = 3; rcfg_3m.n_ens = 1;
                        rcfg_3m.dx = 2000.0; rcfg_3m.dy = 2000.0; rcfg_3m.z_top = 12000.0; // dz = 3000 m: z_s = 1500, 4500, 7500, 10500 m
                        rcfg_3m.ref_lat = 35.0; rcfg_3m.ref_lon = -97.0;
                        echo::Grid rgrid(rcfg_3m);
                        echo::ReferenceState rref(rgrid);
                        rref.init_constant_N(rgrid, 290.0, 0.01);
                        auto h_la_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rgrid.lat);
                        auto h_lo_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rgrid.lon);

                        // Radar level at z = 3000 m is exactly 1500 m (> 1200 m!) from both k=0 (1500 m) and k=1 (4500 m)
                        const std::string far_nc = "/tmp/echo_18j6_far_z.nc";
                        {
                            int ncid = -1;
                            nc_create(far_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                            int dz, dy, dx;
                            nc_def_dim(ncid, "z", 1, &dz);
                            nc_def_dim(ncid, "y", rcfg_3m.ny, &dy);
                            nc_def_dim(ncid, "x", rcfg_3m.nx, &dx);
                            int d3[3] = {dz, dy, dx};
                            int vz, vla, vlo, vdbz;
                            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                            nc_def_var(ncid, "lat", NC_FLOAT, 1, &dy, &vla);
                            nc_def_var(ncid, "lon", NC_FLOAT, 1, &dx, &vlo);
                            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                            nc_enddef(ncid);
                            float zv = 3000.0f;
                            std::vector<float> lav(static_cast<size_t>(rcfg_3m.ny)), lov(static_cast<size_t>(rcfg_3m.nx));
                            for (int j = 0; j < rcfg_3m.ny; ++j) lav[static_cast<size_t>(j)] = static_cast<float>(h_la_r(rcfg_3m.ng + j, rcfg_3m.ng));
                            for (int i = 0; i < rcfg_3m.nx; ++i) lov[static_cast<size_t>(i)] = static_cast<float>(h_lo_r(rcfg_3m.ng, rcfg_3m.ng + i));
                            std::vector<float> dbzv(static_cast<size_t>(rcfg_3m.ny * rcfg_3m.nx), 45.0f);
                            nc_put_var_float(ncid, vz, &zv);
                            nc_put_var_float(ncid, vla, lav.data());
                            nc_put_var_float(ncid, vlo, lov.data());
                            nc_put_var_float(ncid, vdbz, dbzv.data());
                            nc_close(ncid);
                        }
                        echo::io::RadarLatentHeatingIAU lh_far;
                        echo::io::LatentHeatingIAUConfig lc_far{};
                        lc_far.enable_clear_air_suppress = false;
                        const bool far_ok = lh_far.init(far_nc, rgrid, lc_far);
                        std::remove(far_nc.c_str());

                        // 3M P3 clear-air suppression: elevated 3M zi1 pushes Ze_3M > 15 dBZ even when 2M Ze < 15 dBZ
                        echo::GridConfig m3cfg{};
                        m3cfg.nx = 6; m3cfg.ny = 6; m3cfg.nz = 8; m3cfg.ng = 3; m3cfg.n_ens = 1;
                        m3cfg.dx = 2000.0; m3cfg.dy = 2000.0; m3cfg.z_top = 8000.0;
                        m3cfg.ref_lat = 35.0; m3cfg.ref_lon = -97.0;
                        echo::Grid m3grid(m3cfg);
                        echo::ReferenceState m3ref(m3grid);
                        m3ref.init_constant_N(m3grid, 280.0, 0.01);
                        auto h_zs3 = m3grid.host_z_s();
                        auto h_la3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, m3grid.lat);
                        auto h_lo3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, m3grid.lon);

                        const std::string clr_nc = "/tmp/echo_18j6_clr3m.nc";
                        {
                            int ncid = -1;
                            nc_create(clr_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                            int dz, dy, dx;
                            nc_def_dim(ncid, "z", m3cfg.nz, &dz);
                            nc_def_dim(ncid, "y", m3cfg.ny, &dy);
                            nc_def_dim(ncid, "x", m3cfg.nx, &dx);
                            int d3[3] = {dz, dy, dx};
                            int vz, vla, vlo, vdbz;
                            nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                            nc_def_var(ncid, "lat", NC_FLOAT, 1, &dy, &vla);
                            nc_def_var(ncid, "lon", NC_FLOAT, 1, &dx, &vlo);
                            nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                            nc_enddef(ncid);
                            std::vector<float> zv(static_cast<size_t>(m3cfg.nz)), lav(static_cast<size_t>(m3cfg.ny)), lov(static_cast<size_t>(m3cfg.nx));
                            for (int k = 0; k < m3cfg.nz; ++k) zv[static_cast<size_t>(k)] = static_cast<float>(h_zs3(k, m3cfg.ng, m3cfg.ng));
                            for (int j = 0; j < m3cfg.ny; ++j) lav[static_cast<size_t>(j)] = static_cast<float>(h_la3(m3cfg.ng + j, m3cfg.ng));
                            for (int i = 0; i < m3cfg.nx; ++i) lov[static_cast<size_t>(i)] = static_cast<float>(h_lo3(m3cfg.ng, m3cfg.ng + i));
                            std::vector<float> dbzv(static_cast<size_t>(m3cfg.nz * m3cfg.ny * m3cfg.nx), 0.0f);
                            nc_put_var_float(ncid, vz, zv.data());
                            nc_put_var_float(ncid, vla, lav.data());
                            nc_put_var_float(ncid, vlo, lov.data());
                            nc_put_var_float(ncid, vdbz, dbzv.data());
                            nc_close(ncid);
                        }

                        // 3M P3 clear-air suppression: identical (qi, qir, bir, ni) with narrow vs broad 3M zi1
                        // proves lh_iau_apply_kernel_gpu uses compute_p3_ice_ze_3mom_mm6_m3 (narrow stays <15 dBZ,
                        // broad exceeds >15 dBZ and dries qv cleanly!)
                        auto make_3m_state = [&](float zi_val) {
                            echo::State s(m3cfg);
                            s.allocate_p3_3mom();
                            s.init_moisture_from_ref(m3ref);
                            s.sfc.init_defaults(280.0f, 280.0f);
                            const int k_ice = 2; // z = 2500 m AGL (>= 1500 m clear-air floor)
                            auto h_pb  = m3ref.host_pi_bar();
                            auto h_tb  = m3ref.host_theta_bar();
                            auto h_qv  = Kokkos::create_mirror_view(s.qv);
                            auto h_qi  = Kokkos::create_mirror_view(s.qi);
                            auto h_qir = Kokkos::create_mirror_view(s.qir);
                            auto h_bir = Kokkos::create_mirror_view(s.bir);
                            auto h_ni  = Kokkos::create_mirror_view(s.ni);
                            auto h_zi  = Kokkos::create_mirror_view(s.zi1);
                            const double pk = static_cast<double>(h_pb(k_ice, m3cfg.ng, m3cfg.ng));
                            const double Tk = static_cast<double>(h_tb(k_ice, m3cfg.ng, m3cfg.ng)) * pk;
                            const double pp = double(echo::phys::p0) * std::pow(pk, double(echo::phys::cp) / double(echo::phys::Rd));
                            const double es = 611.2 * std::exp(17.67 * (Tk - 273.15) / std::max(30.0, Tk - 29.65));
                            const double qs = 0.622 * es / std::max(100.0, pp - es);
                            const float qi_v  = 4.0e-4f;
                            const float qir_v = 0.85f * qi_v;
                            const float bir_v = qir_v / 700.0f;
                            const float ni_v  = 2.0e4f;
                            for (int j = 0; j < m3cfg.ny_tot(); ++j) {
                                for (int i = 0; i < m3cfg.nx_tot(); ++i) {
                                    h_qv(0, k_ice, j, i)  = static_cast<echo::Real>(0.96 * qs);
                                    h_qi(0, k_ice, j, i)  = echo::StorageReal(qi_v);
                                    h_qir(0, k_ice, j, i) = echo::StorageReal(qir_v);
                                    h_bir(0, k_ice, j, i) = echo::StorageReal(bir_v);
                                    h_ni(0, k_ice, j, i)  = echo::StorageReal(ni_v);
                                    h_zi(0, k_ice, j, i)  = echo::StorageReal(zi_val);
                                }
                            }
                            Kokkos::deep_copy(s.qv,  h_qv);
                            Kokkos::deep_copy(s.qi,  h_qi);
                            Kokkos::deep_copy(s.qir, h_qir);
                            Kokkos::deep_copy(s.bir, h_bir);
                            Kokkos::deep_copy(s.ni,  h_ni);
                            Kokkos::deep_copy(s.zi1, h_zi);
                            return s;
                        };
                        const int k_ice = 2;
                        echo::State st_3m_narrow = make_3m_state(1.0e-20f); // Clamped to min 1.793*n_d6 -> <15 dBZ
                        echo::State st_3m_broad  = make_3m_state(1.0e-12f); // Clamped to max 20.0*n_d6  -> >20 dBZ
                        double qv_pre_n = 0.0, qv_pre_b = 0.0;
                        {
                            auto hqn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_3m_narrow.qv);
                            auto hqb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_3m_broad.qv);
                            qv_pre_n = static_cast<double>(hqn(0, k_ice, m3cfg.ng + 3, m3cfg.ng + 3));
                            qv_pre_b = static_cast<double>(hqb(0, k_ice, m3cfg.ng + 3, m3cfg.ng + 3));
                        }

                        echo::io::RadarLatentHeatingIAU lh_3m;
                        echo::io::LatentHeatingIAUConfig lc_3m{};
                        lc_3m.duration_s = 900.0;
                        lc_3m.tukey_frac = 0.0;
                        lc_3m.enable_clear_air_suppress = true;
                        lc_3m.clear_air_mod_min_dbz = 15.0;
                        const bool ok_3m_init = lh_3m.init(clr_nc, m3grid, lc_3m);
                        std::remove(clr_nc.c_str());
                        for (int stp = 0; stp < 5; ++stp) {
                            lh_3m.apply_step(60.0 * stp, 60.0, m3grid, m3ref, st_3m_narrow);
                            lh_3m.apply_step(60.0 * stp, 60.0, m3grid, m3ref, st_3m_broad);
                        }
                        auto h_qv_post_n = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_3m_narrow.qv);
                        auto h_qv_post_b = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_3m_broad.qv);
                        const double qv_post_n = static_cast<double>(h_qv_post_n(0, k_ice, m3cfg.ng + 3, m3cfg.ng + 3));
                        const double qv_post_b = static_cast<double>(h_qv_post_b(0, k_ice, m3cfg.ng + 3, m3cfg.ng + 3));

                        const bool j6_ok = (far_ok && !lh_far.is_active() && lh_far.num_echo_cells() == 0 &&
                                            ok_3m_init &&
                                            std::abs(qv_post_n - qv_pre_n) < 1.0e-12 &&
                                            qv_post_b < qv_pre_b - 5.0e-5);
                        if (!j6_ok) {
                            std::cout << std::scientific << "  [18J-6 diag] far_ok=" << far_ok
                                      << ", far_act=" << lh_far.is_active()
                                      << ", far_cells=" << lh_far.num_echo_cells()
                                      << ", ok_3m_init=" << ok_3m_init
                                      << ", qv_n=(" << qv_pre_n << "->" << qv_post_n << ")"
                                      << ", qv_b=(" << qv_pre_b << "->" << qv_post_b << ")\n" << std::fixed;
                        }
                        check(j6_ok,
                              "(18J-6): bin_radar_dbz_to_echo_grid rejects >1200m vertical gap & LH-IAU clear-air suppression syncs 3M P3 reflectivity");
                    }

                    // ------------------------------------------------------------------
                    // Test 19A: 2-Pass Multi-Scale Cascade End-to-End (Pass 1 + FGAT Shift + Pass 2 + StaticSfcVarCache)
                    // ------------------------------------------------------------------
                    {
                        echo::GridConfig ccfg;
                        ccfg.nx = 10; ccfg.ny = 10; ccfg.nz = 28; ccfg.n_ens = 1; ccfg.ng = 1;
                        ccfg.dx = 4000.0; ccfg.dy = 4000.0; ccfg.z_top = 11200.0;
                        echo::Grid cgrid(ccfg);
                        echo::ReferenceState cref(cgrid);
                        cref.init_constant_N(cgrid, 290.0, 0.01);
                        echo::State cstate(ccfg);
                        cstate.sfc.init_defaults(288.0f, 288.0f);
                        auto h_clm = Kokkos::create_mirror_view(cstate.sfc.land_mask);
                        Kokkos::deep_copy(h_clm, echo::Real(1.0));
                        Kokkos::deep_copy(cstate.sfc.land_mask, h_clm);

                        auto h_czs = cgrid.host_z_s();
                        auto h_cpb = cref.host_pi_bar();
                        std::vector<echo::da::Observation> cobs;
                        // 1. Synoptic Psfc obs at exact z_s(0) (Pass 1 ONLY — must be filtered out of Pass 2!)
                        {
                            echo::da::Observation op{};
                            op.x_m = static_cast<echo::Real>(5.5 * ccfg.dx);
                            op.y_m = static_cast<echo::Real>(5.5 * ccfg.dy);
                            op.z_m = static_cast<echo::Real>(h_czs(0, ccfg.ng + 5, ccfg.ng + 5));
                            op.type = static_cast<int>(echo::da::ObsType::Psfc);
                            const double p0_bg = double(echo::phys::p0) *
                                std::pow(static_cast<double>(h_cpb(0, ccfg.ng + 5, ccfg.ng + 5)),
                                         double(echo::phys::cp) / double(echo::phys::Rd));
                            op.value = static_cast<echo::Real>(p0_bg + 120.0);
                            op.error_std = 100.0f;
                            op.land_mask = 1.0f;
                            cobs.push_back(op);
                        }
                        // 2. Surface T2m obs (Pass 1 variance-split + Pass 2 residual)
                        {
                            echo::da::Observation ot{};
                            ot.x_m = static_cast<echo::Real>(4.5 * ccfg.dx);
                            ot.y_m = static_cast<echo::Real>(4.5 * ccfg.dy);
                            ot.z_m = 2.0f;
                            ot.type = static_cast<int>(echo::da::ObsType::T2m);
                            ot.value = 291.5f;
                            ot.error_std = 1.0f;
                            ot.land_mask = 1.0f;
                            cobs.push_back(ot);
                        }
                        // 3. Lower-trop U3D obs (z_agl ~ 1200 m -> Pass 1 + Pass 2)
                        {
                            echo::da::Observation ou{};
                            ou.x_m = static_cast<echo::Real>(4.5 * ccfg.dx);
                            ou.y_m = static_cast<echo::Real>(4.5 * ccfg.dy);
                            ou.z_m = static_cast<echo::Real>(h_czs(3, ccfg.ng + 4, ccfg.ng + 4));
                            ou.type = static_cast<int>(echo::da::ObsType::U3D);
                            ou.value = 5.0f;
                            ou.error_std = 1.5f;
                            ou.land_mask = 1.0f;
                            cobs.push_back(ou);
                        }
                        // 4. Upper-level U3D obs (z_agl > 4500 m, below sponge -> Pass 1 ONLY!)
                        {
                            echo::da::Observation ohi{};
                            ohi.x_m = static_cast<echo::Real>(5.5 * ccfg.dx);
                            ohi.y_m = static_cast<echo::Real>(5.5 * ccfg.dy);
                            ohi.z_m = static_cast<echo::Real>(h_czs(16, ccfg.ng + 5, ccfg.ng + 5));
                            ohi.type = static_cast<int>(echo::da::ObsType::U3D);
                            ohi.value = 12.0f;
                            ohi.error_std = 2.0f;
                            ohi.land_mask = 1.0f;
                            cobs.push_back(ohi);
                        }
                        // 5. High-level AMV obs (excluded from Pass 2 even if lower!)
                        {
                            echo::da::Observation oamv{};
                            oamv.x_m = static_cast<echo::Real>(3.5 * ccfg.dx);
                            oamv.y_m = static_cast<echo::Real>(3.5 * ccfg.dy);
                            oamv.z_m = static_cast<echo::Real>(h_czs(4, ccfg.ng + 3, ccfg.ng + 3));
                            oamv.type = static_cast<int>(echo::da::ObsType::V3D);
                            oamv.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesAMV);
                            oamv.value = -3.0f;
                            oamv.error_std = 2.0f;
                            oamv.land_mask = 1.0f;
                            cobs.push_back(oamv);
                        }

                        echo::io::MultiscaleCascadeConfig mcfg{};
                        echo::io::Balanced3DVarConfig base_vcfg{};
                        base_vcfg.enable_amv_meso_qc = false;

                        auto traj_fg = echo::io::evaluate_obs_trajectory_snapshot(cgrid, cref, cstate, cobs);
                        auto eval_b  = echo::io::evaluate_obs_trajectory_snapshot(cgrid, cref, cstate, traj_fg.obs_host);
                        auto traj_p1 = traj_fg;
                        traj_p1.obs_host = echo::io::prepare_pass1_variance_split_obs(
                            cgrid, cref, cstate, traj_fg.obs_host, base_vcfg, mcfg, /*is_fgat=*/true);

                        echo::io::StaticSfcVarCache cache_p1, cache_p2;
                        auto vcfg_p1 = echo::io::make_pass1_cascade_config(base_vcfg, mcfg);
                        vcfg_p1.sfc_var_cache = &cache_p1;
                        echo::io::Balanced3DVarStats st_p1{};
                        const int n_p1 = echo::io::apply_balanced_3dvar_deterministic(
                            cgrid, cref, cobs, cstate, nullptr, vcfg_p1, &st_p1,
                            nullptr, nullptr, nullptr, &traj_p1, nullptr);

                        auto h_t2_after_p1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cstate.sfc.t2m);
                        const double t2_p1 = static_cast<double>(h_t2_after_p1(0, ccfg.ng + 4, ccfg.ng + 4));

                        auto eval_a = echo::io::evaluate_obs_trajectory_snapshot(cgrid, cref, cstate, traj_fg.obs_host);
                        echo::da::EnsembleObsTrajectory traj_p2;
                        const bool ok_p2_traj = echo::io::build_pass2_shifted_fgat_trajectory(
                            cgrid, traj_fg, eval_b, eval_a, traj_p2, mcfg);

                        auto vcfg_p2 = echo::io::make_pass2_cascade_config(base_vcfg, mcfg);
                        vcfg_p2.sfc_var_cache = &cache_p2;
                        echo::io::Balanced3DVarStats st_p2{};
                        const int n_p2 = echo::io::apply_balanced_3dvar_deterministic(
                            cgrid, cref, traj_p2.obs_host, cstate, nullptr, vcfg_p2, &st_p2,
                            nullptr, nullptr, nullptr, &traj_p2, nullptr);
                        // Second Pass 2 call verifies StaticSfcVarCache hit on 22 km surface kernel
                        const int n_p2_2 = echo::io::apply_balanced_3dvar_deterministic(
                            cgrid, cref, traj_p2.obs_host, cstate, nullptr, vcfg_p2, nullptr,
                            nullptr, nullptr, nullptr, &traj_p2, nullptr);
                        auto h_t2_after_p2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cstate.sfc.t2m);
                        const double t2_p2 = static_cast<double>(h_t2_after_p2(0, ccfg.ng + 4, ccfg.ng + 4));

                        cache_p1.reset();
                        cache_p2.reset();

                        const bool ok_19a = (n_p1 == 5 && ok_p2_traj && traj_p2.n_obs == 2 &&
                                             n_p2 == 2 && n_p2_2 == 2 &&
                                             st_p2.n_psfc_used == 0 && st_p2.n_sfc_used == 1 && st_p2.n_ua_used == 1 &&
                                             t2_p1 > 288.5 && t2_p2 > t2_p1 && t2_p2 < 291.5 &&
                                             !cache_p1.valid && !cache_p2.valid);
                        check(ok_19a,
                              "(19A): 2-pass multiscale cascade end-to-end (FGAT shift, Pass 2 filter, stability Lz, cache reset)");
                    }

                    // ------------------------------------------------------------------
                    // Test 19B: 30-min rapid_refresh & ecmwf_ens_nc manifest parsing + scaling
                    // ------------------------------------------------------------------
                    {
                        const std::string rr_json = "/tmp/test_echo_rr_manifest.json";
                        {
                            std::ofstream ofs(rr_json);
                            ofs << "{\n"
                                << "  \"rapid_refresh_final_hour\": true,\n"
                                << "  \"ecmwf_ens_nc\": \"/data/echo_ecmwf_ens_coarse.nc\",\n"
                                << "  \"ecmwf_ens_members\": 24,\n"
                                << "  \"ecmwf_ens_stride\": 10,\n"
                                << "  \"legs\": [\n"
                                << "    {\"duration_min\": 60.0, \"obs_csv\": \"obs1.csv\", \"use_fgat\": true},\n"
                                << "    {\"duration_min\": 30.0, \"obs_csv\": \"obs230.csv\", \"rapid_refresh\": true, \"use_fgat\": true},\n"
                                << "    {\"duration_min\": 30.0, \"obs_csv\": \"obs300.csv\", \"rapid_refresh\": true, \"use_fgat\": true}\n"
                                << "  ]\n"
                                << "}\n";
                        }
                        std::vector<echo::io::BoostLegConfig> rr_legs;
                        echo::io::BoostManifestMeta rr_meta{};
                        const bool parsed_rr = echo::io::load_boost_manifest(rr_json, rr_legs, &rr_meta);
                        std::remove(rr_json.c_str());

                        // Also test fallback alias "ecmwf_ens_path" and v1 manifest backward compatibility
                        const std::string v1_json = "/tmp/test_echo_v1_manifest.json";
                        {
                            std::ofstream ofs(v1_json);
                            ofs << "{\"ecmwf_ens_path\": \"/alt/ens.nc\", \"legs\": [{\"duration_min\": 60.0, \"obs_csv\": \"o.csv\"}]}\n";
                        }
                        std::vector<echo::io::BoostLegConfig> v1_legs;
                        echo::io::BoostManifestMeta v1_meta{};
                        const bool parsed_v1 = echo::io::load_boost_manifest(v1_json, v1_legs, &v1_meta);
                        std::remove(v1_json.c_str());

                        const auto sc_std = (rr_legs.size() == 3u)
                            ? echo::io::compute_rapid_refresh_scale(rr_legs[0]) : echo::io::RapidRefreshScale{};
                        const auto sc_rr  = (rr_legs.size() == 3u)
                            ? echo::io::compute_rapid_refresh_scale(rr_legs[1]) : echo::io::RapidRefreshScale{};

                        const bool ok_19b = (parsed_rr && rr_legs.size() == 3u &&
                                             rr_meta.rapid_refresh_final_hour &&
                                             rr_meta.ecmwf_ens_path == "/data/echo_ecmwf_ens_coarse.nc" &&
                                             rr_meta.ecmwf_ens_members == 24 &&
                                             rr_meta.ecmwf_ens_stride == 10 &&
                                             !rr_legs[0].rapid_refresh && rr_legs[1].rapid_refresh && rr_legs[2].rapid_refresh &&
                                             !sc_std.is_rapid_refresh && std::abs(sc_std.lh_iau_dth_scale - 1.0) < 1e-12 &&
                                             std::abs(sc_std.mrms_interm_weight - 0.55) < 1e-12 &&
                                             sc_rr.is_rapid_refresh && std::abs(sc_rr.lh_iau_dth_scale - 0.5) < 1e-12 &&
                                             std::abs(sc_rr.fgat_b_var_scale - std::sqrt(0.5)) < 1e-12 &&
                                             std::abs(sc_rr.mrms_interm_weight - 0.40) < 1e-12 &&
                                             parsed_v1 && v1_legs.size() == 1u &&
                                             !v1_legs[0].rapid_refresh &&
                                             v1_meta.ecmwf_ens_path == "/alt/ens.nc");
                        check(ok_19b,
                              "(19B): 30-min rapid_refresh & ecmwf_ens_nc/ecmwf_ens_path manifest parsing and scaling");
                    }

                    // ------------------------------------------------------------------
                    // Test 19C: CloudDA-Before-Pass2 Ordering & Nocturnal CaLDAS Consistency
                    // ------------------------------------------------------------------
                    {
                        echo::GridConfig kcfg;
                        kcfg.nx = 8; kcfg.ny = 8; kcfg.nz = 16; kcfg.n_ens = 1; kcfg.ng = 1;
                        kcfg.dx = 4000.0; kcfg.dy = 4000.0; kcfg.z_top = 8000.0;
                        echo::Grid kgrid(kcfg);
                        echo::ReferenceState kref(kgrid);
                        kref.init_constant_N(kgrid, 290.0, 0.01);
                        echo::State kstate(kcfg);
                        kstate.sfc.init_defaults(285.0f, 285.0f);

                        // Seed a spurious low-level cloud layer (qc > 0) + ventilated nocturnal winds (u10=6 m/s, swd=0)
                        auto h_klm  = Kokkos::create_mirror_view(kstate.sfc.land_mask);
                        auto h_ku10 = Kokkos::create_mirror_view(kstate.sfc.u10m);
                        auto h_ksw  = Kokkos::create_mirror_view(kstate.sfc.sw_down);
                        auto h_kt2  = Kokkos::create_mirror_view(kstate.sfc.t2m);
                        auto h_kq2  = Kokkos::create_mirror_view(kstate.sfc.q2m);
                        auto h_kqc  = Kokkos::create_mirror_view(kstate.qc);
                        Kokkos::deep_copy(h_klm, echo::Real(1.0));
                        Kokkos::deep_copy(h_ku10, echo::Real(6.0));
                        Kokkos::deep_copy(h_ksw, echo::Real(0.0));
                        Kokkos::deep_copy(h_kt2, echo::Real(285.0));
                        Kokkos::deep_copy(h_kq2, echo::Real(0.008));
                        Kokkos::deep_copy(h_kqc, echo::StorageReal(0.0f));
                        for (int j = 0; j < kcfg.ny_tot(); ++j)
                            for (int i = 0; i < kcfg.nx_tot(); ++i)
                                h_kqc(0, 2, j, i) = echo::StorageReal(0.0008f);
                        Kokkos::deep_copy(kstate.sfc.land_mask, h_klm);
                        Kokkos::deep_copy(kstate.sfc.u10m, h_ku10);
                        Kokkos::deep_copy(kstate.sfc.sw_down, h_ksw);
                        Kokkos::deep_copy(kstate.sfc.t2m, h_kt2);
                        Kokkos::deep_copy(kstate.sfc.q2m, h_kq2);
                        Kokkos::deep_copy(kstate.qc, h_kqc);

                        // Observations: clear-sky ClrSky obs + warmer/drier nocturnal screen obs (dT2 > 0, dQ2 < 0)
                        std::vector<echo::da::Observation> kobs;
                        echo::da::Observation o_clr{};
                        o_clr.x_m = static_cast<echo::Real>(4.5 * kcfg.dx);
                        o_clr.y_m = static_cast<echo::Real>(4.5 * kcfg.dy);
                        o_clr.z_m = 0.0f;
                        o_clr.type = static_cast<int>(echo::da::ObsType::ClrSky);
                        o_clr.value = 1.0f;
                        o_clr.error_std = 1.0f;
                        o_clr.land_mask = 1.0f;
                        kobs.push_back(o_clr);

                        echo::da::Observation o_t2 = o_clr;
                        o_t2.type = static_cast<int>(echo::da::ObsType::T2m);
                        o_t2.value = 288.0f; // +3.0 K
                        o_t2.error_std = 0.8f;
                        kobs.push_back(o_t2);

                        echo::da::Observation o_q2 = o_clr;
                        o_q2.type = static_cast<int>(echo::da::ObsType::Q2m);
                        o_q2.value = 0.0055f; // -2.5 g/kg (anti-correlated Bowen sign!)
                        o_q2.error_std = 0.0005f;
                        kobs.push_back(o_q2);

                        echo::io::MultiscaleCascadeConfig mcfg{};
                        echo::io::Balanced3DVarConfig base{};
                        base.enable_amv_meso_qc = false;
                        // 1. Pass 1
                        auto p1_cfg = echo::io::make_pass1_cascade_config(base, mcfg);
                        auto p1_obs = echo::io::prepare_pass1_variance_split_obs(kgrid, kref, kstate, kobs, base, mcfg, false);
                        echo::io::apply_balanced_3dvar_deterministic(kgrid, kref, p1_obs, kstate, nullptr, p1_cfg);
                        // 2. CloudDA BEFORE Pass 2: clears spurious cloud
                        echo::View2D<float> empty_ir;
                        echo::View2D<uint8_t> empty_echo;
                        auto cld_st = echo::io::apply_hrrr_cloud_analysis(kgrid, kref, kstate, empty_ir, empty_echo, kobs);
                        auto h_kqc_post = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, kstate.qc);
                        const float qc_after_cld = static_cast<float>(h_kqc_post(0, 2, kcfg.ng + 4, kcfg.ng + 4));
                        // 3. Pass 2 on cleared cloud state -> final T2m/Q2m self-consistent with analyzed cloud!
                        auto p2_cfg = echo::io::make_pass2_cascade_config(base, mcfg);
                        auto p2_obs = echo::io::filter_pass2_mesoscale_obs(kgrid, kobs, mcfg);
                        const int n_p2_k = echo::io::apply_balanced_3dvar_deterministic(kgrid, kref, p2_obs, kstate, nullptr, p2_cfg);
                        // 4. Single CaLDAS nocturnal check on total (T2m - 285, Q2m - 0.008)
                        echo::View3D<echo::Real> d_t2("t19c.dt2", 1, kcfg.ny, kcfg.nx);
                        echo::View3D<echo::Real> d_q2("t19c.dq2", 1, kcfg.ny, kcfg.nx);
                        auto h_dt2 = Kokkos::create_mirror_view(d_t2);
                        auto h_dq2 = Kokkos::create_mirror_view(d_q2);
                        auto h_t2f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, kstate.sfc.t2m);
                        auto h_q2f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, kstate.sfc.q2m);
                        for (int j = 0; j < kcfg.ny; ++j) {
                            for (int i = 0; i < kcfg.nx; ++i) {
                                h_dt2(0, j, i) = h_t2f(0, kcfg.ng + j, kcfg.ng + i) - echo::Real(285.0);
                                h_dq2(0, j, i) = h_q2f(0, kcfg.ng + j, kcfg.ng + i) - echo::Real(0.008);
                            }
                        }
                        Kokkos::deep_copy(d_t2, h_dt2);
                        Kokkos::deep_copy(d_q2, h_dq2);
                        echo::View3D<echo::Real> p1h_zero;
                        auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                            kgrid, kref, d_t2, d_q2, kstate, p1h_zero, echo::Real(0.10), echo::Real(0.36), -1, -1.0);

                        const double t2_fin = static_cast<double>(h_t2f(0, kcfg.ng + 4, kcfg.ng + 4));
                        const double q2_fin = static_cast<double>(h_q2f(0, kcfg.ng + 4, kcfg.ng + 4));
                        const bool ok_19c = (cld_st.n_metar_cleared_cols > 0 && qc_after_cld < 1.0e-5f &&
                                             n_p2_k == 2 && t2_fin > 286.5 && q2_fin < 0.0068 &&
                                             cst.n_noct_soil_cols > 0);
                        check(ok_19c,
                              "(19C): CloudDA-before-Pass2 clears spurious cloud prior to Pass 2 & nocturnal CaLDAS updates q_soil");
                    }
                }
}
#endif

}  // namespace echo_test_io
