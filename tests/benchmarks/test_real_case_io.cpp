#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/real_case_io.hpp"
#include "io/snapshot_writer.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace {

int g_fails = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "[PASS] " << msg << "\n";
    } else {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_fails;
    }
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
bool write_test_lbc(const std::string& path, const echo::Grid& grid, const echo::ReferenceState& ref) {
    const int nt = 3;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;
    int dt, dz, dy, dx;
    nc_def_dim(ncid, "time", nt, &dt);
    nc_def_dim(ncid, "z", nz, &dz);
    nc_def_dim(ncid, "y", ny, &dy);
    nc_def_dim(ncid, "x", nx, &dx);
    int d4[4] = {dt, dz, dy, dx};
    int vt, vu, vv, vth, vqv;
    nc_def_var(ncid, "time_s", NC_DOUBLE, 1, &dt, &vt);
    nc_def_var(ncid, "u", NC_FLOAT, 4, d4, &vu);
    nc_def_var(ncid, "v", NC_FLOAT, 4, d4, &vv);
    nc_def_var(ncid, "theta", NC_FLOAT, 4, d4, &vth);
    nc_def_var(ncid, "qv", NC_FLOAT, 4, d4, &vqv);
    nc_enddef(ncid);

    double times[3] = {0.0, 180.0, 360.0};
    nc_put_var_double(ncid, vt, times);

    auto h_thb = ref.host_theta_bar();
    size_t n4 = static_cast<size_t>(nt) * nz * ny * nx;
    std::vector<float> bu(n4), bv(n4, 0.0f), bth(n4), bqv(n4, 0.005f);
    for (int t = 0; t < nt; ++t) {
        float u_val = 8.0f + 2.0f * static_cast<float>(t);  // 8, 10, 12 m/s
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    size_t id = ((static_cast<size_t>(t) * nz + k) * ny + j) * nx + i;
                    bu[id]  = u_val;
                    bth[id] = static_cast<float>(h_thb(k, j + ng, i + ng));
                }
            }
        }
    }
    nc_put_var_float(ncid, vu, bu.data());
    nc_put_var_float(ncid, vv, bv.data());
    nc_put_var_float(ncid, vth, bth.data());
    nc_put_var_float(ncid, vqv, bqv.data());
    nc_close(ncid);
    return true;
}

bool write_test_fused_radar(const std::string& path, const echo::Grid& grid) {
    const int nz = 10, ny = 12, nx = 16;
    int ncid = -1;
    if (nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid) != NC_NOERR) return false;
    int dz, dy, dx;
    nc_def_dim(ncid, "z", nz, &dz);
    nc_def_dim(ncid, "y", ny, &dy);
    nc_def_dim(ncid, "x", nx, &dx);
    int d2[2] = {dy, dx};
    int d3[3] = {dz, dy, dx};
    int vz, vlat, vlon, vu, vv, vw, vsup, vdbz, vzdr, vkdp, vrho, vgoes;
    nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
    nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
    nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
    nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
    nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
    nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
    nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
    nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
    nc_def_var(ncid, "zdr", NC_FLOAT, 3, d3, &vzdr);
    nc_def_var(ncid, "kdp", NC_FLOAT, 3, d3, &vkdp);
    nc_def_var(ncid, "rhohv", NC_FLOAT, 3, d3, &vrho);
    nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vgoes);
    nc_enddef(ncid);

    std::vector<float> z_arr(nz);
    for (int k = 0; k < nz; ++k) z_arr[k] = 500.0f + 1000.0f * static_cast<float>(k);
    nc_put_var_float(ncid, vz, z_arr.data());

    std::vector<float> lat_arr(ny * nx), lon_arr(ny * nx);
    for (int j = 0; j < ny; ++j) {
        double yc = (-0.3 + 0.6 * j / (ny - 1.0)) * grid.cfg.ny * grid.cfg.dy;
        for (int i = 0; i < nx; ++i) {
            double xc = (-0.3 + 0.6 * i / (nx - 1.0)) * grid.cfg.nx * grid.cfg.dx;
            double la, lo, m, f;
            grid.proj.xy_to_latlon(xc, yc, la, lo, m, f);
            lat_arr[j * nx + i] = static_cast<float>(la);
            lon_arr[j * nx + i] = static_cast<float>(lo);
        }
    }
    nc_put_var_float(ncid, vlat, lat_arr.data());
    nc_put_var_float(ncid, vlon, lon_arr.data());

    size_t n3 = static_cast<size_t>(nz) * ny * nx;
    std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f), bsup(n3, 0.0f);
    std::vector<float> bdbz(n3, -9999.0f), bzdr(n3, 0.0f), bkdp(n3, 0.0f), brho(n3, 0.98f);
    std::vector<float> bgoes(static_cast<size_t>(ny) * nx, 285.0f);

    // South strip (j < 2): valid MRMS clear-air (-99 dBZ). West half warm clear (285 K), east half cold cloud (230 K).
    // North strip (j >= ny - 2): outside MRMS coverage (-9999 dBZ) with warm GOES (must NOT be dried!).
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < nx; ++i) {
            if (i >= nx / 2) bgoes[static_cast<size_t>(j) * nx + i] = 230.0f;
            for (int k = 0; k < nz; ++k) {
                bdbz[(static_cast<size_t>(k) * ny + j) * nx + i] = -99.0f;
            }
        }
    }

    // Populate a synthetic convective core in the center: half 2+ support, edge 1-dir, outer 0 null
    for (int k = 0; k < nz; ++k) {
        for (int j = 2; j < ny - 2; ++j) {
            for (int i = 3; i < nx - 3; ++i) {
                size_t id = (static_cast<size_t>(k) * ny + j) * nx + i;
                bool core = (j >= 4 && j <= ny - 5 && i >= 5 && i <= nx - 6);
                bsup[id] = core ? 2.0f : 1.0f;
                bu[id]   = 11.0f;
                bv[id]   = 2.0f;
                bw[id]   = core ? 6.5f : 1.0f;
                bdbz[id] = core ? 48.0f : 22.0f;
                bzdr[id] = (k < 3) ? 1.5f : 0.1f;
                bkdp[id] = (k < 3 && core) ? 1.8f : 0.05f;
                brho[id] = (k >= 3 && core) ? 0.90f : 0.98f;
            }
        }
    }
    nc_put_var_float(ncid, vu, bu.data());
    nc_put_var_float(ncid, vv, bv.data());
    nc_put_var_float(ncid, vw, bw.data());
    nc_put_var_float(ncid, vsup, bsup.data());
    nc_put_var_float(ncid, vdbz, bdbz.data());
    nc_put_var_float(ncid, vzdr, bzdr.data());
    nc_put_var_float(ncid, vkdp, bkdp.data());
    nc_put_var_float(ncid, vrho, brho.data());
    nc_put_var_float(ncid, vgoes, bgoes.data());
    nc_close(ncid);
    return true;
}
#endif

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== Phase 3 End-to-End Real-Case IO, LBC, Fused-Radar & Restart Gate ===\n";

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
        const std::string init_nc    = "/tmp/echo_p3_test_init.nc";
        const std::string lbc_nc     = "/tmp/echo_p3_test_lbc.nc";
        const std::string obs_csv    = "/tmp/echo_p3_test_obs.csv";
        const std::string radar_nc   = "/tmp/echo_p3_test_fused_radar.nc";
        const std::string fcst_nc    = "/tmp/echo_p3_test_forecast.nc";
        const std::string restart_nc = "/tmp/echo_p3_test_restart.nc";

        // 1. Construct a mini Great Lakes case, save echo_init.nc, and reload as 8-member ensemble
        echo::GridConfig cfg = echo::GridConfig::great_lakes_2km(1);
        cfg.nx = 24; cfg.ny = 20; cfg.nz = 24;
        cfg.dx = 4000.0; cfg.dy = 4000.0;
        cfg.z_top = 15000.0; cfg.dz_stretch = 1.6;

        echo::Grid g0(cfg);
        auto h_topo = Kokkos::create_mirror_view(g0.h_topo);
        for (int j = 0; j < cfg.ny_tot(); ++j)
            for (int i = 0; i < cfg.nx_tot(); ++i)
                h_topo(j, i) = (i > cfg.ng + 14) ? echo::Real(250.0) : echo::Real(80.0);
        g0.set_terrain(h_topo);

        echo::ReferenceState r0(g0);
        r0.init_constant_N(g0, 275.0, 0.01);
        echo::State s0(cfg);
        s0.init_moisture_from_ref(r0);
        Kokkos::deep_copy(s0.u, echo::Real(8.0));
        auto h_lm = Kokkos::create_mirror_view(s0.sfc.land_mask);
        auto h_sst = Kokkos::create_mirror_view(s0.sfc.sst);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                bool lake = (i >= cfg.ng + 6 && i <= cfg.ng + 13);
                h_lm(j, i)  = lake ? echo::Real(0.0) : echo::Real(1.0);
                h_sst(j, i) = lake ? echo::Real(282.0) : echo::Real(272.0);
            }
        }
        Kokkos::deep_copy(s0.sfc.land_mask, h_lm);
        Kokkos::deep_copy(s0.sfc.sst, h_sst);

        echo::io::CaseMetadata meta_w;
        meta_w.grid_cfg = cfg;
        meta_w.day_of_year = 335.0;
        meta_w.utc_hour = 12.0;
        meta_w.valid_time_utc = "2026-12-01T12:00:00Z";
        meta_w.source_model = "TEST_RDPS_WCPS";

        check(echo::io::write_init_netcdf(init_nc, meta_w, g0, r0, s0, 0), "write_init_netcdf succeeded");

        echo::io::CaseMetadata meta_r;
        std::unique_ptr<echo::Grid> grid;
        std::unique_ptr<echo::ReferenceState> ref;
        std::unique_ptr<echo::State> state;
        check(echo::io::load_init_netcdf(init_nc, 8, meta_r, grid, ref, state), "load_init_netcdf (n_ens=8) succeeded");
        check(grid->cfg.n_ens == 8 && grid->cfg.nx == 24 && grid->cfg.ny == 20 && grid->cfg.nz == 24,
              "Reloaded Grid dimensions & ensemble count exact");
        check(meta_r.source_model == "TEST_RDPS_WCPS", "Reloaded CaseMetadata global attributes exact");

        // 2. Test LBCStreamer interpolation at t = 90 s (exact midpoint between u=8 and u=10 -> u=9)
        check(write_test_lbc(lbc_nc, *grid, *ref), "Wrote 3-time echo_lbc.nc");
        echo::io::LBCStreamer lbc;
        check(lbc.open(lbc_nc, *grid) && lbc.num_times() == 3, "LBCStreamer opened 3 time levels");
        check(lbc.update(90.0, *ref, *state) && state->lbc.active, "LBCStreamer interpolated t=90 s");
        check(std::abs(state->lbc.u_tgt.host_eval(5, cfg.ng + 10, cfg.ng + 10) - 9.0f) < 1e-4f,
              "LBCStreamer linear time interpolation exact (u=9.0 m/s)");
        auto h_zs_t = grid->host_z_s();
        auto h_zw_t = grid->host_z_w();
        if (h_zs_t(0, cfg.ng + 10, cfg.ng + 10) - h_zw_t(0, cfg.ng + 10, cfg.ng + 10) < 160.0f) {
            float u0_lbc = state->lbc.u_tgt.host_eval(0, cfg.ng + 10, cfg.ng + 10);
            check(u0_lbc < 8.95f && u0_lbc >= 4.45f,
                  "LBCStreamer applied MOST log-layer anchoring at k=0");
        }

        // 3. Test SWOB + buoy CSV ingestion & holdout exclusion
        {
            std::ofstream f(obs_csv);
            f << "station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout\n";
            double la, lo, m, cf;
            grid->proj.xy_to_latlon(-10000.0, 0.0, la, lo, m, cf);
            f << "SWOB1," << la << "," << lo << ",2.0,T2m,274.5,0.8,1.0,0\n";
            grid->proj.xy_to_latlon(5000.0, 0.0, la, lo, m, cf);
            f << "BUOY1," << la << "," << lo << ",2.0,T2m,281.0,0.6,0.0,0\n";
            f << "HOLD1," << la << "," << lo << ",2.0,T2m,279.0,0.8,1.0,1\n";
            f << "OUT1,10.0,-120.0,2.0,T2m,295.0,0.8,1.0,0\n";
        }
        std::vector<echo::da::Observation> obs;
        int n_hold = 0;
        check(echo::io::load_obs_csv(obs_csv, *grid, obs, &n_hold), "load_obs_csv succeeded");
        check(obs.size() == 2 && n_hold == 1, "load_obs_csv filtered out-of-domain & 1 blind holdout station");

        // 4. Test backend-agnostic fused multi-radar CF-1.10 assimilation + dual-pol P3 nudging
        check(write_test_fused_radar(radar_nc, *grid), "Wrote synthetic fused multi-radar NetCDF-4");
        echo::io::FusedRadarConfig rcfg;
        rcfg.horiz_stride = 2;
        rcfg.vert_stride = 2;
        rcfg.nudge_weight = 0.5;

        size_t before_rad = obs.size();
        check(echo::io::load_fused_radar_obs(radar_nc, *grid, rcfg, obs), "load_fused_radar_obs succeeded");
        int n_w3d = 0, n_dbz = 0, n_tight = 0, n_wide = 0;
        for (size_t k = before_rad; k < obs.size(); ++k) {
            if (obs[k].type == static_cast<int>(echo::da::ObsType::W3D)) {
                ++n_w3d;
                if (obs[k].error_std < 2.5f) ++n_tight;
                else ++n_wide;
            }
            if (obs[k].type == static_cast<int>(echo::da::ObsType::RadarDBZ)) ++n_dbz;
        }
        check(n_w3d > 0 && n_dbz > 0 && n_tight > 0 && n_wide > 0,
              "Fused radar extracted support-weighted W3D (2+ & 1-dir) and RadarDBZ superobs");

        // Seed spurious cloud water everywhere to verify MRMS (-99 dBZ) + GOES (>260 K) clear-air drying
        Kokkos::deep_copy(state->qc, echo::Real(0.001f));
        check(echo::io::apply_fused_radar_nudging(radar_nc, *grid, *ref, rcfg, *state),
              "apply_fused_radar_nudging mapped dual-pol into P3 moments");
        auto d_nudge = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
        check(d_nudge.max_qr > 1e-4 && d_nudge.max_qi > 1e-4,
              "Dual-pol nudging populated both P3 rain (qr) and rimed ice (qi)");
        {
            auto h_qc_chk = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->qc);
            int n_dried_sw = 0, n_kept_se_cold = 0, n_kept_n_uncov = 0;
            for (int j = 0; j < grid->cfg.ny; ++j) {
                for (int i = 0; i < grid->cfg.nx; ++i) {
                    float qc_v = static_cast<float>(h_qc_chk(0, 1, j + cfg.ng, i + cfg.ng));
                    if (j < grid->cfg.ny / 3 && i < grid->cfg.nx / 2 && qc_v == 0.0f) ++n_dried_sw;
                    if (j < grid->cfg.ny / 3 && i >= grid->cfg.nx / 2 && qc_v > 5e-4f) ++n_kept_se_cold;
                    if (j >= (2 * grid->cfg.ny) / 3 && qc_v > 5e-4f) ++n_kept_n_uncov;
                }
            }
            check(n_dried_sw > 0 && n_kept_se_cold > 0 && n_kept_n_uncov > 0,
                  "MRMS+GOES clear-air dried warm clear-air only (preserved cold cloud & outside-MRMS)");
        }

        // 5. Run 8-member LETKF (with W3D + RadarDBZ + SWOB) + IAU + Dycore + CF-1.10 ForecastWriter
        echo::ensemble::StochasticEngine::add_ic_perturbations(*grid, *state, 0.8f, 1.0f, 0.0005f, 99ULL, 4);
        echo::da::hydrostatic_rebalance(*grid, *ref, *state);

        echo::da::LETKFConfig lcfg;
        lcfg.horiz_loc_m = 24000.0;
        lcfg.vert_loc_m = 3000.0;
        lcfg.assimilate_w = true;
        auto da_stats = echo::da::assimilate_letkf(*grid, *ref, lcfg, obs, *state);
        check(da_stats.assimilated_obs > 0 && std::isfinite(da_stats.posterior_rmse),
              "8-member LETKF assimilated combined SWOB/buoy + fused-radar (U3D/V3D/W3D/dBZ)");

        echo::ModelConfig mcfg;
        mcfg.dt = 10.0;
        mcfg.enable_turbulence = true;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_surface = true;
        mcfg.enable_radiation = true;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_sppt = true;
        mcfg.enable_skeb = true;

        echo::Dycore dycore(*grid, *ref, mcfg);
        echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
        echo::io::ForecastWriter writer;
        check(writer.create(fcst_nc, meta_r, *grid, *state, true), "ForecastWriter created CF-1.10 NetCDF-4");
        check(writer.append_step(0.0, *grid, *ref, *state, ens_diag), "ForecastWriter appended t=0");
        dycore.advance(*state, 6, mcfg.dt);
        check(writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag), "ForecastWriter appended t=60 s");
        writer.close();
        {
            int ncid_f = -1, vid_u5 = -1, vid_v5 = -1, vid_t2 = -1;
            int fill_mode = 0;
            float fv_u5 = 0.0f, fv_t2 = 0.0f;
            bool ok_meta = (nc_open(fcst_nc.c_str(), NC_NOWRITE, &ncid_f) == NC_NOERR &&
                            nc_inq_varid(ncid_f, "u500_mean", &vid_u5) == NC_NOERR &&
                            nc_inq_varid(ncid_f, "v500_mean", &vid_v5) == NC_NOERR &&
                            nc_inq_varid(ncid_f, "t2m_mean", &vid_t2) == NC_NOERR &&
                            nc_inq_var_fill(ncid_f, vid_u5, &fill_mode, &fv_u5) == NC_NOERR &&
                            nc_inq_var_fill(ncid_f, vid_t2, &fill_mode, &fv_t2) == NC_NOERR &&
                            fv_u5 == -999.0f && fv_t2 == -999.0f);
            if (ncid_f >= 0) nc_close(ncid_f);
            check(ok_meta, "ForecastWriter defined u500_mean/v500_mean and CF-1.10 _FillValue=-999.0f");
        }

        auto d_end = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
        check(std::isfinite(d_end.max_abs_w) && d_end.max_abs_w < 50.0,
              "Post-LETKF + LBC + full-physics forecast remained strictly stable");

        // 6. Verify bit-exact warm-cycling restart save/load
        check(echo::io::save_restart_netcdf(restart_nc, *grid, *state), "save_restart_netcdf succeeded");
        echo::State s_reloaded(grid->cfg);
        check(echo::io::load_restart_netcdf(restart_nc, *grid, s_reloaded), "load_restart_netcdf succeeded");
        auto hu1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->u);
        auto hu2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_reloaded.u);
        double max_diff = 0.0;
        for (int e = 0; e < grid->cfg.n_ens; ++e)
            for (int k = 0; k < grid->cfg.nz; ++k)
                for (int j = 0; j < grid->cfg.ny_tot(); ++j)
                    for (int i = 0; i <= grid->cfg.nx_tot(); ++i)
                        max_diff = std::max(max_diff, std::abs(static_cast<double>(hu1(e, k, j, i) - hu2(e, k, j, i))));
        check(max_diff == 0.0 && std::abs(s_reloaded.sim_time_s - state->sim_time_s) < 1e-9,
              "Warm-cycling restart round-trip is bit-exact");

        // 7. Verify single-GPU (n_ens=1) host-CPU Barnes/OI assimilation:
        //    (a) error reduction without overshoot, (b) gross outlier rejected, (c) 1500m elevation barrier blocks bleed
        {
            echo::GridConfig oi_cfg = cfg;
            oi_cfg.n_ens = 1;
            echo::Grid oi_grid(oi_cfg);
            auto h_topo_oi = Kokkos::create_mirror_view(oi_grid.h_topo);
            for (int j = 0; j < oi_cfg.ny_tot(); ++j) {
                for (int i = 0; i < oi_cfg.nx_tot(); ++i) {
                    // Valley (i < nx/2) at 0 m, mountain plateau (i >= nx/2) at 1500 m
                    h_topo_oi(j, i) = (i - oi_cfg.ng >= oi_cfg.nx / 2) ? echo::Real(1500.0) : echo::Real(0.0);
                }
            }
            oi_grid.set_terrain(h_topo_oi);
            echo::ReferenceState oi_ref(oi_grid);
            oi_ref.init_constant_N(oi_grid, 275.0, 0.01);
            echo::State oi_state(oi_cfg);
            Kokkos::deep_copy(oi_state.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(oi_state.sfc.t2m, echo::Real(275.0));
            Kokkos::deep_copy(oi_state.sfc.t_skin, echo::Real(275.0));
            Kokkos::deep_copy(oi_state.sfc.t_soil, echo::Real(275.0));

            const int i_val = oi_cfg.nx / 4;
            const int j_val = oi_cfg.ny / 2;
            const int i_mtn = (3 * oi_cfg.nx) / 4;
            std::vector<echo::da::Observation> oi_obs;
            // Valid valley obs (+4 K innovation -> expected +2.6 K = 0.65 * 4 K, zero overshoot)
            oi_obs.push_back({static_cast<echo::Real>((i_val + 0.5) * oi_cfg.dx),
                              static_cast<echo::Real>((j_val + 0.5) * oi_cfg.dy),
                              echo::Real(2.0), echo::Real(279.0), echo::Real(1.0), echo::Real(1.0),
                              static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            // Gross outlier (+25 K > 8 K QC limit) at mountain peak -> must be rejected!
            oi_obs.push_back({static_cast<echo::Real>((i_mtn + 0.5) * oi_cfg.dx),
                              static_cast<echo::Real>((j_val + 0.5) * oi_cfg.dy),
                              echo::Real(2.0), echo::Real(300.0), echo::Real(1.0), echo::Real(1.0),
                              static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});

            int n_oi = echo::io::apply_surface_obs_oi(oi_grid, oi_ref, oi_obs, oi_state);
            auto h_t2_oi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, oi_state.sfc.t2m);
            float t_val_after = static_cast<float>(h_t2_oi(0, j_val + oi_cfg.ng, i_val + oi_cfg.ng));
            float t_mtn_after = static_cast<float>(h_t2_oi(0, j_val + oi_cfg.ng, i_mtn + oi_cfg.ng));
            check(n_oi == 1, "SurfaceOI accepted 1 valid obs and rejected 1 gross outlier (+25 K)");
            check(t_val_after > 277.4f && t_val_after < 277.8f,
                  "SurfaceOI reduced valley T2m error cleanly without overshoot (275 -> ~277.6 K)");
            check(std::abs(t_mtn_after - 275.0f) < 1.0e-3f,
                  "SurfaceOI 1500m elevation barrier blocked valley-to-peak bleed");
        }

        std::remove(init_nc.c_str());
        std::remove(lbc_nc.c_str());
        std::remove(obs_csv.c_str());
        std::remove(radar_nc.c_str());
        std::remove(fcst_nc.c_str());
        std::remove(restart_nc.c_str());
#else
        std::cout << "[SKIP] NetCDF4 disabled; skipping Phase 3 NetCDF4 integration test.\n";
#endif
    }
    Kokkos::finalize();
    return (g_fails == 0) ? 0 : 1;
}
