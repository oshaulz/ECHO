#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/gale/gale_da.hpp"
#include "dynamics/gale/gale_helmholtz_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/real_case_io.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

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

        // 8. Wave 2 Skill Proofs: MRMS MSL, Surface-Relative GOES, Coastal SurfaceOI, Restart Ref Parity, GALE-DA MSL
        // 8A. MRMS 3D MSL height matching over h_topo = 2000 m (skip underground z < z_sfc + 50 m)
        {
            echo::GridConfig mcfg_g = cfg;
            mcfg_g.nx = 12; mcfg_g.ny = 12; mcfg_g.nz = 24; mcfg_g.n_ens = 1;
            echo::Grid mg(mcfg_g);
            auto h_ht = Kokkos::create_mirror_view(mg.h_topo);
            Kokkos::deep_copy(h_ht, echo::Real(2000.0));
            mg.set_terrain(h_ht);
            echo::ReferenceState mr(mg);
            mr.init_constant_N(mg, 285.0, 0.01);
            echo::State ms(mcfg_g);
            ms.init_moisture_from_ref(mr);
            Kokkos::deep_copy(ms.sfc.t_skin, echo::Real(280.0));

            const std::string msl_rad_nc = "/tmp/echo_w2_msl_radar.nc";
            {
                const int nz_r = 6, ny_r = 8, nx_r = 8;
                int ncid = -1;
                nc_create(msl_rad_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz, vzdr, vkdp, vrho, vgoes;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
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

                // Levels [1500 (underground!), 2500, 3500 (echo!), 4500, 5500, 6500] m MSL
                float z_arr[nz_r] = {1500.0f, 2500.0f, 3500.0f, 4500.0f, 5500.0f, 6500.0f};
                nc_put_var_float(ncid, vz, z_arr);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    double yc = (-0.4 + 0.8 * j / (ny_r - 1.0)) * mcfg_g.ny * mcfg_g.dy;
                    for (int i = 0; i < nx_r; ++i) {
                        double xc = (-0.4 + 0.8 * i / (nx_r - 1.0)) * mcfg_g.nx * mcfg_g.dx;
                        double la, lo, m, cf;
                        mg.proj.xy_to_latlon(xc, yc, la, lo, m, cf);
                        la_a[j * nx_r + i] = static_cast<float>(la);
                        lo_a[j * nx_r + i] = static_cast<float>(lo);
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f), bsup(n3, 0.0f);
                std::vector<float> bdbz(n3, -9999.0f), bzdr(n3, 0.0f), bkdp(n3, 0.0f), brho(n3, 0.98f);
                std::vector<float> bgoes(ny_r * nx_r, 230.0f);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        // Underground kr=0 (1500 m MSL < 2050 m) has huge 55 dBZ -> MUST be skipped!
                        bdbz[(0 * ny_r + j) * nx_r + i] = 55.0f;
                        // Elevated echo strictly at kr=2 (3500 m MSL = 1500 m AGL)
                        bdbz[(2 * ny_r + j) * nx_r + i] = 45.0f;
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
            }
            echo::io::FusedRadarConfig rcfg_msl;
            rcfg_msl.nudge_weight = 0.8;
            check(echo::io::apply_fused_radar_nudging(msl_rad_nc, mg, mr, rcfg_msl, ms),
                  "Wave 2 (8A): apply_fused_radar_nudging succeeded on 2000 m terrain");
            auto h_qr_m = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ms.qr);
            auto h_qi_m = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ms.qi);
            auto h_zs_m = mg.host_z_s();
            const int jc = mcfg_g.ng + mcfg_g.ny / 2, ic = mcfg_g.ng + mcfg_g.nx / 2;
            int k_peak = -1;
            double q_peak = 0.0;
            for (int k = 0; k < mcfg_g.nz; ++k) {
                double q_tot = static_cast<double>(h_qr_m(0, k, jc, ic) + h_qi_m(0, k, jc, ic));
                if (q_tot > q_peak) { q_peak = q_tot; k_peak = k; }
            }
            double z_peak_msl = (k_peak >= 0) ? static_cast<double>(h_zs_m(k_peak, jc, ic)) : -1.0;
            double q_k0 = static_cast<double>(h_qr_m(0, 0, jc, ic) + h_qi_m(0, 0, jc, ic));
            std::cout << std::fixed << std::setprecision(1)
                      << "  [8A] MRMS 3500 m MSL over 2000 m terrain: peak z_s=" << z_peak_msl
                      << " m MSL (q_peak=" << q_peak * 1000.0 << " g/kg), k=0 underground q=" << q_k0 * 1000.0 << " g/kg\n";
            check(q_peak > 1.0e-4 && std::abs(z_peak_msl - 3500.0) < 550.0 && q_k0 < 1.0e-6,
                  "Wave 2 (8A): MRMS 3500 m MSL echo placed at ~3500 m MSL (NOT 5500 m) and underground 1500 m skipped");
            std::remove(msl_rad_nc.c_str());
        }

        // 8B. Surface-relative GOES clear-air drying (cold 245 K snow + warm 278 K stratus + PBL <600 m qv preserved)
        {
            echo::GridConfig gcfg_g = cfg;
            gcfg_g.nx = 12; gcfg_g.ny = 12; gcfg_g.nz = 24; gcfg_g.n_ens = 1;
            echo::Grid gg(gcfg_g);
            echo::ReferenceState gr(gg);
            gr.init_constant_N(gg, 275.0, 0.01);
            echo::State gs(gcfg_g);
            Kokkos::deep_copy(gs.qc, echo::Real(0.001));
            auto h_ts = Kokkos::create_mirror_view(gs.sfc.t_skin);
            auto h_qv = Kokkos::create_mirror_view(gs.qv);
            auto h_thb = gr.host_theta_bar();
            auto h_pib = gr.host_pi_bar();
            auto h_zs  = gg.host_z_s();
            for (int j = 0; j < gcfg_g.ny_tot(); ++j) {
                for (int i = 0; i < gcfg_g.nx_tot(); ++i) {
                    bool west_snow = (i - gcfg_g.ng < gcfg_g.nx / 2);
                    h_ts(0, j, i) = west_snow ? echo::Real(245.0) : echo::Real(278.0);
                    for (int k = 0; k < gcfg_g.nz; ++k) {
                        double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                        double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                        double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                        h_qv(0, k, j, i) = static_cast<echo::Real>(0.99 * qsl);
                    }
                }
            }
            Kokkos::deep_copy(gs.sfc.t_skin, h_ts);
            Kokkos::deep_copy(gs.qv, h_qv);
            const int j_m = gcfg_g.ng + gcfg_g.ny / 2;
            const int i_w = gcfg_g.ng + 2;              // West cold snow (T_skin=245, BT=245)
            const int i_e = gcfg_g.ng + gcfg_g.nx - 3;  // East warm stratus (T_skin=278, BT=260)
            int k_aloft = 0;
            for (int k = 0; k < gcfg_g.nz; ++k) {
                if (h_zs(k, j_m, i_w) >= 1200.0f) { k_aloft = k; break; }
            }
            const float qv_pbl_pre   = static_cast<float>(h_qv(0, 0, j_m, i_w));
            const float qv_aloft_pre = static_cast<float>(h_qv(0, k_aloft, j_m, i_w));

            const std::string goes_rad_nc = "/tmp/echo_w2_goes_radar.nc";
            {
                const int nz_r = 4, ny_r = 12, nx_r = 12;
                int ncid = -1;
                nc_create(goes_rad_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz, vzdr, vkdp, vrho, vgoes;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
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
                float z_arr[nz_r] = {500.0f, 1500.0f, 3000.0f, 5000.0f};
                nc_put_var_float(ncid, vz, z_arr);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r), bgoes(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    double yc = ((j + 0.5) - 0.5 * gcfg_g.ny) * gcfg_g.dy;
                    for (int i = 0; i < nx_r; ++i) {
                        double xc = ((i + 0.5) - 0.5 * gcfg_g.nx) * gcfg_g.dx;
                        double la, lo, m, cf;
                        gg.proj.xy_to_latlon(xc, yc, la, lo, m, cf);
                        la_a[j * nx_r + i] = static_cast<float>(la);
                        lo_a[j * nx_r + i] = static_cast<float>(lo);
                        // West half: clear cold snow (BT = 245 K == T_skin); East half: warm stratus (BT = 260 K < 278 - 12)
                        bgoes[j * nx_r + i] = (i < nx_r / 2) ? 245.0f : 260.0f;
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f), bsup(n3, 0.0f);
                std::vector<float> bdbz(n3, -99.0f), bzdr(n3, 0.0f), bkdp(n3, 0.0f), brho(n3, 0.98f);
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
            }
            echo::io::FusedRadarConfig rcfg_g;
            check(echo::io::apply_fused_radar_nudging(goes_rad_nc, gg, gr, rcfg_g, gs),
                  "Wave 2 (8B): surface-relative GOES clear-air drying ran cleanly");
            auto h_qc_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs.qc);
            auto h_qv_g = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs.qv);
            float qc_snow_k1    = static_cast<float>(h_qc_g(0, 1, j_m, i_w));
            float qc_stratus_k1 = static_cast<float>(h_qc_g(0, 1, j_m, i_e));
            float qv_pbl_ratio  = static_cast<float>(h_qv_g(0, 0, j_m, i_w)) / qv_pbl_pre;
            float qv_aloft_rat  = static_cast<float>(h_qv_g(0, k_aloft, j_m, i_w)) / qv_aloft_pre;
            std::cout << std::fixed << std::setprecision(4)
                      << "  [8B] qc_snow_k1=" << qc_snow_k1 << " qc_stratus_k1=" << qc_stratus_k1
                      << " qv_pbl_rat=" << qv_pbl_ratio << " (z0=" << h_zs(0, j_m, i_w)
                      << " m) qv_aloft_rat=" << qv_aloft_rat << " (z_al=" << h_zs(k_aloft, j_m, i_w) << " m)\n";
            check(qc_snow_k1 == 0.0f && qc_stratus_k1 > 5.0e-4f &&
                      qv_pbl_ratio > 0.99f && qv_aloft_rat < 0.95f,
                  "Wave 2 (8B): cold-snow clear-air dried qc & aloft qv, preserved PBL qv (<600 m) & warm stratus");
            std::remove(goes_rad_nc.c_str());
        }

        // 8C. SurfaceOI: coastal +-2 cell mask snap, T3D + pi_p, & land/snow t_skin guards
        {
            echo::GridConfig c_cfg = cfg;
            c_cfg.n_ens = 1;
            echo::Grid cg(c_cfg);
            echo::ReferenceState cr(cg);
            cr.init_constant_N(cg, 275.0, 0.01);
            echo::State cs(c_cfg);
            auto h_clm = Kokkos::create_mirror_view(cs.sfc.land_mask);
            auto h_ct2 = Kokkos::create_mirror_view(cs.sfc.t2m);
            auto h_cts = Kokkos::create_mirror_view(cs.sfc.t_skin);
            auto h_ctsl = Kokkos::create_mirror_view(cs.sfc.t_soil);
            auto h_cswe = Kokkos::create_mirror_view(cs.sfc.snow_swe);
            for (int j = 0; j < c_cfg.ny_tot(); ++j) {
                for (int i = 0; i < c_cfg.nx_tot(); ++i) {
                    bool is_lnd = (i - c_cfg.ng >= c_cfg.nx / 2);
                    h_clm(j, i)     = is_lnd ? echo::Real(1.0) : echo::Real(0.0);
                    h_ct2(0, j, i)  = is_lnd ? echo::Real(272.0) : echo::Real(282.0);
                    h_cts(0, j, i)  = is_lnd ? echo::Real(272.0) : echo::Real(282.0);
                    h_cswe(0, j, i) = is_lnd ? echo::Real(40.0) : echo::Real(0.0);
                    for (int l = 0; l < 4; ++l) h_ctsl(0, l, j, i) = is_lnd ? echo::Real(272.0) : echo::Real(282.0);
                }
            }
            Kokkos::deep_copy(cs.sfc.land_mask, h_clm);
            Kokkos::deep_copy(cs.sfc.t2m, h_ct2);
            Kokkos::deep_copy(cs.sfc.t_skin, h_cts);
            Kokkos::deep_copy(cs.sfc.t_soil, h_ctsl);
            Kokkos::deep_copy(cs.sfc.snow_swe, h_cswe);
            Kokkos::deep_copy(cs.pi_p, echo::Real(-0.015));  // Strong synoptic low (-4.1 K if pi_p omitted in T3D!)

            const int j_c = c_cfg.ny / 2;
            const int i_offshore = c_cfg.nx / 2 - 1;  // 1 cell west of shoreline (water pixel!)
            const int i_inland   = c_cfg.nx / 2;      // Adjacent land pixel (snow=40 mm, bg=272 K)
            auto h_thb_c = cr.host_theta_bar();
            auto h_pib_c = cr.host_pi_bar();
            auto h_zs_c  = cg.host_z_s();
            int k_ua = 6;
            double true_t3d = static_cast<double>(h_thb_c(k_ua, j_c + c_cfg.ng, i_inland + c_cfg.ng)) *
                              (static_cast<double>(h_pib_c(k_ua, j_c + c_cfg.ng, i_inland + c_cfg.ng)) - 0.015);

            std::vector<echo::da::Observation> c_obs;
            // Coastal land station placed 1 cell offshore in water with +3 K warm innovation (272 -> 275 K > melt cap!)
            c_obs.push_back({static_cast<echo::Real>((i_offshore + 0.5) * c_cfg.dx),
                             static_cast<echo::Real>((j_c + 0.5) * c_cfg.dy),
                             echo::Real(2.0), echo::Real(275.0), echo::Real(0.8), echo::Real(1.0),
                             static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            // Exact upper-air T3D obs at synoptic low (0 K true innovation; ~4.1 K fake error if pi_p omitted)
            c_obs.push_back({static_cast<echo::Real>((i_inland + 0.5) * c_cfg.dx),
                             static_cast<echo::Real>((j_c + 0.5) * c_cfg.dy),
                             h_zs_c(k_ua, j_c + c_cfg.ng, i_inland + c_cfg.ng),
                             static_cast<echo::Real>(true_t3d), echo::Real(0.8), echo::Real(1.0),
                             static_cast<int>(echo::da::ObsType::T3D), echo::Real(0.0)});

            int n_acc = echo::io::apply_surface_obs_oi(cg, cr, c_obs, cs);
            auto h_t2_c  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.t2m);
            auto h_ts_c  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.t_skin);
            auto h_thp_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.theta_p);
            float t2_land  = static_cast<float>(h_t2_c(0, j_c + c_cfg.ng, i_inland + c_cfg.ng));
            float ts_land  = static_cast<float>(h_ts_c(0, j_c + c_cfg.ng, i_inland + c_cfg.ng));
            float ts_water = static_cast<float>(h_ts_c(0, j_c + c_cfg.ng, i_offshore + c_cfg.ng));
            float dth_ua   = static_cast<float>(h_thp_c(0, k_ua, j_c + c_cfg.ng, i_inland + c_cfg.ng));
            check(n_acc == 2 && t2_land > 273.3f && t2_land < 274.5f &&
                      ts_land <= 273.155f && std::abs(ts_water - 282.0f) < 1.0e-4f && std::abs(dth_ua) < 0.15f,
                  "Wave 2 (8C): SurfaceOI coastal mask snap, snow t_skin<=273.15 K cap, water protection, & T3D pi_p verified");
        }

        // 8D. Warm-start restart completeness (t2m/q2m/u10m/v10m/pblh) & shifted ReferenceState parity
        {
            const std::string rst_ref_nc = "/tmp/echo_w2_restart_ref.nc";
            echo::State sw(grid->cfg);
            Kokkos::deep_copy(sw.theta_p, echo::Real(1.25));
            Kokkos::deep_copy(sw.pi_p, echo::Real(-0.002));
            Kokkos::deep_copy(sw.sfc.t2m, echo::Real(266.75));
            Kokkos::deep_copy(sw.sfc.q2m, echo::Real(0.00234));
            Kokkos::deep_copy(sw.sfc.u10m, echo::Real(-4.25));
            Kokkos::deep_copy(sw.sfc.v10m, echo::Real(3.75));
            Kokkos::deep_copy(sw.sfc.pblh, echo::Real(412.5));
            check(echo::io::save_restart_netcdf(rst_ref_nc, *grid, sw, ref.get()),
                  "Wave 2 (8D): save_restart_netcdf with ReferenceState succeeded");

            // Build a new ReferenceState shifted +2.0 K in theta_bar (simulating next hourly init file)
            echo::ReferenceState ref_shift(*grid);
            ref_shift.init_constant_N(*grid, 277.0, 0.01);
            echo::State sr(grid->cfg);
            bool loaded_sfc = false;
            check(echo::io::load_restart_netcdf(rst_ref_nc, *grid, sr, &ref_shift, &loaded_sfc) && loaded_sfc,
                  "Wave 2 (8D): load_restart_netcdf loaded surface diagnostics & shifted ReferenceState");

            auto h_t2r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.sfc.t2m);
            auto h_q2r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.sfc.q2m);
            auto h_u10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.sfc.u10m);
            auto h_v10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.sfc.v10m);
            auto h_pbl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.sfc.pblh);
            auto h_thp_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.theta_p);
            auto h_pip_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sr.pi_p);
            auto h_thb_o = ref->host_theta_bar();
            auto h_pib_o = ref->host_pi_bar();
            auto h_thb_n = ref_shift.host_theta_bar();
            auto h_pib_n = ref_shift.host_pi_bar();

            const int jc = cfg.ng + 5, ic = cfg.ng + 5;
            double th_tot_old = static_cast<double>(h_thb_o(4, jc, ic)) + 1.25;
            double th_tot_new = static_cast<double>(h_thb_n(4, jc, ic) + h_thp_r(0, 4, jc, ic));
            double pi_tot_old = static_cast<double>(h_pib_o(4, jc, ic)) - 0.002;
            double pi_tot_new = static_cast<double>(h_pib_n(4, jc, ic) + h_pip_r(0, 4, jc, ic));
            bool sfc_exact = (std::abs(static_cast<double>(h_t2r(0, jc, ic)) - 266.75) < 1e-5) &&
                             (std::abs(static_cast<double>(h_q2r(0, jc, ic)) - 0.00234) < 1e-7) &&
                             (std::abs(static_cast<double>(h_u10(0, jc, ic)) - (-4.25)) < 1e-5) &&
                             (std::abs(static_cast<double>(h_v10(0, jc, ic)) - 3.75) < 1e-5) &&
                             (std::abs(static_cast<double>(h_pbl(0, jc, ic)) - 412.5) < 1e-4);
            check(sfc_exact && std::abs(th_tot_new - th_tot_old) < 1.0e-3 &&
                      std::abs(pi_tot_new - pi_tot_old) < 1.0e-4,
                  "Wave 2 (8D): restart preserves t2m/q2m/u10m/v10m/pblh bit-exact & total theta/pi across shifted ReferenceState");
            std::remove(rst_ref_nc.c_str());
        }

        // 8E. gale_da vs letkf MSL forward-operator parity over h_topo = 1500 m (Theta3D/T3D/U3D/V3D/Qv3D/RadarDBZ)
        {
            echo::GridConfig dcfg = cfg;
            dcfg.nx = 12; dcfg.ny = 12; dcfg.nz = 20; dcfg.n_ens = 4;
            echo::Grid dg(dcfg);
            auto h_dht = Kokkos::create_mirror_view(dg.h_topo);
            Kokkos::deep_copy(h_dht, echo::Real(1500.0));
            dg.set_terrain(h_dht);
            echo::ReferenceState dr(dg);
            dr.init_constant_N(dg, 285.0, 0.01);
            echo::State ds(dcfg);
            ds.init_moisture_from_ref(dr);
            // Horizontally uniform, vertically varying fields so MSL vs AGL mismatch stands out cleanly
            auto h_u_d = Kokkos::create_mirror_view(ds.u);
            auto h_v_d = Kokkos::create_mirror_view(ds.v);
            auto h_q_d = Kokkos::create_mirror_view(ds.qv);
            auto h_r_d = Kokkos::create_mirror_view(ds.qr);
            auto h_n_d = Kokkos::create_mirror_view(ds.nr);
            for (int e = 0; e < dcfg.n_ens; ++e) {
                for (int k = 0; k < dcfg.nz; ++k) {
                    float kf = static_cast<float>(k);
                    for (int j = 0; j < dcfg.ny_tot(); ++j) {
                        for (int i = 0; i <= dcfg.nx_tot(); ++i) h_u_d(e, k, j, i) = 5.0f + 1.5f * kf;
                        for (int i = 0; i < dcfg.nx_tot(); ++i) {
                            h_q_d(e, k, j, i) = 0.008f * std::exp(-0.15f * kf);
                            h_r_d(e, k, j, i) = (k >= 2 && k <= 8) ? (0.0005f + 0.0002f * kf) : 0.0f;
                            h_n_d(e, k, j, i) = (k >= 2 && k <= 8) ? 2.0e4f : 0.0f;
                        }
                    }
                    for (int j = 0; j <= dcfg.ny_tot(); ++j)
                        for (int i = 0; i < dcfg.nx_tot(); ++i) h_v_d(e, k, j, i) = -3.0f + 0.8f * kf;
                }
            }
            Kokkos::deep_copy(ds.u, h_u_d);
            Kokkos::deep_copy(ds.v, h_v_d);
            Kokkos::deep_copy(ds.qv, h_q_d);
            Kokkos::deep_copy(ds.qr, h_r_d);
            Kokkos::deep_copy(ds.nr, h_n_d);

            // Create 6 obs types at z = 3500 m MSL (= 2000 m AGL above 1500 m terrain)
            const echo::Real ox = static_cast<echo::Real>(6.0 * dcfg.dx);
            const echo::Real oy = static_cast<echo::Real>(6.0 * dcfg.dy);
            std::vector<echo::da::Observation> d_obs;
            for (auto tp : {echo::da::ObsType::Theta3D, echo::da::ObsType::T3D, echo::da::ObsType::U3D,
                            echo::da::ObsType::V3D, echo::da::ObsType::Qv3D, echo::da::ObsType::RadarDBZ}) {
                d_obs.push_back({ox, oy, echo::Real(3500.0), echo::Real(0.0), echo::Real(1.0),
                                 echo::Real(1.0), static_cast<int>(tp), echo::Real(0.0)});
            }
            // Populate obs.value from LETKF's forward operator H_letkf(x)
            echo::da::EnsembleObsTrajectory traj(d_obs, dcfg.n_ens);
            echo::da::record_obs_slot(dg, dr, ds, 0.0, 1.0, traj);
            auto h_yb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, traj.yb_vals);
            for (size_t m = 0; m < d_obs.size(); ++m) {
                d_obs[m].value = h_yb(static_cast<int>(m), 0);
            }

            echo::gale::Gale3DHelmholtz helm;
            echo::gale::MorphLETKFConfig mcfg_da;
            mcfg_da.max_shift_m = 0.0;
            mcfg_da.refine_iters = 0;
            mcfg_da.enable_continuity_projection = false;
            mcfg_da.enable_hydrostatic_rebalance = false;
            auto mstats = echo::gale::GaleMorphingLETKF::assimilate(dg, dr, helm, mcfg_da, d_obs, ds);
            std::cout << std::scientific << std::setprecision(3)
                      << "  [8E] gale_da vs letkf MSL parity (h_topo=1500 m, 6 3D obs incl RadarDBZ): prior_rmse="
                      << mstats.prior_obs_rmse << "\n" << std::fixed;
            check(std::isfinite(mstats.prior_obs_rmse) && mstats.prior_obs_rmse < 1.0e-2,
                  "Wave 2 (8E): gale_da and letkf 3D/RadarDBZ forward operators agree in MSL over 1500 m terrain");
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
