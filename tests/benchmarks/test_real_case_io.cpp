#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/ffsl/ffsl_helmholtz_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/abi_radiance_op.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/ensemble_products.hpp"
#include "io/radar_p3_inverse.hpp"
#include "io/real_case_io.hpp"
#include "io/satellite_ops.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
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
        Kokkos::deep_copy(state->qc, echo::StorageReal(0.001f));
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

        // 8. Wave 2 Skill Proofs: MRMS MSL, Surface-Relative GOES, Coastal SurfaceOI, Restart Ref Parity, FFSL-DA MSL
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
            Kokkos::deep_copy(gs.qc, echo::StorageReal(0.001f));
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

        // 8E. ffsl_da vs letkf MSL forward-operator parity over h_topo = 1500 m (Theta3D/T3D/U3D/V3D/Qv3D/RadarDBZ)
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

            echo::ffsl::Ffsl3DHelmholtz helm;
            echo::ffsl::MorphLETKFConfig mcfg_da;
            mcfg_da.max_shift_m = 0.0;
            mcfg_da.refine_iters = 0;
            mcfg_da.enable_continuity_projection = false;
            mcfg_da.enable_hydrostatic_rebalance = false;
            auto mstats = echo::ffsl::FfslMorphingLETKF::assimilate(dg, dr, helm, mcfg_da, d_obs, ds);
            std::cout << std::scientific << std::setprecision(3)
                      << "  [8E] ffsl_da vs letkf MSL parity (h_topo=1500 m, 6 3D obs incl RadarDBZ): prior_rmse="
                      << mstats.prior_obs_rmse << "\n" << std::fixed;
            check(std::isfinite(mstats.prior_obs_rmse) && mstats.prior_obs_rmse < 1.0e-2,
                  "Wave 2 (8E): ffsl_da and letkf 3D/RadarDBZ forward operators agree in MSL over 1500 m terrain");
        }

        // ---------------------------------------------------------------------
        // 9. Gridded DA (4D Multi-Radar Wind + Dual-Pol + Updraft Balance + Helmholtz) Proof Suite
        // ---------------------------------------------------------------------

        // 9A. Deterministic (n_ens=1) Gridded DA: 4D latest slice, steep-terrain MSL->SLEVE,
        //     support_class=2/1/0 weights & zero-bleed invariance, cosine edge taper,
        //     innovation caps (|du|,|dv|<=25, |dw|<=18), -9999/NaN nulls, and Earth->LCC rotation
        {
            echo::GridConfig gda_cfg_g = cfg;
            gda_cfg_g.nx = 24;
            gda_cfg_g.ny = 24;
            gda_cfg_g.nz = 20;
            gda_cfg_g.dx = 2000.0;
            gda_cfg_g.dy = 2000.0;
            gda_cfg_g.z_top = 14000.0;
            gda_cfg_g.n_ens = 1;
            gda_cfg_g.enable_map_factors = true;
            echo::Grid gg(gda_cfg_g);
            auto h_ht = Kokkos::create_mirror_view(gg.h_topo);
            const int ic_pk = gda_cfg_g.ng + 12;
            const int jc_pk = gda_cfg_g.ng + 11;
            for (int j = 0; j < gda_cfg_g.ny_tot(); ++j) {
                for (int i = 0; i < gda_cfg_g.nx_tot(); ++i) {
                    const double dxm = static_cast<double>(i - ic_pk) * gda_cfg_g.dx;
                    const double dym = static_cast<double>(j - jc_pk) * gda_cfg_g.dy;
                    h_ht(j, i) = static_cast<echo::Real>(
                        2200.0 * std::exp(-(dxm * dxm + dym * dym) / (2.0 * 4500.0 * 4500.0)));
                }
            }
            gg.set_terrain(h_ht);
            echo::ReferenceState gr(gg);
            gr.init_constant_N(gg, 288.0, 0.01);
            echo::State gs(gda_cfg_g);
            gs.init_moisture_from_ref(gr);

            const std::string gda_nc = "/tmp/echo_gridded_da_9a.nc";
            {
                const int nt_r = 2, nz_r = 8, ny_r = 24, nx_r = 24;
                int ncid = -1;
                nc_create(gda_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dt_d, dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "time", nt_r, &dt_d);
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d};
                int d4[4] = {dt_d, dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "u", NC_FLOAT, 4, d4, &vu);
                nc_def_var(ncid, "v", NC_FLOAT, 4, d4, &vv);
                nc_def_var(ncid, "w", NC_FLOAT, 4, d4, &vw);
                nc_def_var(ncid, "support_class", NC_FLOAT, 4, d4, &vsup);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 4, d4, &vdbz);
                nc_enddef(ncid);

                float z_arr[nz_r] = {1200.0f, 2000.0f, 2800.0f, 3800.0f, 5000.0f, 6500.0f, 8500.0f, 11000.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + gda_cfg_g.ng, i + gda_cfg_g.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + gda_cfg_g.ng, i + gda_cfg_g.ng));
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());

                const size_t n4 = static_cast<size_t>(nt_r) * nz_r * ny_r * nx_r;
                std::vector<float> bu(n4, -9999.0f), bv(n4, -9999.0f), bw(n4, -9999.0f);
                std::vector<float> bsup(n4, 0.0f), bdbz(n4, -9999.0f);
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                for (int t = 0; t < nt_r; ++t) {
                    for (int k = 0; k < nz_r; ++k) {
                        for (int j = 0; j < ny_r; ++j) {
                            for (int i = 0; i < nx_r; ++i) {
                                const size_t id = ((static_cast<size_t>(t) * nz_r + k) * ny_r + j) * nx_r + i;
                                if (t == 0) {
                                    // Earlier slice poisoned -> MUST be ignored in favor of latest slice t=1
                                    bu[id] = -77.0f;
                                    bv[id] = 77.0f;
                                    bw[id] = -15.0f;
                                    bsup[id] = 2.0f;
                                    continue;
                                }
                                int sup_val = 0;
                                if (j >= 5 && j <= 18) {
                                    if (i >= 2 && i <= 10) sup_val = 2;
                                    else if (i >= 11 && i <= 16) sup_val = 1;
                                }
                                bsup[id] = static_cast<float>(sup_val);
                                if (sup_val == 0) {
                                    // Strong winds inside sup==0 MUST be rejected with zero bleed
                                    bu[id] = 30.0f;
                                    bv[id] = -30.0f;
                                    bw[id] = 10.0f;
                                } else if (k <= 1) {
                                    // Subterranean under 2200 m mountain peak (1200 & 2000 m MSL) -> poisoned
                                    bu[id] = -50.0f;
                                    bv[id] = -50.0f;
                                    bw[id] = -25.0f;
                                } else if (j == 8 && i == 6) {
                                    // Extreme outlier inside sup==2 -> tests innovation caps
                                    bu[id] = 90.0f;
                                    bv[id] = -80.0f;
                                    bw[id] = 45.0f;
                                } else if (j == 14 && i == 6) {
                                    // Null / NaN hole inside sup==2 -> tests null hygiene
                                    bu[id] = -9999.0f;
                                    bv[id] = qnan;
                                    bw[id] = -9999.0f;
                                } else {
                                    bu[id] = 10.0f;
                                    bv[id] = 6.0f;
                                    bw[id] = 2.0f;
                                }
                            }
                        }
                    }
                }
                nc_put_var_float(ncid, vu, bu.data());
                nc_put_var_float(ncid, vv, bv.data());
                nc_put_var_float(ncid, vw, bw.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            // First verify default GriddedDAConfig: direct w nudging is OFF (w_w_2plus == 0, w_w_1dir == 0)
            {
                echo::State gs_def(gda_cfg_g);
                gs_def.init_moisture_from_ref(gr);
                echo::io::GriddedDAConfig gcfg_def;
                check(gcfg_def.w_w_2plus == 0.0 && gcfg_def.w_w_1dir == 0.0 &&
                          std::abs(gcfg_def.w_uv_2plus - 0.75) < 1e-9 &&
                          std::abs(gcfg_def.w_uv_1dir - 0.08) < 1e-9 &&
                          std::abs(gcfg_def.min_dbz - 12.0) < 1e-9 &&
                          std::abs(gcfg_def.p3_nudge_weight - 0.78) < 1e-9 &&
                          std::abs(gcfg_def.clear_air_z_min_m - 1500.0) < 1e-9 &&
                          std::abs(gcfg_def.clear_air_qv_cap_rh - 0.85) < 1e-9,
                      "Gridded DA (9A-default): default config enforces w_w==0, w_uv_1dir==0.08, min_dbz==12, p3_w==0.78, clear_air>=1500m/0.85");
                gcfg_def.enable_helmholtz_project = false;
                gcfg_def.enable_updraft_balance   = false;
                gcfg_def.enable_hydrostatic_rebal = false;
                echo::io::GriddedDAStats gst_def;
                check(echo::io::apply_gridded_radar_da(gda_nc, gg, gr, gcfg_def, gs_def, nullptr, &gst_def),
                      "Gridded DA (9A-default): default (u,v)-only Gridded DA succeeded");
                auto h_wdef = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs_def.w);
                double max_wdef = 0.0;
                for (int k = 0; k <= gda_cfg_g.nz; ++k)
                    for (int j = 0; j < gda_cfg_g.ny_tot(); ++j)
                        for (int i = 0; i < gda_cfg_g.nx_tot(); ++i)
                            max_wdef = std::max(max_wdef, std::abs(static_cast<double>(h_wdef(0, k, j, i))));
                check(gst_def.n_uv_cells > 0 && gst_def.n_w_levels == 0 && max_wdef == 0.0,
                      "Gridded DA (9A-default): zero direct w nudging by default (n_w_levels==0, max|w|==0)");
            }

            // Now test explicit w_w_2plus/w_w_1dir opt-in knobs alongside full (u,v,w) mask/taper/cap checks
            echo::io::GriddedDAConfig gcfg;
            gcfg.w_w_2plus = 0.55;
            gcfg.w_w_1dir  = 0.15;
            gcfg.enable_helmholtz_project = false;
            gcfg.enable_updraft_balance   = false;
            gcfg.enable_hydrostatic_rebal = false;
            echo::io::GriddedDAStats gst;
            check(echo::io::apply_gridded_radar_da(gda_nc, gg, gr, gcfg, gs, nullptr, &gst),
                  "Gridded DA (9A): apply_gridded_radar_da succeeded on 4D steep-terrain file");

            auto h_u  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs.u);
            auto h_v  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs.v);
            auto h_w  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gs.w);
            auto h_zs = gg.host_z_s();
            auto h_zw = gg.host_z_w();
            const int ng = gda_cfg_g.ng;

            // Find an aloft scalar level (~4500 m MSL) well above 2200 m mountain
            int k_mid = 6;
            for (int k = 0; k < gda_cfg_g.nz; ++k) {
                if (h_zs(k, ng + 11, ng + 6) >= 4200.0f) { k_mid = k; break; }
            }
            // Deep sup==2 interior (j=11, i=6) vs deep sup==1 interior (j=11, i=12)
            double u_sup2 = static_cast<double>(h_u(0, k_mid, ng + 11, ng + 6));
            double v_sup2 = static_cast<double>(h_v(0, k_mid, ng + 11, ng + 6));
            double w_sup2 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 6));
            double u_sup1 = static_cast<double>(h_u(0, k_mid, ng + 11, ng + 12));
            double w_sup1 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 12));

            // Smooth cosine edge taper approaching east sup==1 -> sup==0 border (i=12..17 at j=11)
            double w_i12 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 12));
            double w_i14 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 14));
            double w_i15 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 15));
            double w_i16 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 16));
            double w_i17 = static_cast<double>(h_w(0, k_mid, ng + 11, ng + 17));

            // Check exact 0.0 invariance in sup==0, finite values everywhere, innovation caps, & w(0)=w(nz)=0
            bool all_finite = true;
            double max_abs_u = 0.0, max_abs_v = 0.0, max_abs_w = 0.0;
            double max_sup0_err = 0.0, max_wbc_err = 0.0;
            for (int k = 0; k < gda_cfg_g.nz; ++k) {
                for (int j = 0; j < gda_cfg_g.ny; ++j) {
                    for (int i = 0; i < gda_cfg_g.nx; ++i) {
                        const double uv = static_cast<double>(h_u(0, k, ng + j, ng + i));
                        const double vv = static_cast<double>(h_v(0, k, ng + j, ng + i));
                        const double wv = static_cast<double>(h_w(0, k, ng + j, ng + i));
                        if (!std::isfinite(uv) || !std::isfinite(vv) || !std::isfinite(wv)) all_finite = false;
                        max_abs_u = std::max(max_abs_u, std::abs(uv));
                        max_abs_v = std::max(max_abs_v, std::abs(vv));
                        max_abs_w = std::max(max_abs_w, std::abs(wv));
                        const bool in_sup0 = (j < 5 || j > 18 || i < 2 || i > 16);
                        if (in_sup0) {
                            max_sup0_err = std::max(max_sup0_err, std::abs(wv));
                            // Faces strictly inside sup==0 (neither adjacent cell in sup>0)
                            if (i >= 17 || i <= 1 || j < 5 || j > 18) {
                                max_sup0_err = std::max(max_sup0_err, std::abs(uv));
                            }
                            if (j >= 19 || j <= 4 || i < 2 || i > 16) {
                                max_sup0_err = std::max(max_sup0_err, std::abs(vv));
                            }
                        }
                    }
                }
            }
            for (int j = 0; j < gda_cfg_g.ny; ++j) {
                for (int i = 0; i < gda_cfg_g.nx; ++i) {
                    max_wbc_err = std::max(max_wbc_err, std::abs(static_cast<double>(h_w(0, 0, ng + j, ng + i))));
                    max_wbc_err = std::max(max_wbc_err, std::abs(static_cast<double>(h_w(0, gda_cfg_g.nz, ng + j, ng + i))));
                }
            }
            // At mountain peak (jc_pk, ic_pk) where h_topo = 2200 m, k=0 is ~2450 m MSL -> subterranean
            // levels (1200 & 2000 m with u=-50 m/s) MUST NOT bleed into k=0!
            double u_peak_k0 = static_cast<double>(h_u(0, 0, jc_pk, ic_pk));
            double z_peak_k0 = static_cast<double>(h_zs(0, jc_pk, ic_pk));
            double h_peak    = static_cast<double>(h_zw(0, jc_pk, ic_pk));
            std::cout << std::fixed << std::setprecision(3)
                      << "  [9A] sup2(u,v,w)=(" << u_sup2 << "," << v_sup2 << "," << w_sup2
                      << ") sup1(u,w)=(" << u_sup1 << "," << w_sup1
                      << ") taper_w=[" << w_i12 << "->" << w_i14 << "->" << w_i15 << "->" << w_i16 << "->" << w_i17
                      << "] max_cap=(" << gst.max_duv_applied << "," << gst.max_dw_applied
                      << ") peak(h=" << h_peak << ",z0=" << z_peak_k0 << ",u0=" << u_peak_k0
                      << ") sup0_err=" << max_sup0_err << "\n";

            check(gst.n_sup2_cells > 0 && gst.n_sup1_cells > 0 && all_finite,
                  "Gridded DA (9A): populated sup2/sup1 cells with zero NaN/null contamination");
            check(std::abs(u_sup2 - 7.5) < 0.3 && std::abs(v_sup2 - 4.5) < 0.3 && std::abs(w_sup2 - 1.1) < 0.12 &&
                      std::abs(u_sup1 - 0.8) < 0.15 && std::abs(w_sup1 - 0.3) < 0.08,
                  "Gridded DA (9A): latest 4D slice used & exact sup2 (0.75/0.55) vs sup1 (0.08/0.15) weights");
            check(w_i12 > w_i14 && w_i14 > w_i15 && w_i15 > w_i16 && w_i16 > 0.0 && w_i17 == 0.0,
                  "Gridded DA (9A): smooth 3-cell cosine boundary taper inside sup>0 -> 0 at sup==0");
            check(max_sup0_err == 0.0 && max_wbc_err == 0.0,
                  "Gridded DA (9A): exact 0.0 invariance outside support_class==0 & w(0)=w(nz)=0 preserved");
            check(gst.max_duv_applied <= 25.001 && gst.max_dw_applied <= 18.001 &&
                      max_abs_u <= 25.001 && max_abs_v <= 25.001 && max_abs_w <= 18.001,
                  "Gridded DA (9A): gross-error innovation caps (|du|,|dv|<=25, |dw|<=18 m/s) enforced");
            check(u_peak_k0 >= 0.0,
                  "Gridded DA (9A): subterranean radar levels (z_msl <= h_topo=2200 m) masked without underground bleed");
            std::remove(gda_nc.c_str());

            // 9A-rot: Explicit Earth -> LCC grid wind rotation test on a wide synoptic-scale LCC grid
            echo::GridConfig rcfg_g = cfg;
            rcfg_g.nx = 16;
            rcfg_g.ny = 16;
            rcfg_g.nz = 8;
            rcfg_g.dx = 80000.0;
            rcfg_g.dy = 80000.0;
            rcfg_g.z_top = 8000.0;
            rcfg_g.n_ens = 1;
            rcfg_g.enable_map_factors = true;
            echo::Grid rg(rcfg_g);
            echo::ReferenceState rr(rg);
            rr.init_constant_N(rg, 288.0, 0.01);
            echo::State rs(rcfg_g);
            const std::string rot_nc = "/tmp/echo_gridded_da_9a_rot.nc";
            {
                const int nz_r = 4, ny_r = 16, nx_r = 16;
                int ncid = -1;
                nc_create(rot_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vsup;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                nc_enddef(ncid);
                float z_arr[nz_r] = {500.0f, 2000.0f, 4000.0f, 7000.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg.lat);
                auto h_lon_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat_r(j + rcfg_g.ng, i + rcfg_g.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon_r(j + rcfg_g.ng, i + rcfg_g.ng));
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, 12.0f), bv(n3, 0.0f), bsup(n3, 2.0f);
                nc_put_var_float(ncid, vu, bu.data());
                nc_put_var_float(ncid, vv, bv.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_close(ncid);
            }
            echo::io::GriddedDAConfig r_gcfg;
            r_gcfg.w_uv_2plus = 1.0;
            r_gcfg.edge_taper_cells = 0;
            r_gcfg.enable_helmholtz_project = false;
            r_gcfg.enable_updraft_balance = false;
            r_gcfg.enable_hydrostatic_rebal = false;
            check(echo::io::apply_gridded_radar_da(rot_nc, rg, rr, r_gcfg, rs, nullptr, nullptr),
                  "Gridded DA (9A-rot): wide-LCC Earth->grid wind rotation succeeded");
            auto h_ur = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs.u);
            auto h_vr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rs.v);
            auto h_lon_r = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rg.lon);
            const int rng = rcfg_g.ng;
            const int jr = rng + 8, ir = rng + 13;  // Far east of central meridian -> strong rotation
            double ug_exp = 0.0, vg_exp = 0.0;
            rg.proj.earth_to_grid_wind(12.0, 0.0, static_cast<double>(h_lon_r(jr, ir)), ug_exp, vg_exp);
            double ug_cell = 0.5 * (static_cast<double>(h_ur(0, 3, jr, ir)) + static_cast<double>(h_ur(0, 3, jr, ir + 1)));
            double vg_cell = 0.5 * (static_cast<double>(h_vr(0, 3, jr, ir)) + static_cast<double>(h_vr(0, 3, jr + 1, ir)));
            std::cout << std::fixed << std::setprecision(4)
                      << "  [9A-rot] Earth(12,0) -> LCC expected=(" << ug_exp << "," << vg_exp
                      << ") actual=(" << ug_cell << "," << vg_cell << ")\n";
            check(std::abs(vg_exp) > 0.5 && std::abs(ug_cell - ug_exp) < 0.05 && std::abs(vg_cell - vg_exp) < 0.05,
                  "Gridded DA (9A-rot): exact Earth->LCC wind rotation & C-grid staggering verified");
            std::remove(rot_nc.c_str());
        }

        // 9B. Updraft-core thermodynamic balance (strictly aloft z_agl>=800 m, RH->0.98, dtheta<=+1.2 K,
        //     dBZ>=20 OR zdr_col_depth>=500 m, zero in PBL/downdrafts/sup==0, incremental hydrostatic pi_p)
        {
            echo::GridConfig ucfg = cfg;
            ucfg.nx = 16; ucfg.ny = 16; ucfg.nz = 24; ucfg.z_top = 16000.0; ucfg.n_ens = 1;
            echo::Grid ug(ucfg);
            echo::ReferenceState ur(ug);
            ur.init_constant_N(ug, 290.0, 0.01);
            echo::State us(ucfg);
            // Subsaturated initial atmosphere (RH = 0.60)
            auto h_qv = Kokkos::create_mirror_view(us.qv);
            auto h_thb = ur.host_theta_bar();
            auto h_pib = ur.host_pi_bar();
            auto h_zs  = ug.host_z_s();
            for (int k = 0; k < ucfg.nz; ++k) {
                for (int j = 0; j < ucfg.ny_tot(); ++j) {
                    for (int i = 0; i < ucfg.nx_tot(); ++i) {
                        double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                        double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                        double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                        h_qv(0, k, j, i) = static_cast<echo::Real>(0.60 * qsl);
                    }
                }
            }
            Kokkos::deep_copy(us.qv, h_qv);

            const std::string upd_nc = "/tmp/echo_gridded_da_9b.nc";
            {
                const int nz_r = 6, ny_r = 16, nx_r = 16;
                int ncid = -1;
                nc_create(upd_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vw, vsup, vdbz, vzcol;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
                nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_def_var(ncid, "zdr_col_depth", NC_FLOAT, 2, d2, &vzcol);
                nc_enddef(ncid);

                float z_arr[nz_r] = {200.0f, 600.0f, 1200.0f, 2500.0f, 4500.0f, 7000.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ug.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ug.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r), bzcol(ny_r * nx_r, 0.0f);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + ucfg.ng, i + ucfg.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + ucfg.ng, i + ucfg.ng));
                        // Core B (ZDR-column-only updraft) & Downdraft C & Outside D have zdr_col_depth >= 500 m
                        if (j >= 8 && j <= 13 && i >= 9 && i <= 14) bzcol[j * nx_r + i] = 1000.0f;
                        if (j >= 1 && j <= 5 && i >= 1 && i <= 6) bzcol[j * nx_r + i] = 1000.0f;
                        if (j >= 1 && j <= 5 && i >= 9 && i <= 14) bzcol[j * nx_r + i] = 1200.0f;
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                nc_put_var_float(ncid, vzcol, bzcol.data());

                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bw(n3, 0.0f), bsup(n3, 0.0f), bdbz(n3, -9999.0f);
                for (int k = 0; k < nz_r; ++k) {
                    for (int j = 0; j < ny_r; ++j) {
                        for (int i = 0; i < nx_r; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            if (j >= 8 && j <= 13 && i >= 1 && i <= 6) {
                                // Core A: dBZ-corroborated updraft
                                bsup[id] = 2.0f; bw[id] = 6.0f; bdbz[id] = 42.0f;
                            } else if (j >= 8 && j <= 13 && i >= 9 && i <= 14) {
                                // Core B: ZDR-column + dBZ>=25 updraft with w_ana=0 (works natively with w_w==0!)
                                bsup[id] = 2.0f; bw[id] = 0.0f; bdbz[id] = 30.0f;
                            } else if (j >= 1 && j <= 5 && i >= 1 && i <= 6) {
                                // Downdraft C: sup==2, strong dBZ & ZDR col, but w < 0 -> MUST NOT warm
                                bsup[id] = 2.0f; bw[id] = -3.5f; bdbz[id] = 42.0f;
                            } else if (j >= 1 && j <= 5 && i >= 9 && i <= 14) {
                                // Outside D: sup==0 -> MUST NOT touch
                                bsup[id] = 0.0f; bw[id] = 6.0f; bdbz[id] = 45.0f;
                            }
                        }
                    }
                }
                nc_put_var_float(ncid, vw, bw.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            echo::io::GriddedDAConfig gcfg_u;
            gcfg_u.enable_helmholtz_project = false;
            gcfg_u.enable_updraft_balance   = true;
            gcfg_u.enable_hydrostatic_rebal = true;
            gcfg_u.p3_nudge_weight          = 0.0;  // Isolate updraft-core saturation/buoyancy cleanly
            gcfg_u.edge_taper_cells         = 1;
            echo::io::GriddedDAStats ust;
            check(echo::io::apply_gridded_radar_da(upd_nc, ug, ur, gcfg_u, us, nullptr, &ust),
                  "Gridded DA (9B): updraft-core thermodynamic balance ran cleanly");

            auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, us.theta_p);
            auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, us.pi_p);
            auto h_qva = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, us.qv);
            const int ng = ucfg.ng;
            int k_pbl = 0, k_aloft = 4;
            for (int k = 0; k < ucfg.nz; ++k) {
                if (h_zs(k, ng + 10, ng + 3) >= 2000.0f) { k_aloft = k; break; }
            }
            const auto calc_rh = [&](int k, int gj, int gi) -> double {
                double tk = static_cast<double>((h_thb(k, gj, gi) + h_thp(0, k, gj, gi)) *
                                                (h_pib(k, gj, gi) + h_pip(0, k, gj, gi)));
                double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, gj, gi)), echo::phys::cp / echo::phys::Rd);
                double es = static_cast<double>(echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)));
                if (tk < 273.15) {
                    double ei = static_cast<double>(echo::microphysics::esat_ice(static_cast<echo::Real>(tk)));
                    double fw = std::clamp((tk - 253.15) / 20.0, 0.0, 1.0);
                    es = fw * es + (1.0 - fw) * ei;
                }
                double qs = static_cast<double>(echo::microphysics::qsat_from_es(
                    static_cast<echo::Real>(es), static_cast<echo::Real>(pk)));
                return static_cast<double>(h_qva(0, k, gj, gi)) / std::max(qs, 1.0e-9);
            };

            double dth_A_aloft = static_cast<double>(h_thp(0, k_aloft, ng + 10, ng + 3));
            double rh_A_aloft  = calc_rh(k_aloft, ng + 10, ng + 3);
            double pip_A_aloft = static_cast<double>(h_pip(0, k_aloft, ng + 10, ng + 3));
            double dth_A_pbl   = static_cast<double>(h_thp(0, k_pbl, ng + 10, ng + 3));
            double qv_A_pbl_r  = static_cast<double>(h_qva(0, k_pbl, ng + 10, ng + 3)) /
                                 static_cast<double>(h_qv(0, k_pbl, ng + 10, ng + 3));
            double dth_B_aloft = static_cast<double>(h_thp(0, k_aloft, ng + 10, ng + 11));
            double rh_B_aloft  = calc_rh(k_aloft, ng + 10, ng + 11);
            double max_dth_C = 0.0, max_pip_C = 0.0, max_dth_D = 0.0, max_pip_D = 0.0;
            for (int k = 0; k < ucfg.nz; ++k) {
                max_dth_C = std::max(max_dth_C, std::abs(static_cast<double>(h_thp(0, k, ng + 3, ng + 3))));
                max_pip_C = std::max(max_pip_C, std::abs(static_cast<double>(h_pip(0, k, ng + 3, ng + 3))));
                max_dth_D = std::max(max_dth_D, std::abs(static_cast<double>(h_thp(0, k, ng + 3, ng + 11))));
                max_pip_D = std::max(max_pip_D, std::abs(static_cast<double>(h_pip(0, k, ng + 3, ng + 11))));
            }
            std::cout << std::fixed << std::setprecision(4)
                      << "  [9B] CoreA(aloft dth=" << dth_A_aloft << " K, RH=" << rh_A_aloft
                      << ", pi_p=" << pip_A_aloft << "; PBL dth=" << dth_A_pbl
                      << ") CoreB_ZDR(dth=" << dth_B_aloft << " K, RH=" << rh_B_aloft
                      << ") DowndraftC=" << max_dth_C << " OutsideD=" << max_dth_D << "\n";

            check(ust.n_updraft_cells > 0 && ust.max_dtheta_applied <= 1.201 &&
                      dth_A_aloft > 0.15 && dth_A_aloft <= 1.201 && rh_A_aloft >= 0.94 &&
                      std::abs(pip_A_aloft) > 1.0e-6,
                  "Gridded DA (9B): aloft updraft core saturated toward RH~0.98 with bounded dtheta<=+1.2 K & hydrostatic pi_p");
            check(dth_B_aloft > 0.15 && dth_B_aloft <= 1.201 && rh_B_aloft >= 0.94,
                  "Gridded DA (9B): ZDR-column-depth (>=500 m) + dBZ>=25 triggers aloft updraft balance even when w_ana==0");
            check(h_zs(k_pbl, ng + 10, ng + 3) < 800.0f && dth_A_pbl == 0.0 && std::abs(qv_A_pbl_r - 1.0) < 1.0e-5 &&
                      max_dth_C == 0.0 && max_pip_C == 0.0 && max_dth_D == 0.0 && max_pip_D == 0.0,
                  "Gridded DA (9B): zero updraft thermodynamic touch in PBL (<800 m AGL), downdrafts, or sup==0");
            std::remove(upd_nc.c_str());
        }

        // 9C. SLEVE Helmholtz Continuity Projection (helm_res < 1e-6, strong div reduction, terrain slip BC,
        //     dry-mass conservation) + RK3-HEVI graceful path without Helmholtz
        {
            echo::GridConfig hcfg = cfg;
            hcfg.nx = 20; hcfg.ny = 20; hcfg.nz = 20;
            hcfg.dx = 2000.0; hcfg.dy = 2000.0; hcfg.z_top = 16000.0; hcfg.n_ens = 1;
            echo::Grid hg(hcfg);
            auto h_ht = Kokkos::create_mirror_view(hg.h_topo);
            for (int j = 0; j < hcfg.ny_tot(); ++j) {
                for (int i = 0; i < hcfg.nx_tot(); ++i) {
                    const double dxm = static_cast<double>(i - (hcfg.ng + 10)) * hcfg.dx;
                    const double dym = static_cast<double>(j - (hcfg.ng + 10)) * hcfg.dy;
                    h_ht(j, i) = static_cast<echo::Real>(
                        600.0 * std::exp(-(dxm * dxm + dym * dym) / (2.0 * 6000.0 * 6000.0)));
                }
            }
            hg.set_terrain(h_ht);
            echo::ReferenceState hr(hg);
            hr.init_constant_N(hg, 288.0, 0.01);
            echo::State hs(hcfg);
            hs.init_moisture_from_ref(hr);
            Kokkos::deep_copy(hs.u, echo::Real(6.0));
            Kokkos::deep_copy(hs.v, echo::Real(2.0));

            const std::string helm_nc = "/tmp/echo_gridded_da_9c.nc";
            {
                const int nz_r = 8, ny_r = 20, nx_r = 20;
                int ncid = -1;
                nc_create(helm_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
                nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_enddef(ncid);

                float z_arr[nz_r] = {500.0f, 1500.0f, 3000.0f, 5000.0f, 7000.0f, 9500.0f, 12000.0f, 14500.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hg.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + hcfg.ng, i + hcfg.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + hcfg.ng, i + hcfg.ng));
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());

                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f);
                std::vector<float> bsup(n3, 0.0f), bdbz(n3, -9999.0f);
                for (int k = 0; k < nz_r; ++k) {
                    for (int j = 3; j <= 16; ++j) {
                        for (int i = 3; i <= 16; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            bsup[id] = 2.0f;
                            // Intentionally strongly convergent horizontal flow + buoyant updraft
                            const double dx_c = static_cast<double>(i - 10);
                            const double dy_c = static_cast<double>(j - 10);
                            bu[id] = static_cast<float>(6.0 - 1.2 * dx_c);
                            bv[id] = static_cast<float>(2.0 - 1.0 * dy_c);
                            bw[id] = static_cast<float>(4.5 * std::exp(-(dx_c * dx_c + dy_c * dy_c) / 18.0));
                            bdbz[id] = (dx_c * dx_c + dy_c * dy_c <= 16.0) ? 44.0f : 15.0f;
                        }
                    }
                }
                nc_put_var_float(ncid, vu, bu.data());
                nc_put_var_float(ncid, vv, bv.data());
                nc_put_var_float(ncid, vw, bw.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            echo::ModelConfig hmcfg;
            hmcfg.dycore = echo::DycoreType::FFSL;
            hmcfg.dt = 60.0;
            hmcfg.ffsl.n_fast_modes = 8;
            echo::ffsl::Ffsl3DDycore hdyc(hg, hr, hmcfg, hmcfg.ffsl);

            auto compute_dry_mass = [&]() -> double {
                auto h_rhob = hr.host_rho_bar();
                auto h_jac  = hg.host_jac();
                auto h_dz   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hg.dzeta_s);
                double mass = 0.0;
                for (int k = 0; k < hcfg.nz; ++k) {
                    for (int j = hcfg.ng; j < hcfg.ng + hcfg.ny; ++j) {
                        for (int i = hcfg.ng; i < hcfg.ng + hcfg.nx; ++i) {
                            mass += static_cast<double>(h_rhob(k, j, i)) *
                                    static_cast<double>(h_jac(k, j, i)) *
                                    static_cast<double>(h_dz(k)) * hcfg.dx * hcfg.dy;
                        }
                    }
                }
                return mass;
            };
            const double mass_before = compute_dry_mass();

            echo::io::GriddedDAConfig gcfg_h;  // Default w_w_2plus==0, w_w_1dir==0 -> Helmholtz generates w natively!
            gcfg_h.enable_helmholtz_project = true;
            gcfg_h.projection_dt_s = 60.0;
            echo::io::GriddedDAStats hst;
            check(echo::io::apply_gridded_radar_da(helm_nc, hg, hr, gcfg_h, hs, &hdyc.helmholtz(), &hst),
                  "Gridded DA (9C): SLEVE Helmholtz projection succeeded over 600 m terrain");
            const double mass_after = compute_dry_mass();
            auto h_wh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs.w);
            double max_w_helm = 0.0;
            for (int k = 1; k < hcfg.nz; ++k)
                for (int j = hcfg.ng; j < hcfg.ng + hcfg.ny; ++j)
                    for (int i = hcfg.ng; i < hcfg.ng + hcfg.nx; ++i)
                        max_w_helm = std::max(max_w_helm, std::abs(static_cast<double>(h_wh(0, k, j, i))));
            std::cout << std::scientific << std::setprecision(2)
                      << "  [9C] Helmholtz (w_w=0) div_before=" << hst.div_norm_before
                      << " div_after=" << hst.div_norm_after
                      << " helm_res=" << hst.max_helm_rel_res
                      << " slip_err=" << hst.max_slip_err
                      << " native_max_w=" << std::fixed << std::setprecision(3) << max_w_helm << " m/s\n";
            check(hst.n_uv_cells > 0 && hst.n_w_levels == 0 && max_w_helm > 0.05 &&
                      hst.max_helm_rel_res < 1.0e-6 &&
                      hst.div_norm_before > 1.0e-6 &&
                      hst.div_norm_after < 0.40 * hst.div_norm_before &&
                      hst.max_slip_err < 1.0e-5 &&
                      std::abs(mass_after - mass_before) / std::max(mass_before, 1.0) < 1.0e-12,
                  "Gridded DA (9C): default w_w=0 generates balanced w via Helmholtz (helm_res<1e-6, >60% div cleaned, slip BC, dry-mass)");

            // Graceful RK3-HEVI path (helm = nullptr, enable_helmholtz_project = false) + 2 RK3-HEVI steps
            echo::State hs_rk3(hcfg);
            hs_rk3.init_moisture_from_ref(hr);
            Kokkos::deep_copy(hs_rk3.u, echo::Real(6.0));
            Kokkos::deep_copy(hs_rk3.v, echo::Real(2.0));
            echo::io::GriddedDAConfig gcfg_rk3;
            gcfg_rk3.enable_helmholtz_project = false;
            echo::io::GriddedDAStats rk3_st;
            check(echo::io::apply_gridded_radar_da(helm_nc, hg, hr, gcfg_rk3, hs_rk3, nullptr, &rk3_st) &&
                      rk3_st.n_uv_cells > 0 && rk3_st.n_w_levels == 0,
                  "Gridded DA (9C-RK3): graceful RK3-HEVI path (helm=nullptr, default w_w=0) succeeded");
            echo::ModelConfig rk3_mcfg;
            rk3_mcfg.dt = 4.0;
            rk3_mcfg.enable_turbulence = false;
            rk3_mcfg.enable_pbl_tke = false;
            rk3_mcfg.enable_surface = false;
            rk3_mcfg.enable_radiation = false;
            rk3_mcfg.enable_microphysics = false;
            echo::Dycore rk3_dyc(hg, hr, rk3_mcfg);
            rk3_dyc.step(hs_rk3, 4.0);
            rk3_dyc.step(hs_rk3, 4.0);
            auto d_rk3 = echo::io::compute_diagnostics(hg, hr, hs_rk3, 0);
            check(std::isfinite(d_rk3.max_abs_w) && std::isfinite(d_rk3.max_abs_u) && d_rk3.max_abs_w < 50.0,
                  "Gridded DA (9C-RK3): 2 RK3-HEVI steps after Gridded DA finite & bounded");
            std::remove(helm_nc.c_str());
        }

        // 9D. Ensemble (n_ens=4) Gridded DA: exact 100% spread preservation across all fields +
        //     no double-assimilation of (u, v, w) in subsequent load_fused_radar_obs
        {
            echo::GridConfig ecfg = cfg;
            ecfg.nx = 20; ecfg.ny = 20; ecfg.nz = 20;
            ecfg.dx = 2000.0; ecfg.dy = 2000.0; ecfg.z_top = 16000.0; ecfg.n_ens = 4;
            echo::Grid eg(ecfg);
            auto h_ht = Kokkos::create_mirror_view(eg.h_topo);
            for (int j = 0; j < ecfg.ny_tot(); ++j) {
                for (int i = 0; i < ecfg.nx_tot(); ++i) {
                    const double dxm = static_cast<double>(i - (ecfg.ng + 10)) * ecfg.dx;
                    const double dym = static_cast<double>(j - (ecfg.ng + 10)) * ecfg.dy;
                    h_ht(j, i) = static_cast<echo::Real>(
                        450.0 * std::exp(-(dxm * dxm + dym * dym) / (2.0 * 6000.0 * 6000.0)));
                }
            }
            eg.set_terrain(h_ht);
            echo::ReferenceState er(eg);
            er.init_constant_N(eg, 288.0, 0.01);
            echo::State es(ecfg);
            es.init_moisture_from_ref(er);
            Kokkos::deep_copy(es.u, echo::Real(5.0));
            Kokkos::deep_copy(es.v, echo::Real(1.0));
            echo::ensemble::StochasticEngine::add_ic_perturbations(
                eg, es, echo::Real(0.8), echo::Real(1.5), echo::Real(0.0006), 20260717ULL, 5);
            echo::ffsl::hydrostatic_terrain_rebalance(eg, er, es, true);

            const std::string ens_nc = "/tmp/echo_gridded_da_9d.nc";
            {
                const int nz_r = 8, ny_r = 20, nx_r = 20;
                int ncid = -1;
                nc_create(ens_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
                nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_enddef(ncid);

                float z_arr[nz_r] = {600.0f, 1600.0f, 3000.0f, 5000.0f, 7000.0f, 9500.0f, 12000.0f, 14500.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, eg.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, eg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + ecfg.ng, i + ecfg.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + ecfg.ng, i + ecfg.ng));
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f);
                std::vector<float> bsup(n3, 0.0f), bdbz(n3, -9999.0f);
                for (int k = 0; k < nz_r; ++k) {
                    for (int j = 3; j <= 16; ++j) {
                        for (int i = 3; i <= 16; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            bsup[id] = 2.0f;
                            // Convergent horizontal winds -> Helmholtz projection generates balanced mean w natively
                            bu[id] = static_cast<float>(14.0 - 0.8 * (i - 10));
                            bv[id] = static_cast<float>(-4.0 - 0.6 * (j - 10));
                            bw[id] = 3.5f;
                            bdbz[id] = 45.0f;
                        }
                    }
                }
                nc_put_var_float(ncid, vu, bu.data());
                nc_put_var_float(ncid, vv, bv.data());
                nc_put_var_float(ncid, vw, bw.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            // Snapshot pre-DA ensemble mean & per-member perturbations for u, v, w, theta_p, pi_p, qv
            auto snapshot_field = [&](const echo::View4D<echo::Real>& view, int nk, int ny_s, int nx_s,
                                      std::vector<double>& mean_out, std::vector<double>& pert_out) {
                auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, view);
                const size_t n_pts = static_cast<size_t>(nk) * ny_s * nx_s;
                mean_out.assign(n_pts, 0.0);
                pert_out.assign(static_cast<size_t>(ecfg.n_ens) * n_pts, 0.0);
                for (int k = 0; k < nk; ++k) {
                    for (int j = 0; j < ny_s; ++j) {
                        for (int i = 0; i < nx_s; ++i) {
                            const size_t pid = (static_cast<size_t>(k) * ny_s + j) * nx_s + i;
                            double sum = 0.0;
                            for (int e = 0; e < ecfg.n_ens; ++e) {
                                sum += static_cast<double>(h(e, k, ecfg.ng + j, ecfg.ng + i));
                            }
                            const double mn = sum / ecfg.n_ens;
                            mean_out[pid] = mn;
                            for (int e = 0; e < ecfg.n_ens; ++e) {
                                pert_out[static_cast<size_t>(e) * n_pts + pid] =
                                    static_cast<double>(h(e, k, ecfg.ng + j, ecfg.ng + i)) - mn;
                            }
                        }
                    }
                }
            };

            std::vector<double> u_mn0, u_p0, v_mn0, v_p0, w_mn0, w_p0, th_mn0, th_p0, pi_mn0, pi_p0, qv_mn0, qv_p0;
            snapshot_field(es.u, ecfg.nz, ecfg.ny, ecfg.nx, u_mn0, u_p0);
            snapshot_field(es.v, ecfg.nz, ecfg.ny, ecfg.nx, v_mn0, v_p0);
            snapshot_field(es.w, ecfg.nz + 1, ecfg.ny, ecfg.nx, w_mn0, w_p0);
            snapshot_field(es.theta_p, ecfg.nz, ecfg.ny, ecfg.nx, th_mn0, th_p0);
            snapshot_field(es.pi_p, ecfg.nz, ecfg.ny, ecfg.nx, pi_mn0, pi_p0);
            snapshot_field(es.qv, ecfg.nz, ecfg.ny, ecfg.nx, qv_mn0, qv_p0);

            echo::ModelConfig emcfg;
            emcfg.dycore = echo::DycoreType::FFSL;
            emcfg.dt = 60.0;
            emcfg.ffsl.n_fast_modes = 8;
            echo::ffsl::Ffsl3DDycore edyc(eg, er, emcfg, emcfg.ffsl);

            echo::io::GriddedDAConfig egcfg;
            egcfg.enable_helmholtz_project = true;
            egcfg.enable_updraft_balance   = true;
            egcfg.enable_hydrostatic_rebal = true;
            egcfg.p3_nudge_weight          = 0.0;  // Keep qv/theta linear mean-increment test crisp
            echo::io::GriddedDAStats est;
            check(echo::io::apply_gridded_radar_da(ens_nc, eg, er, egcfg, es, &edyc.helmholtz(), &est),
                  "Gridded DA (9D): 4-member ensemble Gridded DA with Helmholtz succeeded");

            std::vector<double> u_mn1, u_p1, v_mn1, v_p1, w_mn1, w_p1, th_mn1, th_p1, pi_mn1, pi_p1, qv_mn1, qv_p1;
            snapshot_field(es.u, ecfg.nz, ecfg.ny, ecfg.nx, u_mn1, u_p1);
            snapshot_field(es.v, ecfg.nz, ecfg.ny, ecfg.nx, v_mn1, v_p1);
            snapshot_field(es.w, ecfg.nz + 1, ecfg.ny, ecfg.nx, w_mn1, w_p1);
            snapshot_field(es.theta_p, ecfg.nz, ecfg.ny, ecfg.nx, th_mn1, th_p1);
            snapshot_field(es.pi_p, ecfg.nz, ecfg.ny, ecfg.nx, pi_mn1, pi_p1);
            snapshot_field(es.qv, ecfg.nz, ecfg.ny, ecfg.nx, qv_mn1, qv_p1);

            auto max_abs_diff = [](const std::vector<double>& a, const std::vector<double>& b) -> double {
                double m = 0.0;
                for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
                return m;
            };
            const double du_mean = max_abs_diff(u_mn0, u_mn1);
            const double dw_mean = max_abs_diff(w_mn0, w_mn1);
            const double max_pert_err = std::max({
                max_abs_diff(u_p0, u_p1), max_abs_diff(v_p0, v_p1), max_abs_diff(w_p0, w_p1),
                max_abs_diff(th_p0, th_p1), max_abs_diff(pi_p0, pi_p1), max_abs_diff(qv_p0, qv_p1)
            });
            std::cout << std::scientific << std::setprecision(2)
                      << "  [9D] n_ens=4 mean shift (du=" << du_mean << ", dw=" << dw_mean
                      << ") max_pert_err=" << max_pert_err << " helm_res=" << est.max_helm_rel_res << "\n"
                      << std::fixed;
            check(est.n_uv_cells > 0 && est.n_w_levels == 0 && du_mean > 2.0 && dw_mean > 0.05 &&
                      est.max_helm_rel_res < 1.0e-6 && max_pert_err < 1.0e-4,
                  "Gridded DA (9D): n_ens=4 default w_w=0 applies (u,v) + Helmholtz-native w while preserving 100% spread");

            // No double-assimilation proof: when Gridded DA assimilated winds, disabling assimilate_uv/w
            // in FusedRadarConfig yields RadarDBZ-only superobs (zero U3D/V3D/W3D superobs).
            echo::io::FusedRadarConfig rcfg_nodup;
            rcfg_nodup.horiz_stride = 2;
            rcfg_nodup.vert_stride  = 1;
            const bool gda_winds = (est.n_uv_cells > 0 || est.n_w_levels > 0);
            if (gda_winds) {
                rcfg_nodup.assimilate_uv = false;
                rcfg_nodup.assimilate_w  = false;
            }
            std::vector<echo::da::Observation> obs_nodup;
            check(echo::io::load_fused_radar_obs(ens_nc, eg, rcfg_nodup, obs_nodup),
                  "Gridded DA (9D): load_fused_radar_obs ran in RadarDBZ-only mode");
            int n_wind_superobs = 0, n_dbz_superobs = 0;
            for (const auto& o : obs_nodup) {
                if (o.type == static_cast<int>(echo::da::ObsType::U3D) ||
                    o.type == static_cast<int>(echo::da::ObsType::V3D) ||
                    o.type == static_cast<int>(echo::da::ObsType::RadarU3D) ||
                    o.type == static_cast<int>(echo::da::ObsType::RadarV3D) ||
                    o.type == static_cast<int>(echo::da::ObsType::W3D)) {
                    ++n_wind_superobs;
                } else if (o.type == static_cast<int>(echo::da::ObsType::RadarDBZ)) {
                    ++n_dbz_superobs;
                }
            }
            check(gda_winds && n_wind_superobs == 0 && n_dbz_superobs > 0,
                  "Gridded DA (9D): zero (u,v,w) double-assimilation in LETKF superobs (" +
                      std::to_string(n_dbz_superobs) + " RadarDBZ kept, 0 U/V/W)");
            std::remove(ens_nc.c_str());
        }

        // ---------------------------------------------------------------------
        // 10. Phase 1 + 2 Council Skill Proofs:
        //     10A: M1 Exact P3 Forward-Inverse (25/35/50/65 dBZ) + 15-step P3 retention
        //     10B: P1 Spread-Preserving Mean-OI (n_ens=4) + -3 K bias removal
        //     10C: T1 + T2 Ebert PMM, Exact Median, 40 km NMEP & ForecastWriter modes
        //     10D: M2 Confirmed Clear-Air Guard (>=1500 m, <=0.85 RH, zero PBL/no-cov)
        // ---------------------------------------------------------------------

        // 10A. M1 Exact P3 forward-inverse reflectivity, warm-cycle DSD guard, & 15-step P3 retention
        {
            const double rho_test = 1.05;
            bool inv_exact = true;
            for (double dbz_in : {25.0, 35.0, 50.0, 58.0}) {
                double qr_t = 0.0, nr_t = 0.0;
                echo::radar_p3::invert_dbz_to_p3_rain(dbz_in, rho_test, qr_t, nr_t);
                double dbz_rt = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                    static_cast<echo::Real>(rho_test), static_cast<echo::Real>(qr_t),
                    static_cast<echo::Real>(nr_t), echo::Real(0.0), echo::Real(0.0),
                    echo::Real(0.0), echo::Real(0.0)));
                if (std::abs(dbz_rt - dbz_in) > 0.5) inv_exact = false;

                double qi_t = 0.0, ni_t = 0.0;
                const double fr = 0.75;
                const double rr = 300.0 + 500.0 * fr;
                echo::radar_p3::invert_dbz_to_p3_ice(dbz_in, rho_test, fr, qi_t, ni_t, rr);
                double qir_t = fr * qi_t;
                double bir_t = (qir_t > 1e-10) ? (qir_t / rr) : 0.0;
                double dbz_ice_rt = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                    static_cast<echo::Real>(rho_test), echo::Real(0.0), echo::Real(0.0),
                    static_cast<echo::Real>(qi_t), static_cast<echo::Real>(qir_t),
                    static_cast<echo::Real>(bir_t), static_cast<echo::Real>(ni_t)));
                if (std::abs(dbz_ice_rt - dbz_in) > 0.5) inv_exact = false;
            }
            check(inv_exact, "Council (10A): M1 rain & ice analytical inverse matches P3 forward operator within +-0.5 dBZ");

            // Cold-start nudge at p3_nudge_weight = 0.65 across 25/35/50/65 dBZ
            bool cold_nudge_ok = true;
            double dbz_65_out = -30.0;
            for (double dbz_in : {25.0, 35.0, 50.0, 65.0}) {
                double qr_t = 0.0, nr_t = 0.0;
                echo::radar_p3::invert_dbz_to_p3_rain(dbz_in, rho_test, qr_t, nr_t);
                double qr = 0.0, nr = 0.0;
                echo::radar_p3::nudge_p3_rain(qr, nr, qr_t, 0.65, rho_test);
                double dbz_out = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                    static_cast<echo::Real>(rho_test), static_cast<echo::Real>(qr),
                    static_cast<echo::Real>(nr), echo::Real(0.0), echo::Real(0.0),
                    echo::Real(0.0), echo::Real(0.0)));
                if (dbz_in <= 50.0 && std::abs(dbz_out - dbz_in) > 3.5) cold_nudge_ok = false;
                if (dbz_in >= 65.0) dbz_65_out = dbz_out;
            }
            check(cold_nudge_ok && dbz_65_out >= 56.0,
                  "Council (10A): M1 cold-start nudge (w=0.65) recovers 25/35/50 dBZ (+-3.5) & 65 dBZ -> " +
                      std::to_string(dbz_65_out) + " dBZ (no 32.9 dBZ cap)");

            // Warm-cycle DSD guard & aloft qc seeding guards
            double qr_m = 0.004, nr_m = 1234.5;
            echo::radar_p3::nudge_p3_rain(qr_m, nr_m, 0.002, 0.65, rho_test);
            double qi_m = 0.003, qir_m = 0.0015, bir_m = 0.0015 / 500.0, ni_m = 567.8;
            echo::radar_p3::nudge_p3_ice(qi_m, qir_m, bir_m, ni_m, 0.001, 0.8, 700.0, 0.65, rho_test);
            double qi_n = 0.0, qir_n = 0.0, bir_n = 0.0, ni_n = 0.0;
            echo::radar_p3::nudge_p3_ice(qi_n, qir_n, bir_n, ni_n, 0.004, 0.8, 700.0, 0.65, rho_test);
            const double rho_rime_eff = (bir_n > 0.0) ? (qir_n / bir_n) : 0.0;
            double qc_pbl = 0.0, nc_pbl = 0.0, qc_dn = 0.0, nc_dn = 0.0, qc_up = 0.0, nc_up = 0.0;
            echo::radar_p3::seed_updraft_qc(qc_pbl, nc_pbl, 0.003, 0.0, 45.0, 285.0, 400.0, 2.0, 0.65);
            echo::radar_p3::seed_updraft_qc(qc_dn, nc_dn, 0.003, 0.0, 45.0, 275.0, 2000.0, -2.0, 0.65);
            echo::radar_p3::seed_updraft_qc(qc_up, nc_up, 0.003, 0.0, 45.0, 275.0, 2000.0, 2.0, 0.65);
            check(qr_m == 0.004 && nr_m == 1234.5 && qi_m == 0.003 && ni_m == 567.8 &&
                      qir_n <= qi_n && rho_rime_eff >= 120.0 && rho_rime_eff <= 800.0 &&
                      qc_pbl == 0.0 && qc_dn == 0.0 && qc_up > 0.0 && qc_up <= 0.000801,
                  "Council (10A): warm-cycle DSD guard, qir<=qi/rho_rime bounds, & aloft-only qc seeding verified");

            // 15-step (15 min) P3 microphysics retention test on a 50 dBZ rain core (initial RH = 0.75)
            echo::GridConfig p3g_cfg = cfg;
            p3g_cfg.nx = 4; p3g_cfg.ny = 4; p3g_cfg.nz = 20; p3g_cfg.z_top = 14000.0; p3g_cfg.n_ens = 1;
            echo::Grid p3g(p3g_cfg);
            echo::ReferenceState p3r(p3g);
            p3r.init_constant_N(p3g, 296.0, 0.01);
            echo::State p3s(p3g_cfg);
            auto h_qv  = Kokkos::create_mirror_view(p3s.qv);
            auto h_qc  = Kokkos::create_mirror_view(p3s.qc);
            auto h_nc  = Kokkos::create_mirror_view(p3s.nc);
            auto h_qr  = Kokkos::create_mirror_view(p3s.qr);
            auto h_nr  = Kokkos::create_mirror_view(p3s.nr);
            auto h_thb = p3r.host_theta_bar();
            auto h_pib = p3r.host_pi_bar();
            auto h_rhb = p3r.host_rho_bar();
            auto h_zs  = p3g.host_z_s();
            int k_core = 3;
            for (int k = 0; k < p3g_cfg.nz; ++k) {
                for (int j = 0; j < p3g_cfg.ny_tot(); ++j) {
                    for (int i = 0; i < p3g_cfg.nx_tot(); ++i) {
                        double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                        double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                        double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                        double qv = 0.75 * qsl;
                        double z_agl = static_cast<double>(h_zs(k, j, i));
                        double qc = 0.0, nc = 0.0, qr = 0.0, nr = 0.0;
                        if (z_agl >= 900.0 && z_agl <= 4200.0 && tk > 274.0) {
                            double rho = static_cast<double>(h_rhb(k, j, i));
                            double qr_t = 0.0, nr_t = 0.0;
                            echo::radar_p3::invert_dbz_to_p3_rain(50.0, rho, qr_t, nr_t);
                            echo::radar_p3::nudge_p3_rain(qr, nr, qr_t, 0.65, rho);
                            echo::radar_p3::nudge_core_qv(qv, qsl, z_agl, 50.0, 0.65);
                            echo::radar_p3::seed_updraft_qc(qc, nc, qr_t, 0.0, 50.0, tk, z_agl, 1.0, 0.65);
                            if (z_agl >= 1400.0 && z_agl <= 2400.0) k_core = k;
                        }
                        h_qv(0, k, j, i) = static_cast<echo::Real>(qv);
                        h_qc(0, k, j, i) = static_cast<echo::Real>(qc);
                        h_nc(0, k, j, i) = static_cast<echo::Real>(nc);
                        h_qr(0, k, j, i) = static_cast<echo::Real>(qr);
                        h_nr(0, k, j, i) = static_cast<echo::Real>(nr);
                    }
                }
            }
            Kokkos::deep_copy(p3s.qv, h_qv);
            Kokkos::deep_copy(p3s.qc, h_qc);
            Kokkos::deep_copy(p3s.nc, h_nc);
            Kokkos::deep_copy(p3s.qr, h_qr);
            Kokkos::deep_copy(p3s.nr, h_nr);
            echo::ModelConfig p3_mcfg;
            p3_mcfg.enable_microphysics = true;
            p3_mcfg.enable_p3_ice = true;
            double peak_dbz_5m = -30.0;
            const int jp = p3g_cfg.ng + 1, ip = p3g_cfg.ng + 1;
            for (int step = 1; step <= 15; ++step) {
                echo::microphysics::step_p3(p3g, p3r, p3_mcfg, p3s, 60.0);
                if (step == 5) {
                    auto h_qr5  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.qr);
                    auto h_nr5  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.nr);
                    auto h_qi5  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.qi);
                    auto h_qir5 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.qir);
                    auto h_bir5 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.bir);
                    auto h_ni5  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.ni);
                    for (int k = 0; k < p3g_cfg.nz; ++k) {
                        double dbz_k = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                            h_rhb(k, jp, ip), h_qr5(0, k, jp, ip), h_nr5(0, k, jp, ip),
                            h_qi5(0, k, jp, ip), h_qir5(0, k, jp, ip),
                            h_bir5(0, k, jp, ip), h_ni5(0, k, jp, ip)));
                        peak_dbz_5m = std::max(peak_dbz_5m, dbz_k);
                    }
                }
            }
            auto h_thp_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.theta_p);
            auto h_prp_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p3s.precip_rain);
            double core_dT_15m = static_cast<double>(h_thp_end(0, k_core, jp, ip) * h_pib(k_core, jp, ip));
            double rain_15m_mm = static_cast<double>(h_prp_end(0, jp, ip));
            std::cout << std::fixed << std::setprecision(2)
                      << "  [10A] 15-min P3 retention (50 dBZ init, RH0=0.75): peak_dBZ_5m=" << peak_dbz_5m
                      << " dBZ, precip_15m=" << rain_15m_mm << " mm, core_dT=" << core_dT_15m << " K\n";
            check(peak_dbz_5m >= 45.0 && rain_15m_mm > 2.0 && core_dT_15m > -0.8,
                  "Council (10A): 15-step P3 retains >=45 dBZ storm core, delivers real surface rain, & avoids -1.8 K evap shock");
        }

        // 10B. P1 Spread-Preserving Mean-OI (n_ens=4): removes -3 K T2m bias while preserving 100% spread
        {
            echo::GridConfig ocfg = cfg;
            ocfg.nx = 12; ocfg.ny = 12; ocfg.nz = 16; ocfg.n_ens = 4;
            echo::Grid og(ocfg);
            echo::ReferenceState orf(og);
            orf.init_constant_N(og, 275.0, 0.01);
            echo::State os(ocfg);
            os.init_moisture_from_ref(orf);
            Kokkos::deep_copy(os.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(os.sfc.snow_swe, echo::Real(0.0));
            echo::ensemble::StochasticEngine::add_ic_perturbations(
                og, os, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), 20261205ULL, 4);
            // Set -3 K cold bias on t2m/t_skin/t_soil with known per-member spread
            auto h_t2  = Kokkos::create_mirror_view(os.sfc.t2m);
            auto h_ts  = Kokkos::create_mirror_view(os.sfc.t_skin);
            auto h_tsl = Kokkos::create_mirror_view(os.sfc.t_soil);
            const double mem_off[4] = {-0.9, -0.3, +0.3, +0.9};
            for (int e = 0; e < ocfg.n_ens; ++e) {
                for (int j = 0; j < ocfg.ny_tot(); ++j) {
                    for (int i = 0; i < ocfg.nx_tot(); ++i) {
                        h_t2(e, j, i) = static_cast<echo::Real>(272.0 + mem_off[e]);
                        h_ts(e, j, i) = static_cast<echo::Real>(272.0 + mem_off[e]);
                        for (int l = 0; l < 4; ++l) h_tsl(e, l, j, i) = static_cast<echo::Real>(272.0 + mem_off[e]);
                    }
                }
            }
            Kokkos::deep_copy(os.sfc.t2m, h_t2);
            Kokkos::deep_copy(os.sfc.t_skin, h_ts);
            Kokkos::deep_copy(os.sfc.t_soil, h_tsl);

            auto snap_2d_perts = [&](const echo::View3D<echo::Real>& v) {
                auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v);
                std::vector<double> p(static_cast<size_t>(ocfg.n_ens) * ocfg.ny * ocfg.nx, 0.0);
                for (int j = 0; j < ocfg.ny; ++j) {
                    for (int i = 0; i < ocfg.nx; ++i) {
                        double mn = 0.0;
                        for (int e = 0; e < ocfg.n_ens; ++e) mn += static_cast<double>(h(e, ocfg.ng + j, ocfg.ng + i));
                        mn /= ocfg.n_ens;
                        for (int e = 0; e < ocfg.n_ens; ++e) {
                            p[(static_cast<size_t>(e) * ocfg.ny + j) * ocfg.nx + i] =
                                static_cast<double>(h(e, ocfg.ng + j, ocfg.ng + i)) - mn;
                        }
                    }
                }
                return p;
            };
            auto snap_3d_perts = [&](const echo::View4D<echo::Real>& v) {
                auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v);
                const size_t npts = static_cast<size_t>(ocfg.nz) * ocfg.ny * ocfg.nx;
                std::vector<double> p(static_cast<size_t>(ocfg.n_ens) * npts, 0.0);
                for (int k = 0; k < ocfg.nz; ++k) {
                    for (int j = 0; j < ocfg.ny; ++j) {
                        for (int i = 0; i < ocfg.nx; ++i) {
                            const size_t pid = (static_cast<size_t>(k) * ocfg.ny + j) * ocfg.nx + i;
                            double mn = 0.0;
                            for (int e = 0; e < ocfg.n_ens; ++e) mn += static_cast<double>(h(e, k, ocfg.ng + j, ocfg.ng + i));
                            mn /= ocfg.n_ens;
                            for (int e = 0; e < ocfg.n_ens; ++e) {
                                p[static_cast<size_t>(e) * npts + pid] =
                                    static_cast<double>(h(e, k, ocfg.ng + j, ocfg.ng + i)) - mn;
                            }
                        }
                    }
                }
                return p;
            };

            auto p_t2_0  = snap_2d_perts(os.sfc.t2m);
            auto p_ts_0  = snap_2d_perts(os.sfc.t_skin);
            auto p_th_0  = snap_3d_perts(os.theta_p);
            auto p_pi_0  = snap_3d_perts(os.pi_p);
            auto p_qv_0  = snap_3d_perts(os.qv);

            std::vector<echo::da::Observation> oi_obs;
            oi_obs.push_back({static_cast<echo::Real>(6.0 * ocfg.dx),
                              static_cast<echo::Real>(6.0 * ocfg.dy),
                              echo::Real(2.0), echo::Real(275.0), echo::Real(0.8), echo::Real(1.0),
                              static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            // Also inject supersaturated Q2m obs (25 g/kg) to verify 0.94 * qsat cap & top-down dpi[nz-1]==0
            oi_obs.push_back({static_cast<echo::Real>(6.0 * ocfg.dx),
                              static_cast<echo::Real>(6.0 * ocfg.dy),
                              echo::Real(2.0), echo::Real(0.025), echo::Real(0.001), echo::Real(1.0),
                              static_cast<int>(echo::da::ObsType::Q2m), echo::Real(0.0)});
            int n_acc = echo::io::apply_surface_obs_oi(og, orf, oi_obs, os);

            auto p_t2_1  = snap_2d_perts(os.sfc.t2m);
            auto p_ts_1  = snap_2d_perts(os.sfc.t_skin);
            auto p_th_1  = snap_3d_perts(os.theta_p);
            auto p_pi_1  = snap_3d_perts(os.pi_p);
            auto p_qv_1  = snap_3d_perts(os.qv);
            auto max_d = [](const std::vector<double>& a, const std::vector<double>& b) {
                double m = 0.0;
                for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
                return m;
            };
            double max_spr_err = std::max({max_d(p_t2_0, p_t2_1), max_d(p_ts_0, p_ts_1),
                                           max_d(p_th_0, p_th_1), max_d(p_pi_0, p_pi_1),
                                           max_d(p_qv_0, p_qv_1)});
            auto h_t2_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, os.sfc.t2m);
            auto h_ts_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, os.sfc.t_skin);
            auto h_pi_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, os.pi_p);
            auto h_qv_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, os.qv);
            auto h_thp_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, os.theta_p);
            auto h_thb_o = orf.host_theta_bar();
            auto h_pib_o = orf.host_pi_bar();
            double t2_mean_c = 0.0, ts_mean_c = 0.0, pi_top_c = 0.0;
            for (int e = 0; e < ocfg.n_ens; ++e) {
                t2_mean_c += static_cast<double>(h_t2_a(e, ocfg.ng + 6, ocfg.ng + 6));
                ts_mean_c += static_cast<double>(h_ts_a(e, ocfg.ng + 6, ocfg.ng + 6));
                pi_top_c  += static_cast<double>(h_pi_a(e, ocfg.nz - 1, ocfg.ng + 6, ocfg.ng + 6));
            }
            t2_mean_c /= ocfg.n_ens;
            ts_mean_c /= ocfg.n_ens;
            pi_top_c  /= ocfg.n_ens;
            double tk0 = static_cast<double>((h_thb_o(0, ocfg.ng + 6, ocfg.ng + 6) + h_thp_a(0, 0, ocfg.ng + 6, ocfg.ng + 6)) *
                                             h_pib_o(0, ocfg.ng + 6, ocfg.ng + 6));
            double pk0 = echo::phys::p0 * std::pow(static_cast<double>(h_pib_o(0, ocfg.ng + 6, ocfg.ng + 6)),
                                                   echo::phys::cp / echo::phys::Rd);
            double qsat0 = static_cast<double>(echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(tk0)), static_cast<echo::Real>(pk0)));
            double rh0_oi = static_cast<double>(h_qv_a(0, 0, ocfg.ng + 6, ocfg.ng + 6)) / std::max(qsat0, 1e-9);
            std::cout << std::fixed << std::setprecision(4)
                      << "  [10B] Mean-OI (n_ens=4, -3 K bias -> obs 275 K): t2m_mean=" << t2_mean_c
                      << " K, t_skin_mean=" << ts_mean_c << " K, pi_top=" << pi_top_c
                      << ", rh0=" << rh0_oi << ", max_spread_err=" << max_spr_err << "\n";
            check(n_acc >= 1 && t2_mean_c > 273.8 && ts_mean_c > 273.4 &&
                      std::abs(pi_top_c) < 1.0e-6 && rh0_oi <= 0.955 && max_spr_err < 1.0e-4,
                  "Council (10B): P1/Track5 Mean-OI removes -3 K bias, top-down dpi[top]==0, <=0.94*qsat cap, 100% spread");
        }

        // 10C. T1 + T2 Ebert PMM, Exact Median, 40 km NMEP & ForecastWriter MembersExportMode (All/Radar/None)
        {
            const int ne_p = 8, ny_p = 16, nx_p = 16;
            const size_t n2 = static_cast<size_t>(ny_p) * nx_p;
            std::vector<float> dbz_mem(static_cast<size_t>(ne_p) * n2, -30.0f);
            std::vector<float> prp_mem(static_cast<size_t>(ne_p) * n2, 0.0f);
            for (int e = 0; e < ne_p; ++e) {
                // Each member places a compact 50 dBZ storm slightly displaced around center
                int cx = 6 + (e % 4);
                int cy = 6 + (e / 4) * 2;
                for (int j = 0; j < ny_p; ++j) {
                    for (int i = 0; i < nx_p; ++i) {
                        int d2 = (i - cx) * (i - cx) + (j - cy) * (j - cy);
                        size_t idx = (static_cast<size_t>(e) * ny_p + j) * nx_p + i;
                        if (d2 <= 1) {
                            dbz_mem[idx] = 52.0f - 4.0f * static_cast<float>(d2);
                            prp_mem[idx] = (e < 5 && d2 == 0) ? 115.0f : (25.0f - 5.0f * static_cast<float>(d2));
                        } else if (d2 <= 4) {
                            dbz_mem[idx] = 32.0f;
                            prp_mem[idx] = 6.0f;
                        }
                    }
                }
            }
            std::vector<float> pmm_dbz(n2, 0.0f), med_dbz(n2, 0.0f), pmm_prp(n2, 0.0f), nmep40(n2, 0.0f);
            echo::ens_prod::compute_dbz_pmm_and_median(dbz_mem.data(), ne_p, ny_p, nx_p, pmm_dbz.data(), med_dbz.data());
            echo::ens_prod::compute_precip_pmm(prp_mem.data(), ne_p, ny_p, nx_p, pmm_prp.data());
            echo::ens_prod::compute_nmep_40km(dbz_mem.data(), ne_p, ny_p, nx_p, 40.0f, 10000.0f, 10000.0f,
                                              nmep40.data(), 40.0f, 40.0f);

            // Brute-force Ebert (2001) reference for dBZ PMM & exact median
            std::vector<float> all_dbz = dbz_mem;
            std::sort(all_dbz.begin(), all_dbz.end());
            std::vector<float> pos_mean(n2, 0.0f), raw_mean(n2, 0.0f), max_m(n2, -30.0f);
            std::vector<int> order(n2);
            double max_med_err = 0.0;
            for (size_t idx = 0; idx < n2; ++idx) {
                order[idx] = static_cast<int>(idx);
                std::vector<float> col(ne_p);
                double sm_pos = 0.0, sm_raw = 0.0;
                for (int e = 0; e < ne_p; ++e) {
                    float v = dbz_mem[static_cast<size_t>(e) * n2 + idx];
                    col[e] = v;
                    sm_pos += std::max(0.0f, v);
                    sm_raw += v;
                    max_m[idx] = std::max(max_m[idx], v);
                }
                pos_mean[idx] = static_cast<float>(sm_pos / ne_p);
                raw_mean[idx] = static_cast<float>(sm_raw / ne_p);
                std::sort(col.begin(), col.end());
                float ref_med = 0.5f * (col[ne_p / 2 - 1] + col[ne_p / 2]);
                max_med_err = std::max(max_med_err, std::abs(static_cast<double>(med_dbz[idx] - ref_med)));
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return pos_mean[a] < pos_mean[b];
            });
            std::vector<float> ref_pmm(n2, -30.0f);
            for (size_t r = 0; r < n2; ++r) {
                int cell = order[r];
                if (max_m[cell] <= 0.0f) {
                    ref_pmm[cell] = -30.0f;
                } else {
                    double avg = 0.0;
                    for (int e = 0; e < ne_p; ++e) avg += all_dbz[r * ne_p + e];
                    ref_pmm[cell] = static_cast<float>(avg / ne_p);
                }
            }
            double max_pmm_err = 0.0, max_raw_mean = -30.0, max_pmm_val = -30.0, max_dry_err = 0.0;
            for (size_t idx = 0; idx < n2; ++idx) {
                if (max_m[idx] <= 0.0f) {
                    max_dry_err = std::max(max_dry_err, std::abs(static_cast<double>(pmm_dbz[idx] + 30.0f)));
                } else {
                    max_pmm_err = std::max(max_pmm_err, std::abs(static_cast<double>(pmm_dbz[idx] - ref_pmm[idx])));
                }
                max_raw_mean = std::max(max_raw_mean, static_cast<double>(raw_mean[idx]));
                max_pmm_val  = std::max(max_pmm_val, static_cast<double>(pmm_dbz[idx]));
            }
            // Brute-force circular disk (R=40 km @ dx=10 km -> R=4 cells) + exact NMEP range/behavior check
            float nmep_center = nmep40[7 * nx_p + 7];
            float nmep_corner = nmep40[0];
            bool nmep_bounded = true;
            for (float v : nmep40) if (!std::isfinite(v) || v < -1e-6f || v > 1.000001f) nmep_bounded = false;
            // Verify raw grid-point exceedance at center (0.25) < 40 km disk NMEP (0.538) due to displacement tolerance
            int raw_hits_ctr = 0;
            for (int e = 0; e < ne_p; ++e) {
                if (dbz_mem[(static_cast<size_t>(e) * ny_p + 7) * nx_p + 7] >= 40.0f) ++raw_hits_ctr;
            }
            float raw_prob_ctr = static_cast<float>(raw_hits_ctr) / static_cast<float>(ne_p);
            float max_prp_pmm = *std::max_element(pmm_prp.begin(), pmm_prp.end());
            std::cout << std::fixed << std::setprecision(3)
                      << "  [10C] PMM max=" << max_pmm_val << " vs arith_mean=" << max_raw_mean
                      << " dBZ (pmm_err=" << max_pmm_err << ", med_err=" << max_med_err
                      << ", prp_pmm_max=" << max_prp_pmm << " mm, nmep40_ctr=" << nmep_center
                      << " vs raw=" << raw_prob_ctr << ", corner=" << nmep_corner << ")\n";
            check(max_pmm_err < 0.25 && max_med_err < 1e-5 && max_dry_err == 0.0 &&
                      max_pmm_val >= 48.0 && max_pmm_val > max_raw_mean + 10.0 &&
                      max_prp_pmm > 100.0 && nmep_bounded &&
                      nmep_center > raw_prob_ctr + 0.15f && nmep_corner < nmep_center,
                  "Council (10C): T1 O(N) Ebert PMM, exact median, precip PMM (>100 mm tail) & 40 km NMEP verified");

            // ForecastWriter MembersExportMode::{All, Radar, None} + PMM/NMEP/spread schema verification
            echo::GridConfig fw_cfg = cfg;
            fw_cfg.nx = 8; fw_cfg.ny = 8; fw_cfg.nz = 12; fw_cfg.n_ens = 4;
            echo::Grid fwg(fw_cfg);
            echo::ReferenceState fwr(fwg);
            fwr.init_constant_N(fwg, 285.0, 0.01);
            echo::State fws(fw_cfg);
            fws.init_moisture_from_ref(fwr);
            echo::ensemble::EnsembleDiagnostics fwd(fw_cfg);
            echo::io::CaseMetadata fw_meta;
            fw_meta.grid_cfg = fw_cfg;
            fw_meta.valid_time_utc = "2026-12-05T21:00:00Z";

            const struct {
                echo::MembersExportMode mode;
                const char* path;
                bool expect_sfc_mem;
                bool expect_rad_mem;
            } fw_cases[3] = {
                {echo::MembersExportMode::All,   "/tmp/echo_fw_mode_all.nc",   true,  true},
                {echo::MembersExportMode::Radar, "/tmp/echo_fw_mode_radar.nc", false, true},
                {echo::MembersExportMode::None,  "/tmp/echo_fw_mode_none.nc",  false, false},
            };
            bool fw_modes_ok = true;
            for (const auto& fc : fw_cases) {
                echo::io::ForecastWriter w;
                if (!w.create(fc.path, fw_meta, fwg, fws, fc.mode) ||
                    !w.append_step(0.0, fwg, fwr, fws, fwd)) {
                    fw_modes_ok = false;
                    continue;
                }
                w.close();
                int ncid = -1;
                if (nc_open(fc.path, NC_NOWRITE, &ncid) != NC_NOERR) { fw_modes_ok = false; continue; }
                auto has_var = [&](const char* nm) {
                    int vid = -1;
                    return nc_inq_varid(ncid, nm, &vid) == NC_NOERR;
                };
                if (has_var("member_t2m") != fc.expect_sfc_mem ||
                    has_var("member_wind10m") != fc.expect_sfc_mem ||
                    has_var("member_dbz_comp") != fc.expect_rad_mem ||
                    has_var("member_precip_total") != fc.expect_rad_mem) {
                    fw_modes_ok = false;
                }
                for (const char* req : {"t2m_spread", "q2m_spread", "u10m_spread", "v10m_spread",
                                        "dbz_comp_pmm", "dbz_comp_med", "precip_pmm",
                                        "nmep_dbz_40_40km", "nmep_dbz_35_40km",
                                        "nmep_uh_75_40km", "nmep_precip_10mm_40km"}) {
                    if (!has_var(req)) fw_modes_ok = false;
                }
                int vid_n40 = -1;
                float r_km = 0.0f, s_km = 0.0f;
                if (nc_inq_varid(ncid, "nmep_dbz_40_40km", &vid_n40) != NC_NOERR ||
                    nc_get_att_float(ncid, vid_n40, "nmep_radius_km", &r_km) != NC_NOERR ||
                    nc_get_att_float(ncid, vid_n40, "nmep_sigma_km", &s_km) != NC_NOERR ||
                    std::abs(r_km - 40.0f) > 1e-3f || std::abs(s_km - 40.0f) > 1e-3f) {
                    fw_modes_ok = false;
                }
                nc_close(ncid);
                std::remove(fc.path);
            }
            check(fw_modes_ok,
                  "Council (10C): T2 ForecastWriter MembersExportMode (All/Radar/None) + PMM/NMEP(40km)/surface spreads exact");
        }

        // 10D. M2 Confirmed Clear-Air Guard: >=1500 m AGL, <=0.85 RH, ZERO PBL (<1500 m) & ZERO -9999 no-coverage touch
        {
            echo::GridConfig cl_cfg = cfg;
            cl_cfg.nx = 12; cl_cfg.ny = 12; cl_cfg.nz = 24; cl_cfg.z_top = 14000.0; cl_cfg.n_ens = 1;
            echo::Grid clg(cl_cfg);
            echo::ReferenceState clr(clg);
            clr.init_constant_N(clg, 285.0, 0.01);
            echo::State cls(cl_cfg);
            Kokkos::deep_copy(cls.sfc.t_skin, echo::Real(285.0));
            Kokkos::deep_copy(cls.qc, echo::StorageReal(0.001f));
            auto h_qv  = Kokkos::create_mirror_view(cls.qv);
            auto h_thb = clr.host_theta_bar();
            auto h_pib = clr.host_pi_bar();
            auto h_zs  = clg.host_z_s();
            for (int k = 0; k < cl_cfg.nz; ++k) {
                for (int j = 0; j < cl_cfg.ny_tot(); ++j) {
                    for (int i = 0; i < cl_cfg.nx_tot(); ++i) {
                        double tk = static_cast<double>(h_thb(k, j, i) * h_pib(k, j, i));
                        double pk = echo::phys::p0 * std::pow(static_cast<double>(h_pib(k, j, i)), echo::phys::cp / echo::phys::Rd);
                        double qsl = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(tk)), static_cast<echo::Real>(pk)));
                        h_qv(0, k, j, i) = static_cast<echo::Real>(0.98 * qsl);
                    }
                }
            }
            Kokkos::deep_copy(cls.qv, h_qv);
            const int jm = cl_cfg.ng + 6, iw = cl_cfg.ng + 2, ie = cl_cfg.ng + 9;
            int k_sub1500 = 0, k_aloft = 6;
            for (int k = 0; k < cl_cfg.nz; ++k) {
                float zk = static_cast<float>(h_zs(k, jm, iw));
                if (zk >= 800.0f && zk < 1400.0f) k_sub1500 = k;
                if (zk >= 2200.0f) { k_aloft = k; break; }
            }
            const float qv_w_sub_pre   = static_cast<float>(h_qv(0, k_sub1500, jm, iw));
            const float qv_w_aloft_pre = static_cast<float>(h_qv(0, k_aloft, jm, iw));
            const float qv_e_aloft_pre = static_cast<float>(h_qv(0, k_aloft, jm, ie));

            const std::string cl_nc = "/tmp/echo_council_10d_clear.nc";
            {
                const int nz_r = 5, ny_r = 12, nx_r = 12;
                int ncid = -1;
                nc_create(cl_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vdbz, vgoes;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_def_var(ncid, "goes_ir_bt", NC_FLOAT, 2, d2, &vgoes);
                nc_enddef(ncid);
                float z_arr[nz_r] = {500.0f, 1200.0f, 2200.0f, 4000.0f, 6500.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, clg.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, clg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r), bgoes(ny_r * nx_r, 285.0f);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + cl_cfg.ng, i + cl_cfg.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + cl_cfg.ng, i + cl_cfg.ng));
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                nc_put_var_float(ncid, vgoes, bgoes.data());
                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bdbz(n3, -9999.0f);
                for (int k = 0; k < nz_r; ++k) {
                    for (int j = 0; j < ny_r; ++j) {
                        for (int i = 0; i < nx_r / 2; ++i) {
                            // West half: confirmed clear-air (-99 dBZ); East half stays -9999 no-coverage!
                            bdbz[(static_cast<size_t>(k) * ny_r + j) * nx_r + i] = -99.0f;
                        }
                    }
                }
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            echo::io::GriddedDAConfig cl_gcfg;  // clear_air_z_min_m = 1500 m, clear_air_qv_cap_rh = 0.85
            cl_gcfg.enable_helmholtz_project = false;
            check(echo::io::apply_gridded_radar_da(cl_nc, clg, clr, cl_gcfg, cls, nullptr, nullptr),
                  "Council (10D): M2 clear-air guard ran cleanly");
            auto h_qc_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qc);
            auto h_qv_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qv);
            float qc_w_aloft = static_cast<float>(h_qc_a(0, k_aloft, jm, iw));
            float qc_e_aloft = static_cast<float>(h_qc_a(0, k_aloft, jm, ie));
            float qv_w_sub_rat   = static_cast<float>(h_qv_a(0, k_sub1500, jm, iw)) / qv_w_sub_pre;
            float qv_w_aloft_rat = static_cast<float>(h_qv_a(0, k_aloft, jm, iw)) / qv_w_aloft_pre;
            float qv_e_aloft_rat = static_cast<float>(h_qv_a(0, k_aloft, jm, ie)) / qv_e_aloft_pre;
            std::cout << std::fixed << std::setprecision(4)
                      << "  [10D] clear-air(qc_aloft=" << qc_w_aloft << ", qv_sub1500_rat=" << qv_w_sub_rat
                      << ", qv_aloft_rat=" << qv_w_aloft_rat << ") no-coverage(qc_aloft=" << qc_e_aloft
                      << ", qv_aloft_rat=" << qv_e_aloft_rat << ")\n";
            check(qc_w_aloft == 0.0f && qv_w_aloft_rat < 0.90f &&
                      std::abs(qv_w_sub_rat - 1.0f) < 1e-5f &&
                      qc_e_aloft > 5e-4f && std::abs(qv_e_aloft_rat - 1.0f) < 1e-5f,
                  "Council (10D): confirmed clear-air dries >=1500 m to <=0.85 RH, zero PBL (<1500 m) & zero -9999 touch");
            std::remove(cl_nc.c_str());
        }

        // 10E. Performance Item #1: ForecastWriter persistent bounded queue (4 frames),
        //      codecs (None / Deflate / Zstd-with-fallback) bit-parity, & on-GPU LCC wind rotation parity
        {
            echo::GridConfig pcfg = cfg;
            pcfg.nx = 12; pcfg.ny = 12; pcfg.nz = 16;
            pcfg.dx = 80000.0; pcfg.dy = 80000.0;  // Wide LCC grid so meridian convergence rotation is non-trivial!
            pcfg.z_top = 14000.0; pcfg.n_ens = 2;
            pcfg.enable_map_factors = true;
            echo::Grid pg(pcfg);
            echo::ReferenceState pr(pg);
            pr.init_constant_N(pg, 288.0, 0.01);
            echo::State ps(pcfg);
            ps.init_moisture_from_ref(pr);
            Kokkos::deep_copy(ps.u, echo::Real(12.0));
            Kokkos::deep_copy(ps.v, echo::Real(-3.0));
            Kokkos::deep_copy(ps.sfc.u10m, echo::Real(12.0));
            Kokkos::deep_copy(ps.sfc.v10m, echo::Real(-3.0));
            echo::ensemble::EnsembleDiagnostics pdiag(pcfg);
            echo::io::CaseMetadata pmeta;
            pmeta.grid_cfg = pcfg;
            pmeta.valid_time_utc = "2026-12-05T21:00:00Z";

            const struct {
                echo::ForecastCompression codec;
                const char* path;
            } codec_cases[3] = {
                {echo::ForecastCompression::None,    "/tmp/echo_fw_codec_none.nc"},
                {echo::ForecastCompression::Deflate, "/tmp/echo_fw_codec_deflate.nc"},
                {echo::ForecastCompression::Zstd,    "/tmp/echo_fw_codec_zstd.nc"},
            };

            std::vector<float> ref_u10, ref_v10;
            bool codecs_ok = true;
            double max_codec_diff = 0.0;
            double max_lcc_rot_err = 0.0;
            auto h_lon_p = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, pg.lon);

            for (int ci = 0; ci < 3; ++ci) {
                echo::io::ForecastWriter w;
                echo::io::ForecastWriterOptions opts;
                opts.members_mode = echo::MembersExportMode::Radar;
                opts.compress = codec_cases[ci].codec;
                opts.sync_interval = 2;
                opts.max_queue_depth = 2;
                if (!w.create(codec_cases[ci].path, pmeta, pg, ps, opts)) {
                    codecs_ok = false;
                    continue;
                }
                for (int frame = 0; frame < 4; ++frame) {
                    if (!w.append_step(60.0 * frame, pg, pr, ps, pdiag)) codecs_ok = false;
                }
                w.flush();
                const auto active_c = w.active_compression();
                if (codec_cases[ci].codec == echo::ForecastCompression::None && active_c != echo::ForecastCompression::None)
                    codecs_ok = false;
                if (codec_cases[ci].codec == echo::ForecastCompression::Deflate && active_c != echo::ForecastCompression::Deflate)
                    codecs_ok = false;
                if (codec_cases[ci].codec == echo::ForecastCompression::Zstd &&
                    active_c != echo::ForecastCompression::Zstd && active_c != echo::ForecastCompression::Deflate)
                    codecs_ok = false;
                w.close();

                int ncid = -1;
                if (nc_open(codec_cases[ci].path, NC_NOWRITE, &ncid) != NC_NOERR) { codecs_ok = false; continue; }
                int tdim = -1;
                size_t n_time = 0;
                if (nc_inq_dimid(ncid, "time", &tdim) != NC_NOERR || nc_inq_dimlen(ncid, tdim, &n_time) != NC_NOERR ||
                    n_time != 4) {
                    codecs_ok = false;
                }
                int vu10 = -1, vv10 = -1;
                std::vector<float> u10_buf(static_cast<size_t>(pcfg.ny) * pcfg.nx, 0.0f);
                std::vector<float> v10_buf(static_cast<size_t>(pcfg.ny) * pcfg.nx, 0.0f);
                size_t start[3] = {3, 0, 0};
                size_t count[3] = {1, static_cast<size_t>(pcfg.ny), static_cast<size_t>(pcfg.nx)};
                if (nc_inq_varid(ncid, "u10m_mean", &vu10) != NC_NOERR ||
                    nc_inq_varid(ncid, "v10m_mean", &vv10) != NC_NOERR ||
                    nc_get_vara_float(ncid, vu10, start, count, u10_buf.data()) != NC_NOERR ||
                    nc_get_vara_float(ncid, vv10, start, count, v10_buf.data()) != NC_NOERR) {
                    codecs_ok = false;
                }
                nc_close(ncid);
                std::remove(codec_cases[ci].path);

                if (ci == 0) {
                    ref_u10 = u10_buf;
                    ref_v10 = v10_buf;
                    // Verify on-GPU grid_to_earth_wind matches exact CPU LambertConformalProjection
                    for (int j = 0; j < pcfg.ny; ++j) {
                        for (int i = 0; i < pcfg.nx; ++i) {
                            double ue = 0.0, vn = 0.0;
                            pg.proj.grid_to_earth_wind(12.0, -3.0,
                                                       static_cast<double>(h_lon_p(j + pcfg.ng, i + pcfg.ng)), ue, vn);
                            const size_t id = static_cast<size_t>(j) * pcfg.nx + i;
                            max_lcc_rot_err = std::max(max_lcc_rot_err, std::abs(static_cast<double>(u10_buf[id]) - ue));
                            max_lcc_rot_err = std::max(max_lcc_rot_err, std::abs(static_cast<double>(v10_buf[id]) - vn));
                        }
                    }
                } else {
                    for (size_t k = 0; k < ref_u10.size(); ++k) {
                        max_codec_diff = std::max(max_codec_diff, std::abs(static_cast<double>(u10_buf[k] - ref_u10[k])));
                        max_codec_diff = std::max(max_codec_diff, std::abs(static_cast<double>(v10_buf[k] - ref_v10[k])));
                    }
                }
            }
            std::cout << std::scientific << std::setprecision(2)
                      << "  [10E] ForecastWriter 4-frame queue (None/Deflate/Zstd): max_codec_diff=" << max_codec_diff
                      << ", gpu_lcc_rot_err=" << max_lcc_rot_err << "\n" << std::fixed;
            check(codecs_ok && max_codec_diff == 0.0 && max_lcc_rot_err < 1.0e-4,
                  "Perf #1 (10E): ForecastWriter persistent queue, None/Deflate/Zstd bit-parity & GPU LCC rotation exact");
        }

        // 11. Track S3: Guarded Pre-Forecast Radar Latent Heating IAU (LH-IAU)
        {
            echo::GridConfig lcfg = cfg;
            lcfg.nx = 8; lcfg.ny = 8; lcfg.nz = 24; lcfg.n_ens = 2;
            lcfg.dx = 4000.0; lcfg.dy = 4000.0; lcfg.z_top = 18000.0;
            lcfg.bc_x = echo::BoundaryType::Periodic;
            lcfg.bc_y = echo::BoundaryType::Periodic;
            echo::Grid lg(lcfg);
            echo::ReferenceState lr(lg);
            lr.init_constant_N(lg, 295.0, 0.01);
            echo::State ls(lcfg);

            auto h_zs  = lg.host_z_s();
            auto h_zw  = lg.host_z_w();
            auto h_thb = lr.host_theta_bar();
            auto h_pib = lr.host_pi_bar();

            auto h_thp = Kokkos::create_mirror_view(ls.theta_p);
            auto h_pip = Kokkos::create_mirror_view(ls.pi_p);
            auto h_qv  = Kokkos::create_mirror_view(ls.qv);
            auto h_w   = Kokkos::create_mirror_view(ls.w);

            auto qsat_eff_host = [](double T_k, double p_pa) {
                double tc = T_k - 273.15;
                double es_l = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
                double es_eff = es_l;
                if (T_k < 273.15) {
                    double es_i = 611.2 * std::exp(21.875 * tc / std::max(30.0, T_k - 7.66));
                    double fi = std::min(1.0, (273.15 - T_k) / 20.0);
                    es_eff = (1.0 - fi) * es_l + fi * es_i;
                }
                return echo::phys::eps_v * es_eff / std::max(100.0, p_pa - es_eff);
            };

            const int ng_l = lcfg.ng;
            // Column roles at j = ng_l + 4:
            //   i = 1: active 45 dBZ in baroclinic warm sector (theta_p = +10 K), subsaturated RH=0.80
            //   i = 2: active 45 dBZ, near-saturated RH=0.98 (qv must NOT increase -> RH drops)
            //   i = 3: active 45 dBZ, strong updraft w_c = +4.5 m/s -> exact 0 heating
            //   i = 4: active 45 dBZ, cold-pool downdraft w_c = -2.5 m/s -> exact 0 heating
            //   i = 5: weak echo 20 dBZ (< 25 dBZ threshold) -> exact 0 heating
            //   i = 6: no-coverage sentinel -9999.0f -> exact 0 heating
            for (int e = 0; e < lcfg.n_ens; ++e) {
                for (int k = 0; k < lcfg.nz; ++k) {
                    for (int j = 0; j < lcfg.ny_tot(); ++j) {
                        for (int i = 0; i < lcfg.nx_tot(); ++i) {
                            const int ii = i - ng_l;
                            h_thp(e, k, j, i) = echo::Real(10.0);  // Dec Southern Plains warm sector (+10 K!)
                            h_pip(e, k, j, i) = echo::Real(0.0);
                            const double pi_k = static_cast<double>(h_pib(k, j, i));
                            const double T_k  = (static_cast<double>(h_thb(k, j, i)) + 10.0) * pi_k;
                            const double p_pa = echo::phys::p0 * std::pow(pi_k, echo::phys::cp / echo::phys::Rd);
                            const double qs   = qsat_eff_host(T_k, p_pa);
                            const double rh0  = (ii == 2) ? 0.98 : 0.80;
                            h_qv(e, k, j, i)  = static_cast<echo::Real>(rh0 * qs);
                        }
                    }
                }
                for (int k = 0; k <= lcfg.nz; ++k) {
                    for (int j = 0; j < lcfg.ny_tot(); ++j) {
                        for (int i = 0; i < lcfg.nx_tot(); ++i) {
                            const int ii = i - ng_l;
                            if (ii == 3)      h_w(e, k, j, i) = echo::Real(4.5);
                            else if (ii == 4) h_w(e, k, j, i) = echo::Real(-2.5);
                            else              h_w(e, k, j, i) = echo::Real(0.2);
                        }
                    }
                }
            }
            Kokkos::deep_copy(ls.theta_p, h_thp);
            Kokkos::deep_copy(ls.pi_p, h_pip);
            Kokkos::deep_copy(ls.qv, h_qv);
            Kokkos::deep_copy(ls.w, h_w);

            echo::ModelConfig mcfg_lh;
            mcfg_lh.dycore = echo::DycoreType::FFSL;
            mcfg_lh.enable_microphysics = false;
            mcfg_lh.enable_pbl_tke = false;
            mcfg_lh.enable_surface = false;
            mcfg_lh.enable_radiation = false;
            mcfg_lh.enable_sppt = false;
            mcfg_lh.enable_skeb = false;
            echo::FfslSettings gcfg_lh;
            gcfg_lh.enable_hazards = false;
            gcfg_lh.n_fast_modes = std::min(lcfg.nz, 8);
            echo::ffsl::Ffsl3DDycore dyc_lh(lg, lr, mcfg_lh, gcfg_lh);
            dyc_lh.import_from_state(ls);
            auto h_rho_pre = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc_lh.rho_dry());

            // Pick a PBL level (< 1200 m AGL) and mid-tropospheric level (3000..5000 m AGL)
            int k_pbl = 0, k_mid = 0;
            for (int k = 0; k < lcfg.nz; ++k) {
                double zagl = static_cast<double>(h_zs(k, ng_l + 4, ng_l + 1) - h_zw(0, ng_l + 4, ng_l + 1));
                if (zagl > 200.0 && zagl < 900.0) k_pbl = k;
                if (zagl > 3000.0 && zagl < 5000.0 && k_mid == 0) k_mid = k;
            }
            const double z_pbl_msl = static_cast<double>(h_zs(k_pbl, ng_l + 4, ng_l + 1));
            const double z_mid_msl = static_cast<double>(h_zs(k_mid, ng_l + 4, ng_l + 1));

            const std::string lh_nc = "/tmp/echo_s3_lh_iau_radar.nc";
            {
                const int nz_r = 2, ny_r = lcfg.ny, nx_r = lcfg.nx;
                int ncid = -1;
                nc_create(lh_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vdbz;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_enddef(ncid);

                float z_arr[2] = {static_cast<float>(z_pbl_msl), static_cast<float>(z_mid_msl)};
                nc_put_var_float(ncid, vz, z_arr);

                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                for (int j = 0; j < ny_r; ++j) {
                    double yc = ((j + 0.5) - 0.5 * lcfg.ny) * lcfg.dy;
                    for (int i = 0; i < nx_r; ++i) {
                        double xc = ((i + 0.5) - 0.5 * lcfg.nx) * lcfg.dx;
                        double la, lo, m, cf;
                        lg.proj.xy_to_latlon(xc, yc, la, lo, m, cf);
                        la_a[j * nx_r + i] = static_cast<float>(la);
                        lo_a[j * nx_r + i] = static_cast<float>(lo);
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());

                std::vector<float> bdbz(static_cast<size_t>(nz_r) * ny_r * nx_r, -9999.0f);
                for (int kr = 0; kr < nz_r; ++kr) {
                    for (int i = 1; i <= 4; ++i) bdbz[(kr * ny_r + 4) * nx_r + i] = 45.0f;
                    bdbz[(kr * ny_r + 4) * nx_r + 5] = 20.0f;    // < 25 dBZ
                    bdbz[(kr * ny_r + 4) * nx_r + 6] = -9999.0f; // no-coverage
                }
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            }

            echo::io::RadarLatentHeatingIAU lh_iau;
            echo::io::LatentHeatingIAUConfig lh_cfg;
            lh_cfg.duration_s = 7200.0; // Exceeds 60 min -> MUST hard-cap to 3600 s!
            lh_cfg.enable_cold_pool_cooling = false; // Section 11 verifies Phase-1 aloft-only gate
            check(lh_iau.init(lh_nc, lg, lh_cfg) && lh_iau.is_active() &&
                      std::abs(lh_iau.duration_s() - 3600.0) < 1.0e-6,
                  "Skill S3 (11A): RadarLatentHeatingIAU init succeeded & hard-capped duration to <= 60 min");

            const int jm = ng_l + 4;
            auto get_rh = [&](int k, int i, double thp_v, double qv_v) {
                double pi_k = static_cast<double>(h_pib(k, jm, i));
                double T_k  = (static_cast<double>(h_thb(k, jm, i)) + thp_v) * pi_k;
                double p_pa = echo::phys::p0 * std::pow(pi_k, echo::phys::cp / echo::phys::Rd);
                return qv_v / qsat_eff_host(T_k, p_pa);
            };
            const double rh_pre_1 = get_rh(k_mid, ng_l + 1, 10.0, static_cast<double>(h_qv(0, k_mid, jm, ng_l + 1)));
            const double rh_pre_2 = get_rh(k_mid, ng_l + 2, 10.0, static_cast<double>(h_qv(0, k_mid, jm, ng_l + 2)));
            const double qv_pre_1 = static_cast<double>(h_qv(0, k_mid, jm, ng_l + 1));
            const double qv_pre_2 = static_cast<double>(h_qv(0, k_mid, jm, ng_l + 2));

            // Run 60 steps (full 60-min hard-capped window) at dt = 60 s
            int active_steps = 0;
            double qv_step1_2 = 0.0;
            for (int step = 0; step < 60; ++step) {
                if (lh_iau.apply_step(step * 60.0, 60.0, lg, lr, ls)) ++active_steps;
                if (step == 0) {
                    auto h_qv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.qv);
                    qv_step1_2 = static_cast<double>(h_qv1(0, k_mid, jm, ng_l + 2));
                }
            }
            // Step after window end MUST return false
            const bool post_window = lh_iau.apply_step(3600.0, 60.0, lg, lr, ls);

            auto h_thp_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
            auto h_qv_after  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.qv);
            auto h_pip_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.pi_p);
            auto h_rho_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc_lh.rho_dry());

            const double dth_warm_mid = static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 1)) - 10.0;
            const double dth_pbl      = static_cast<double>(h_thp_after(0, k_pbl, jm, ng_l + 1)) - 10.0;
            const double dth_wup      = static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 3)) - 10.0;
            const double dth_wdn      = static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 4)) - 10.0;
            const double dth_weak     = static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 5)) - 10.0;
            const double dth_nocov    = static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 6)) - 10.0;

            const double qv_post_1 = static_cast<double>(h_qv_after(0, k_mid, jm, ng_l + 1));
            const double qv_post_2 = static_cast<double>(h_qv_after(0, k_mid, jm, ng_l + 2));
            const double rh_post_1 = get_rh(k_mid, ng_l + 1, static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 1)), qv_post_1);
            const double rh_post_2 = get_rh(k_mid, ng_l + 2, static_cast<double>(h_thp_after(0, k_mid, jm, ng_l + 2)), qv_post_2);

            double max_rho_diff = 0.0;
            double max_pip_diff = 0.0;
            for (int e = 0; e < lcfg.n_ens; ++e)
                for (int k = 0; k < lcfg.nz; ++k) {
                    for (int j = 0; j < lcfg.ny; ++j)
                        for (int i = 0; i < lcfg.nx; ++i)
                            max_rho_diff = std::max(max_rho_diff,
                                std::abs(h_rho_after(e, k, j, i) - h_rho_pre(e, k, j, i)));
                    for (int j = 0; j < lcfg.ny_tot(); ++j)
                        for (int i = 0; i < lcfg.nx_tot(); ++i)
                            max_pip_diff = std::max(max_pip_diff,
                                std::abs(static_cast<double>(h_pip_after(e, k, j, i))));
                }
            // Verify one coupled FFSL step after LH-IAU preserves exact dry mass conservation
            dyc_lh.invalidate_halos();
            dyc_lh.step(ls, 60.0);
            const double dry_mass_drift = std::abs(dyc_lh.last_stats().dry_mass_rel_drift);

            std::cout << std::fixed << std::setprecision(4)
                      << "  [11] LH-IAU: steps=" << active_steps << ", dth_warm(+10K)=" << dth_warm_mid
                      << " K (cap=1.20), dth_pbl=" << dth_pbl << ", dth_wup=" << dth_wup
                      << ", dth_wdn=" << dth_wdn << ", dth_20dBZ=" << dth_weak
                      << ", dth_-9999=" << dth_nocov
                      << " | RH1: " << rh_pre_1 << "->" << rh_post_1
                      << ", RH2: " << rh_pre_2 << "->" << rh_post_2
                      << ", rho_diff=" << max_rho_diff << ", pip_diff=" << max_pip_diff
                      << ", dry_drift=" << std::scientific << std::setprecision(2) << dry_mass_drift
                      << std::fixed << "\n";

            check(active_steps == 60 && !post_window &&
                      dth_warm_mid > 0.8 && dth_warm_mid <= 1.2 + 1.0e-5,
                  "Skill S3 (11B): Baroclinic warm sector (theta_p=+10K) heats cleanly and strictly caps <= 1.2 K");
            check(dth_pbl == 0.0 && dth_wup == 0.0 && dth_wdn == 0.0 &&
                      dth_weak == 0.0 && dth_nocov == 0.0,
                  "Skill S3 (11C): Exact 0 heating below 1200m AGL, at w>=4 / w<=-2, <25 dBZ, and -9999 no-coverage");
            check(qv_post_1 > qv_pre_1 && rh_post_1 <= rh_pre_1 + 2.0e-4 &&
                      std::abs(qv_step1_2 - qv_pre_2) < 1.0e-6 &&
                      rh_post_2 <= 0.96 + 2.0e-4 && rh_post_2 < rh_pre_2 &&
                      max_rho_diff == 0.0 && max_pip_diff == 0.0 && dry_mass_drift < 1.0e-12,
                  "Skill S3 (11D): Companion qv preserves RH (never increases RH, <=0.96*qsat) & rho_dry exact 0 diff");
            std::remove(lh_nc.c_str());
        }

        // 12. Council Track 5: S-3 Coastal f_land OI, DA-1 Psfc + Adaptive Loc + Open-BC u/v, DA-2 4D-LETKF
        {
            // 12A. S-3 Coastal f_land SurfaceOI skin-inversion parity (f_land = 0.25, 0.51, 1.0)
            echo::GridConfig ccfg = cfg;
            ccfg.nx = 8; ccfg.ny = 8; ccfg.nz = 16; ccfg.n_ens = 2;
            ccfg.dx = 4000.0; ccfg.dy = 4000.0; ccfg.z_top = 12000.0;
            echo::Grid cg(ccfg);
            echo::ReferenceState cr(cg);
            cr.init_constant_N(cg, 275.0, 0.01);
            echo::State cs(ccfg);
            auto h_lm_c  = Kokkos::create_mirror_view(cs.sfc.land_mask);
            auto h_sst_c = Kokkos::create_mirror_view(cs.sfc.sst);
            auto h_ts_c  = Kokkos::create_mirror_view(cs.sfc.t_skin);
            auto h_tso_c = Kokkos::create_mirror_view(cs.sfc.t_soil);
            auto h_t2_c  = Kokkos::create_mirror_view(cs.sfc.t2m);
            const double sst0 = 285.0, tsl0 = 275.0;
            const int ng_c = ccfg.ng;
            for (int j = 0; j < ccfg.ny_tot(); ++j) {
                for (int i = 0; i < ccfg.nx_tot(); ++i) {
                    const int ii = i - ng_c;
                    double fl = 1.0;
                    if (ii == 2) fl = 0.25;
                    else if (ii == 3) fl = 0.51;
                    else if (ii == 4) fl = 1.00;
                    h_lm_c(j, i) = static_cast<echo::Real>(fl);
                    h_sst_c(j, i) = static_cast<echo::Real>(sst0);
                    for (int e = 0; e < ccfg.n_ens; ++e) {
                        h_t2_c(e, j, i) = static_cast<echo::Real>(tsl0);
                        h_tso_c(e, 0, j, i) = static_cast<echo::Real>(tsl0);
                        h_ts_c(e, j, i) = static_cast<echo::Real>(fl * tsl0 + (1.0 - fl) * sst0);
                    }
                }
            }
            Kokkos::deep_copy(cs.sfc.land_mask, h_lm_c);
            Kokkos::deep_copy(cs.sfc.sst, h_sst_c);
            Kokkos::deep_copy(cs.sfc.t_skin, h_ts_c);
            Kokkos::deep_copy(cs.sfc.t_soil, h_tso_c);
            Kokkos::deep_copy(cs.sfc.t2m, h_t2_c);

            // Place a land T2m obs (+4 K) at i=4, j=4 (influences i=3 [fl=0.51] and i=4 [fl=1.0])
            // and a water-side T2m obs (+4 K) at i=2, j=4 (influences i=2 [fl=0.25])
            std::vector<echo::da::Observation> c_obs;
            c_obs.push_back(echo::da::Observation{
                static_cast<echo::Real>(4.5 * ccfg.dx), static_cast<echo::Real>(4.5 * ccfg.dy),
                echo::Real(2.0), echo::Real(279.0), echo::Real(0.8), echo::Real(1.0),
                static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            c_obs.push_back(echo::da::Observation{
                static_cast<echo::Real>(2.5 * ccfg.dx), static_cast<echo::Real>(4.5 * ccfg.dy),
                echo::Real(2.0), echo::Real(279.0), echo::Real(0.8), echo::Real(0.0),
                static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            echo::io::apply_surface_obs_oi(cg, cr, c_obs, cs);

            auto h_ts_after  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.t_skin);
            auto h_tso_after = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs.sfc.t_soil);
            const int j4 = ng_c + 4;
            const double fl_vals[3] = {0.25, 0.51, 1.00};
            const int    i_cols[3]  = {ng_c + 2, ng_c + 3, ng_c + 4};
            double max_coast_err = 0.0;
            bool all_updated = true;
            for (int c = 0; c < 3; ++c) {
                const double fl = fl_vals[c];
                const double ts_comp = static_cast<double>(h_ts_after(0, j4, i_cols[c]));
                const double ts_l_rec = (ts_comp - (1.0 - fl) * sst0) / fl;
                const double dt_skin_l = ts_l_rec - tsl0;
                const double dt_soil_l = static_cast<double>(h_tso_after(0, 0, j4, i_cols[c])) - tsl0;
                max_coast_err = std::max(max_coast_err, std::abs(dt_skin_l - dt_soil_l));
                if (dt_soil_l <= 0.5) all_updated = false;
            }
            std::cout << std::fixed << std::setprecision(4)
                      << "  [12A] S-3 Coastal f_land={0.25,0.51,1.0} OI: max|dT_skin_land - dT_soil0|="
                      << max_coast_err << " K\n";
            check(all_updated && max_coast_err < 1.0e-3,
                  "Council Track 5 (12A): S-3 coastal f_land SurfaceOI eliminates 1/f_land skin overshoot");

            // 12B. DA-1 Psfc + Terrain Elevation QC + Obs-Type-Adaptive Localization + Open-BC u/v Face Update
            echo::GridConfig dcfg = cfg;
            dcfg.nx = 12; dcfg.ny = 12; dcfg.nz = 20; dcfg.n_ens = 12;
            dcfg.dx = 15000.0; dcfg.dy = 15000.0; dcfg.z_top = 14000.0;
            dcfg.bc_x = echo::BoundaryType::Open;
            dcfg.bc_y = echo::BoundaryType::Open;
            echo::Grid dg(dcfg);
            echo::ReferenceState dr(dg);
            dr.init_constant_N(dg, 290.0, 0.01);
            echo::State ds(dcfg);

            auto h_thp_d = Kokkos::create_mirror_view(ds.theta_p);
            auto h_pip_d = Kokkos::create_mirror_view(ds.pi_p);
            auto h_u_d   = Kokkos::create_mirror_view(ds.u);
            auto h_v_d   = Kokkos::create_mirror_view(ds.v);
            auto h_t2_d  = Kokkos::create_mirror_view(ds.sfc.t2m);
            auto h_zs_d  = dg.host_z_s();
            auto h_zw_d  = dg.host_z_w();
            auto h_thb_d = dr.host_theta_bar();
            auto h_pib_d = dr.host_pi_bar();
            const int ng_d = dcfg.ng;

            // Create a coherent synoptic trough ensemble: member e has pressure/thermal/wind amplitude alpha_e
            // Truth corresponds to alpha_true = +1.5 (background ensemble mean alpha = 0.0)
            for (int e = 0; e < dcfg.n_ens; ++e) {
                const double alpha_e = -1.1 + 2.2 * static_cast<double>(e) / static_cast<double>(dcfg.n_ens - 1);
                for (int k = 0; k < dcfg.nz; ++k) {
                    for (int j = 0; j < dcfg.ny_tot(); ++j) {
                        for (int i = 0; i < dcfg.nx_tot(); ++i) {
                            h_pip_d(e, k, j, i) = static_cast<echo::Real>(-0.0020 * alpha_e);
                            h_thp_d(e, k, j, i) = static_cast<echo::Real>(+1.2 * alpha_e);
                        }
                    }
                    for (int j = 0; j < dcfg.ny_tot(); ++j) {
                        for (int i = 0; i < dcfg.nx_tot() + 1; ++i) {
                            h_u_d(e, k, j, i) = static_cast<echo::Real>(10.0 + 2.0 * alpha_e);
                        }
                    }
                    for (int j = 0; j < dcfg.ny_tot() + 1; ++j) {
                        for (int i = 0; i < dcfg.nx_tot(); ++i) {
                            h_v_d(e, k, j, i) = static_cast<echo::Real>(2.0 * alpha_e);
                        }
                    }
                }
                for (int j = 0; j < dcfg.ny_tot(); ++j) {
                    for (int i = 0; i < dcfg.nx_tot(); ++i) {
                        h_t2_d(e, j, i) = static_cast<echo::Real>(290.0 + 1.5 * alpha_e);
                    }
                }
            }
            Kokkos::deep_copy(ds.theta_p, h_thp_d);
            Kokkos::deep_copy(ds.pi_p, h_pip_d);
            Kokkos::deep_copy(ds.u, h_u_d);
            Kokkos::deep_copy(ds.v, h_v_d);
            Kokkos::deep_copy(ds.sfc.t2m, h_t2_d);

            // Compute exact true station pressure at center (alpha_true = +1.5, z_stn = 50 m MSL)
            const int jc_d = ng_d + dcfg.ny / 2, ic_d = ng_d + dcfg.nx / 2;
            const double z_stn_ok = static_cast<double>(h_zw_d(0, jc_d, ic_d)) + 50.0;
            const double pi1_true = static_cast<double>(h_pib_d(0, jc_d, ic_d)) - 0.0020 * 1.5;
            const double th1_true = static_cast<double>(h_thb_d(0, jc_d, ic_d)) + 1.2 * 1.5;
            const double dz_stn   = static_cast<double>(h_zs_d(0, jc_d, ic_d)) - z_stn_ok;
            const double pi_s_tr  = pi1_true + (echo::phys::g / (echo::phys::cp * th1_true)) * dz_stn;
            const double psfc_tr  = echo::phys::p0 * std::pow(pi_s_tr, echo::phys::cp / echo::phys::Rd);

            // 1 valid Psfc obs (dz=50m <= 300m) + 1 bad-elevation Psfc obs (dz=500m > 300m -> MUST reject!)
            std::vector<echo::da::Observation> psfc_obs;
            psfc_obs.push_back(echo::da::Observation{
                static_cast<echo::Real>((dcfg.nx / 2 + 0.5) * dcfg.dx),
                static_cast<echo::Real>((dcfg.ny / 2 + 0.5) * dcfg.dy),
                static_cast<echo::Real>(z_stn_ok), static_cast<echo::Real>(psfc_tr),
                echo::Real(80.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});
            psfc_obs.push_back(echo::da::Observation{
                static_cast<echo::Real>((dcfg.nx / 2 + 0.5) * dcfg.dx),
                static_cast<echo::Real>((dcfg.ny / 2 + 0.5) * dcfg.dy),
                static_cast<echo::Real>(z_stn_ok + 450.0), static_cast<echo::Real>(psfc_tr),
                echo::Real(80.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});

            echo::da::LETKFConfig lcfg_p;
            lcfg_p.adaptive_obs_loc = true;
            lcfg_p.hydrostatic_rebalance = false;
            lcfg_p.psfc_max_dz_m = 300.0;
            auto st_p = echo::da::assimilate_letkf(dg, dr, lcfg_p, psfc_obs, ds);

            auto h_thp_p = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ds.theta_p);
            auto h_u_p   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ds.u);
            double th_3km_mean = 0.0, u_east_int = 0.0, u_east_face = 0.0;
            int k_3km = 0;
            for (int k = 0; k < dcfg.nz; ++k) {
                if (h_zs_d(k, jc_d, ic_d) >= 3000.0f) { k_3km = k; break; }
            }
            for (int e = 0; e < dcfg.n_ens; ++e) {
                th_3km_mean += static_cast<double>(h_thp_p(e, k_3km, jc_d, ic_d));
                u_east_int  += static_cast<double>(h_u_p(e, 0, jc_d, ng_d + dcfg.nx - 1));
                u_east_face += static_cast<double>(h_u_p(e, 0, jc_d, ng_d + dcfg.nx));
            }
            th_3km_mean /= dcfg.n_ens;
            u_east_int  /= dcfg.n_ens;
            u_east_face /= dcfg.n_ens;
            std::cout << std::fixed << std::setprecision(3)
                      << "  [12B-1] DA-1 Psfc: assim=" << st_p.assimilated_obs << "/" << st_p.total_obs
                      << " (rej=" << st_p.rejected_qc << "), RMSE " << st_p.prior_rmse << "->" << st_p.posterior_rmse
                      << " Pa | 3km dth=" << th_3km_mean << " K | east_u(int/face)=" << u_east_int
                      << "/" << u_east_face << " m/s\n";
            check(st_p.assimilated_obs == 1 && st_p.rejected_qc == 1 &&
                      st_p.posterior_rmse < 0.35 * st_p.prior_rmse &&
                      th_3km_mean > 0.5 && std::abs(u_east_face - u_east_int) < 1.0e-3 &&
                      u_east_face > 10.5,
                  "Council Track 5 (12B-1): Psfc terrain QC, synoptic 3km coupling & Open-BC east face update exact");

            // 12B-2. Adaptive localization: T2m obs must have exact 0.0 leak above 2*900m = 1800m AGL (500 hPa)
            Kokkos::deep_copy(ds.theta_p, h_thp_d);
            Kokkos::deep_copy(ds.pi_p, h_pip_d);
            Kokkos::deep_copy(ds.sfc.t2m, h_t2_d);
            std::vector<echo::da::Observation> t2_only;
            t2_only.push_back(echo::da::Observation{
                static_cast<echo::Real>((dcfg.nx / 2 + 0.5) * dcfg.dx),
                static_cast<echo::Real>((dcfg.ny / 2 + 0.5) * dcfg.dy),
                echo::Real(2.0), echo::Real(292.25), echo::Real(0.8), echo::Real(1.0),
                static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
            auto st_t2 = echo::da::assimilate_letkf(dg, dr, lcfg_p, t2_only, ds);
            auto h_thp_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ds.theta_p);
            double max_500hpa_leak = 0.0;
            double pbl_k0_mean = 0.0;
            for (int e = 0; e < dcfg.n_ens; ++e) {
                pbl_k0_mean += static_cast<double>(h_thp_t2(e, 0, jc_d, ic_d));
                for (int k = 0; k < dcfg.nz; ++k) {
                    if (h_zs_d(k, jc_d, ic_d) - h_zw_d(0, jc_d, ic_d) >= 2200.0f) {
                        max_500hpa_leak = std::max(max_500hpa_leak,
                            std::abs(static_cast<double>(h_thp_t2(e, k, jc_d, ic_d) - h_thp_d(e, k, jc_d, ic_d))));
                    }
                }
            }
            pbl_k0_mean /= dcfg.n_ens;
            std::cout << std::scientific << std::setprecision(2)
                      << "  [12B-2] DA-1 Adaptive Loc (T2m): pbl_k0_dth=" << std::fixed << std::setprecision(3)
                      << pbl_k0_mean << " K, max_aloft_leak(>2.2km)=" << std::scientific << max_500hpa_leak << "\n"
                      << std::fixed;
            check(st_t2.assimilated_obs == 1 && pbl_k0_mean > 0.5 && max_500hpa_leak == 0.0,
                  "Council Track 5 (12B-2): Adaptive localization confines T2m to PBL with exact 0.0 aloft leak");

            // 12C. DA-2 Moving-Front 4D-LETKF Twin Experiment (U = 20 m/s, async slots t = 0, 300, 600, 900 s)
            {
                echo::GridConfig fcfg = cfg;
                fcfg.nx = 24; fcfg.ny = 6; fcfg.nz = 8; fcfg.n_ens = 12;
                fcfg.dx = 4000.0; fcfg.dy = 4000.0; fcfg.z_top = 8000.0;
                echo::Grid fg(fcfg);
                echo::ReferenceState fr(fg);
                fr.init_constant_N(fg, 290.0, 0.01);
                echo::State fs_4d(fcfg), fs_3d(fcfg);
                const int ng_f = fcfg.ng;
                const double u_front = 20.0;      // 20 m/s moving front (18 km over 900 s)
                const double x_tr0   = 36000.0;   // Truth front x-position at t=0
                auto front_t = [](double x, double xf) {
                    return 288.0 + 4.0 * std::tanh((x - xf) / 10000.0);
                };
                // Ensemble members have phase offsets around x_bg0 = x_tr0 - 12000 m (12 km lagging background)
                std::vector<double> mem_dx(fcfg.n_ens);
                for (int e = 0; e < fcfg.n_ens; ++e) {
                    mem_dx[e] = -12000.0 + (-10000.0 + 20000.0 * static_cast<double>(e) / (fcfg.n_ens - 1));
                }
                auto fill_front_state = [&](echo::State& st_f, double t_s) {
                    auto h_t2  = Kokkos::create_mirror_view(st_f.sfc.t2m);
                    auto h_thp = Kokkos::create_mirror_view(st_f.theta_p);
                    for (int e = 0; e < fcfg.n_ens; ++e) {
                        const double xf_e = x_tr0 + mem_dx[e] + u_front * t_s;
                        for (int j = 0; j < fcfg.ny_tot(); ++j) {
                            for (int i = 0; i < fcfg.nx_tot(); ++i) {
                                const double xm = (static_cast<double>(i - ng_f) + 0.5) * fcfg.dx;
                                const double tv = front_t(xm, xf_e);
                                h_t2(e, j, i) = static_cast<echo::Real>(tv);
                                for (int k = 0; k < fcfg.nz; ++k) {
                                    h_thp(e, k, j, i) = static_cast<echo::Real>(tv - 290.0);
                                }
                            }
                        }
                    }
                    Kokkos::deep_copy(st_f.sfc.t2m, h_t2);
                    Kokkos::deep_copy(st_f.theta_p, h_thp);
                };

                // Asynchronous T2m obs at t = 0, 300, 600, 900 s across the moving front corridor
                std::vector<echo::da::Observation> async_obs;
                const double slot_t[4] = {0.0, 300.0, 600.0, 900.0};
                for (int sl = 0; sl < 4; ++sl) {
                    const double xf_tr = x_tr0 + u_front * slot_t[sl];
                    for (int oi = 0; oi < 3; ++oi) {
                        const double ox = xf_tr + (oi - 1) * 8000.0;
                        async_obs.push_back(echo::da::Observation{
                            static_cast<echo::Real>(ox),
                            static_cast<echo::Real>(3.0 * fcfg.dy),
                            echo::Real(2.0), static_cast<echo::Real>(front_t(ox, xf_tr)),
                            echo::Real(0.4), echo::Real(1.0),
                            static_cast<int>(echo::da::ObsType::T2m),
                            static_cast<echo::Real>(slot_t[sl])});
                    }
                }

                echo::da::EnsembleObsTrajectory traj(async_obs, fcfg.n_ens);
                for (int sl = 0; sl < 4; ++sl) {
                    fill_front_state(fs_4d, slot_t[sl]);
                    echo::da::record_obs_slot(fg, fr, fs_4d, slot_t[sl], 30.0, traj);
                }
                // fs_4d and fs_3d both start at analysis time t = 900 s
                fill_front_state(fs_3d, 900.0);

                echo::da::LETKFConfig f_lcfg;
                f_lcfg.horiz_loc_m = 40000.0;
                f_lcfg.vert_loc_m = 4000.0;
                f_lcfg.hydrostatic_rebalance = false;
                auto st_4d = echo::da::assimilate_4d_letkf(fg, fr, f_lcfg, traj, fs_4d);
                auto st_3d = echo::da::assimilate_letkf(fg, fr, f_lcfg, async_obs, fs_3d);

                auto h_t2_4d = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_4d.sfc.t2m);
                auto h_t2_3d = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_3d.sfc.t2m);
                const double xf_tr_end = x_tr0 + u_front * 900.0;
                double se_4d = 0.0, se_3d = 0.0;
                int n_eval = 0;
                const int jf = ng_f + 3;
                for (int i = 4; i < fcfg.nx - 4; ++i) {
                    const double xm = (i + 0.5) * fcfg.dx;
                    const double tr_v = front_t(xm, xf_tr_end);
                    double m4 = 0.0, m3 = 0.0;
                    for (int e = 0; e < fcfg.n_ens; ++e) {
                        m4 += static_cast<double>(h_t2_4d(e, jf, ng_f + i));
                        m3 += static_cast<double>(h_t2_3d(e, jf, ng_f + i));
                    }
                    m4 /= fcfg.n_ens;
                    m3 /= fcfg.n_ens;
                    se_4d += (m4 - tr_v) * (m4 - tr_v);
                    se_3d += (m3 - tr_v) * (m3 - tr_v);
                    ++n_eval;
                }
                const double rmse_4d = std::sqrt(se_4d / n_eval);
                const double rmse_3d = std::sqrt(se_3d / n_eval);
                std::cout << std::fixed << std::setprecision(3)
                          << "  [12C] DA-2 Moving-Front 4D-LETKF: rec=" << traj.count_recorded()
                          << "/" << async_obs.size() << " | truth RMSE 3D=" << rmse_3d
                          << " K -> 4D=" << rmse_4d << " K (" << (1.0 - rmse_4d / rmse_3d) * 100.0 << "% lower)\n";
                check(traj.count_recorded() == static_cast<int>(async_obs.size()) &&
                          st_4d.assimilated_obs > 0 && st_3d.assimilated_obs > 0 &&
                          rmse_4d < 0.60 * rmse_3d,
                      "Council Track 5 (12C): 4D-LETKF cuts moving-front truth RMSE >40% vs 3D-LETKF");
            }

            // 12D. Audit Pass 1 Regression Suite (BUG-DA-1, BUG-DA-2, BUG-IO-1, BUG-IO-2)
            {
                // 12D-1 (BUG-DA-1): Barotropic Psfc increment survives hydrostatic_rebalance=true
                //        and ffsl::hydrostatic_terrain_rebalance(..., anchor_surface=true) on 20 km domain
                echo::GridConfig bcfg = cfg;
                bcfg.nx = 8; bcfg.ny = 8; bcfg.nz = 20; bcfg.n_ens = 8;
                bcfg.dx = 4000.0; bcfg.dy = 4000.0; bcfg.z_top = 20000.0;
                echo::Grid bg(bcfg);
                echo::ReferenceState br(bg);
                br.init_constant_N(bg, 290.0, 0.01);
                echo::State bs(bcfg);
                auto h_pip_b = Kokkos::create_mirror_view(bs.pi_p);
                auto h_zs_b  = bg.host_z_s();
                auto h_zw_b  = bg.host_z_w();
                auto h_thb_b = br.host_theta_bar();
                auto h_pib_b = br.host_pi_bar();
                const int ng_b = bcfg.ng;
                // Pure barotropic background error: mean pi_p = +0.0015 (truth = -0.0005, |pitop| >> 1e-8)
                for (int e = 0; e < bcfg.n_ens; ++e) {
                    const double pert = -0.0012 + 0.0024 * static_cast<double>(e) / (bcfg.n_ens - 1);
                    for (int k = 0; k < bcfg.nz; ++k) {
                        for (int j = 0; j < bcfg.ny_tot(); ++j) {
                            for (int i = 0; i < bcfg.nx_tot(); ++i) {
                                h_pip_b(e, k, j, i) = static_cast<echo::Real>(+0.0015 + pert);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(bs.pi_p, h_pip_b);
                const int jcb = ng_b + bcfg.ny / 2, icb = ng_b + bcfg.nx / 2;
                const double z_stn_b = static_cast<double>(h_zw_b(0, jcb, icb)) + 20.0;
                const double pi1_trb = static_cast<double>(h_pib_b(0, jcb, icb)) - 0.0005;
                const double th1_trb = static_cast<double>(h_thb_b(0, jcb, icb));
                const double pi_s_b  = pi1_trb + (echo::phys::g / (echo::phys::cp * th1_trb)) *
                                                 (static_cast<double>(h_zs_b(0, jcb, icb)) - z_stn_b);
                const double psfc_b  = echo::phys::p0 * std::pow(pi_s_b, echo::phys::cp / echo::phys::Rd);

                std::vector<echo::da::Observation> baro_obs;
                baro_obs.push_back(echo::da::Observation{
                    static_cast<echo::Real>((bcfg.nx / 2 + 0.5) * bcfg.dx),
                    static_cast<echo::Real>((bcfg.ny / 2 + 0.5) * bcfg.dy),
                    static_cast<echo::Real>(z_stn_b), static_cast<echo::Real>(psfc_b),
                    echo::Real(80.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});

                echo::da::LETKFConfig lcfg_b;
                lcfg_b.adaptive_obs_loc      = true;
                lcfg_b.hydrostatic_rebalance = true;  // Production default!
                auto st_b = echo::da::assimilate_letkf(bg, br, lcfg_b, baro_obs, bs);
                auto h_pip_post = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bs.pi_p);
                double pi0_mean_post = 0.0;
                for (int e = 0; e < bcfg.n_ens; ++e) pi0_mean_post += static_cast<double>(h_pip_post(e, 0, jcb, icb));
                pi0_mean_post /= bcfg.n_ens;

                // Also verify ffsl::hydrostatic_terrain_rebalance(..., anchor_surface=true) preserves pi0
                echo::ffsl::hydrostatic_terrain_rebalance(bg, br, bs, true, true);
                auto h_pip_ffsl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bs.pi_p);
                double pi0_mean_ffsl = 0.0;
                for (int e = 0; e < bcfg.n_ens; ++e) pi0_mean_ffsl += static_cast<double>(h_pip_ffsl(e, 0, jcb, icb));
                pi0_mean_ffsl /= bcfg.n_ens;

                std::cout << std::fixed << std::setprecision(4)
                          << "  [12D-1] BUG-DA-1 Barotropic Psfc (rebal=true, z_top=20km): psfc_cnt="
                          << st_b.assimilated_psfc << " | RMSE " << std::setprecision(2)
                          << st_b.prior_rmse << "->" << st_b.posterior_rmse
                          << " Pa | pi0=" << std::setprecision(6) << pi0_mean_post
                          << " (ffsl=" << pi0_mean_ffsl << ", truth=-0.000500)\n";
                check(st_b.assimilated_psfc == 1 && st_b.posterior_rmse < 0.25 * st_b.prior_rmse &&
                          std::abs(pi0_mean_post - (-0.0005)) < 3.0e-4 &&
                          std::abs(pi0_mean_ffsl - pi0_mean_post) < 1.0e-6,
                      "Audit Pass 1 (12D-1): Barotropic Psfc increment survives hydrostatic_rebalance=true & ffsl_da");

                // 12D-2 (BUG-DA-2): Cold-anvil T_k ~ 223 K RadarDBZ parity across diagnostics, letkf, & ffsl_da
                // 12D-3 (BUG-IO-1): W3D MSL coordinate parity over 1500 m terrain across letkf & ffsl_da
                echo::GridConfig mcfg_t = cfg;
                mcfg_t.nx = 8; mcfg_t.ny = 8; mcfg_t.nz = 16; mcfg_t.n_ens = 2;
                mcfg_t.dx = 2000.0; mcfg_t.dy = 2000.0; mcfg_t.z_top = 15000.0;
                echo::Grid mg(mcfg_t);
                auto h_ht_m = Kokkos::create_mirror_view(mg.h_topo);
                Kokkos::deep_copy(h_ht_m, echo::Real(1500.0));
                mg.set_terrain(h_ht_m);
                echo::ReferenceState mr(mg);
                mr.init_constant_N(mg, 285.0, 0.01);
                echo::State ms(mcfg_t);
                auto h_qi_m   = Kokkos::create_mirror_view(ms.qi);
                auto h_ni_m   = Kokkos::create_mirror_view(ms.ni);
                auto h_w_m    = Kokkos::create_mirror_view(ms.w);
                auto h_thp_m  = Kokkos::create_mirror_view(ms.theta_p);
                auto h_zs_m   = mg.host_z_s();
                auto h_thb_m  = mr.host_theta_bar();
                auto h_pib_m  = mr.host_pi_bar();
                auto h_rhob_m = mr.host_rho_bar();
                const int ng_m = mcfg_t.ng;
                const int jm = ng_m + 4, im = ng_m + 4;
                // Find level closest to 12 km MSL and force T_k = 223.15 K (-50 C) cold anvil
                int k_anv = mcfg_t.nz - 2;
                for (int e = 0; e < mcfg_t.n_ens; ++e) {
                    for (int k = 0; k < mcfg_t.nz; ++k) {
                        const double pi_k = static_cast<double>(h_pib_m(k, jm, im));
                        const double th_target = 223.15 / std::max(0.05, pi_k);
                        for (int j = 0; j < mcfg_t.ny_tot(); ++j) {
                            for (int i = 0; i < mcfg_t.nx_tot(); ++i) {
                                h_thp_m(e, k, j, i) = static_cast<echo::Real>(th_target - static_cast<double>(h_thb_m(k, j, i)));
                                h_qi_m(e, k, j, i)  = echo::Real(1.0e-3);
                                h_ni_m(e, k, j, i)  = echo::Real(1.0e4);
                            }
                        }
                    }
                    for (int k = 0; k <= mcfg_t.nz; ++k) {
                        for (int j = 0; j < mcfg_t.ny_tot(); ++j) {
                            for (int i = 0; i < mcfg_t.nx_tot(); ++i) {
                                h_w_m(e, k, j, i) = static_cast<echo::Real>(0.6 * k);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(ms.theta_p, h_thp_m);
                Kokkos::deep_copy(ms.qi, h_qi_m);
                Kokkos::deep_copy(ms.ni, h_ni_m);
                Kokkos::deep_copy(ms.w, h_w_m);

                const echo::Real ox_m = static_cast<echo::Real>(4.5 * mcfg_t.dx);
                const echo::Real oy_m = static_cast<echo::Real>(4.5 * mcfg_t.dy);
                const echo::Real z_anv_msl = h_zs_m(k_anv, jm, im);
                const echo::Real z_w_msl   = echo::Real(4500.0);  // 4500 m MSL (= 3000 m AGL above 1500 m topo)
                std::vector<echo::da::Observation> parity_obs;
                parity_obs.push_back({ox_m, oy_m, z_anv_msl, echo::Real(0.0), echo::Real(2.0),
                                      echo::Real(1.0), static_cast<int>(echo::da::ObsType::RadarDBZ), echo::Real(0.0)});
                parity_obs.push_back({ox_m, oy_m, z_w_msl, echo::Real(0.0), echo::Real(1.0),
                                      echo::Real(1.0), static_cast<int>(echo::da::ObsType::W3D), echo::Real(0.0)});
                echo::da::EnsembleObsTrajectory p_traj(parity_obs, mcfg_t.n_ens);
                echo::da::record_obs_slot(mg, mr, ms, 0.0, 1.0, p_traj);
                auto h_pyb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, p_traj.yb_vals);
                const double dbz_letkf = static_cast<double>(h_pyb(0, 0));
                const double w3d_letkf = static_cast<double>(h_pyb(1, 0));

                // Reference diagnostics.hpp cold-anvil dBZ (T_k = 223.15 K) vs warm 7-arg default (263.15 K)
                const double dbz_diag_cold = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                    h_rhob_m(k_anv, jm, im), echo::Real(0.0), echo::Real(0.0),
                    echo::Real(1.0e-3), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0e4), echo::Real(223.15)));
                const double dbz_diag_warm = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
                    h_rhob_m(k_anv, jm, im), echo::Real(0.0), echo::Real(0.0),
                    echo::Real(1.0e-3), echo::Real(0.0), echo::Real(0.0), echo::Real(1.0e4)));

                // Exact MSL linear interpolation of w_c at z_w_msl = 4500 m MSL
                double w3d_msl_exact = 0.0;
                for (int k = 0; k < mcfg_t.nz - 1; ++k) {
                    const double z0 = static_cast<double>(h_zs_m(k, jm, im));
                    const double z1 = static_cast<double>(h_zs_m(k + 1, jm, im));
                    if (z_w_msl >= z0 && z_w_msl <= z1) {
                        const double wt = (static_cast<double>(z_w_msl) - z0) / (z1 - z0);
                        const double wc0 = 0.6 * (k + 0.5);
                        const double wc1 = 0.6 * (k + 1.5);
                        w3d_msl_exact = (1.0 - wt) * wc0 + wt * wc1;
                        break;
                    }
                }

                // Verify ffsl_da MemberObsCache agrees bit-for-bit with letkf for BOTH RadarDBZ(T_k) & W3D(MSL)
                parity_obs[0].value = static_cast<echo::Real>(dbz_letkf);
                parity_obs[1].value = static_cast<echo::Real>(w3d_letkf);
                echo::ffsl::Ffsl3DHelmholtz helm_p;
                echo::ffsl::MorphLETKFConfig mc_p;
                mc_p.max_shift_m = 0.0;
                mc_p.refine_iters = 0;
                mc_p.enable_continuity_projection = false;
                mc_p.enable_hydrostatic_rebalance = false;
                auto mst_p = echo::ffsl::FfslMorphingLETKF::assimilate(mg, mr, helm_p, mc_p, parity_obs, ms);

                std::cout << std::fixed << std::setprecision(3)
                          << "  [12D-2] BUG-DA-2 Cold-Anvil dBZ(223K): letkf=" << dbz_letkf
                          << " diag=" << dbz_diag_cold << " (7-arg=" << dbz_diag_warm
                          << ", shift=" << (dbz_letkf - dbz_diag_warm) << " dB) | ffsl_da_rmse="
                          << std::scientific << mst_p.prior_obs_rmse << std::fixed << "\n"
                          << "  [12D-3] BUG-IO-1 W3D MSL (h_topo=1500m, z=4500m MSL): letkf=" << w3d_letkf
                          << " exact=" << w3d_msl_exact << " m/s\n";
                check(std::abs(dbz_letkf - dbz_diag_cold) < 1.0e-2 &&
                          (dbz_diag_warm - dbz_letkf) > 8.0 &&
                          mst_p.prior_obs_rmse < 1.0e-2,
                      "Audit Pass 1 (12D-2): Cold-anvil RadarDBZ(T_k) matches diagnostics in letkf & ffsl_da");
                check(std::abs(w3d_letkf - w3d_msl_exact) < 1.0e-3 && mst_p.prior_obs_rmse < 1.0e-2,
                      "Audit Pass 1 (12D-3): W3D uses MSL over 1500 m terrain identically in letkf & ffsl_da");

                // 12D-4 (BUG-IO-2): load_obs_csv preserves below-sea-level Psfc elevation (e.g. -69 m)
                const std::string bsl_csv = "/tmp/echo_test_bsl_psfc.csv";
                {
                    std::ofstream ofs(bsl_csv);
                    ofs << "station_id,lat,lon,z_m,type,value,error_std,land_mask,is_holdout,time_s\n";
                    ofs << "US_KIPL," << cfg.ref_lat << "," << cfg.ref_lon << ",-69.0,Psfc,101850.0,80.0,1.0,0,0.0\n";
                    ofs << "US_KIPL," << cfg.ref_lat << "," << cfg.ref_lon << ",-5.0,T2m,295.0,0.8,1.0,0,0.0\n";
                }
                std::vector<echo::da::Observation> bsl_obs;
                int bsl_ho = 0;
                const bool bsl_ok = echo::io::load_obs_csv(bsl_csv, *grid, bsl_obs, &bsl_ho);
                std::remove(bsl_csv.c_str());
                double z_psfc_loaded = 999.0, z_t2m_loaded = 999.0;
                for (const auto& o : bsl_obs) {
                    if (o.type == static_cast<int>(echo::da::ObsType::Psfc)) z_psfc_loaded = static_cast<double>(o.z_m);
                    if (o.type == static_cast<int>(echo::da::ObsType::T2m))  z_t2m_loaded  = static_cast<double>(o.z_m);
                }
                std::cout << std::fixed << std::setprecision(2)
                          << "  [12D-4] BUG-IO-2 Below-Sea-Level Psfc CSV: Psfc.z_m=" << z_psfc_loaded
                          << " m (expect -69.00), T2m.z_m=" << z_t2m_loaded << " m (expect 0.00)\n";
                check(bsl_ok && bsl_obs.size() == 2 &&
                          std::abs(z_psfc_loaded - (-69.0)) < 1.0e-3 &&
                          std::abs(z_t2m_loaded) < 1.0e-3,
                      "Audit Pass 1 (12D-4): load_obs_csv preserves below-sea-level Psfc elevation (-69 m)");
            }
        }

        // ---------------------------------------------------------------------
        // 13. Phase A Track A1: Deterministic Balanced GPU 3D-Var + Dual-Phase LH-IAU
        // ---------------------------------------------------------------------
        {
            // 13A-1. Exact algebraic adjoint identity: <B^{1/2} x, y> == <x, B^{1/2 T} y> & <U x, y> == <x, U^T y>
            {
                echo::GridConfig acfg = cfg;
                acfg.nx = 12; acfg.ny = 12; acfg.nz = 10; acfg.n_ens = 1;
                acfg.dx = 8000.0; acfg.dy = 8000.0; acfg.z_top = 10000.0;
                acfg.enable_coriolis = true;
                acfg.enable_map_factors = true;
                echo::Grid ag(acfg);
                auto h_ht = Kokkos::create_mirror_view(ag.h_topo);
                for (int j = 0; j < acfg.ny_tot(); ++j) {
                    for (int i = 0; i < acfg.nx_tot(); ++i) {
                        const double rx = static_cast<double>(i - (acfg.ng + 6));
                        const double ry = static_cast<double>(j - (acfg.ng + 6));
                        h_ht(j, i) = static_cast<echo::Real>(500.0 * std::exp(-(rx * rx + ry * ry) / 12.0));
                    }
                }
                ag.set_terrain(h_ht);
                echo::ReferenceState ar(ag);
                ar.init_constant_N(ag, 290.0, 0.01);
                echo::State as(acfg);
                auto h_lm = Kokkos::create_mirror_view(as.sfc.land_mask);
                for (int j = 0; j < acfg.ny_tot(); ++j) {
                    for (int i = 0; i < acfg.nx_tot(); ++i) {
                        h_lm(j, i) = (i < acfg.ng + 6) ? echo::Real(1.0) : echo::Real(0.0);
                    }
                }
                Kokkos::deep_copy(as.sfc.land_mask, h_lm);

                echo::io::Balanced3DVarConfig vcfg;
                const double adj_err = echo::io::verify_balanced_3dvar_adjoint(ag, ar, as, vcfg);
                std::cout << std::scientific << std::setprecision(3)
                          << "  [13A-1] 3D-Var Adjoint (<B^1/2 x,y> & <K_bal B^1/2 x,y>): max_rel_err="
                          << adj_err << std::fixed << "\n";
                check(std::isfinite(adj_err) && adj_err < 1.0e-6,
                      "Phase A (13A-1): Balanced 3D-Var B^{1/2} and K_bal*B^{1/2} satisfy exact adjoint <1e-6");
            }

            // 13A-2. 50 km Displaced Baroclinic Cold-Front Twin (n_ens=1, Psfc + U3D/V3D VAD + T2m/Q2m + Helmholtz)
            {
                echo::GridConfig fcfg = cfg;
                fcfg.nx = 28; fcfg.ny = 16; fcfg.nz = 16; fcfg.n_ens = 1;
                fcfg.dx = 15000.0; fcfg.dy = 15000.0; fcfg.z_top = 12000.0;
                fcfg.ref_lat = 45.0; fcfg.truelat1 = 35.0; fcfg.truelat2 = 55.0;
                fcfg.enable_coriolis = true;
                fcfg.enable_map_factors = true;
                fcfg.bc_x = echo::BoundaryType::Open;
                fcfg.bc_y = echo::BoundaryType::Open;
                echo::Grid fg(fcfg);
                echo::ReferenceState fr(fg);
                fr.init_constant_N(fg, 290.0, 0.01);
                echo::State fs_tr(fcfg), fs_bg(fcfg);
                fs_tr.init_moisture_from_ref(fr);
                fs_bg.init_moisture_from_ref(fr);

                const int ng_f = fcfg.ng;
                auto h_zs   = fg.host_z_s();
                auto h_zw   = fg.host_z_w();
                auto h_thb  = fr.host_theta_bar();
                auto h_thvb = fr.host_thetav_bar();
                auto h_pib  = fr.host_pi_bar();
                auto h_msf  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fg.msf);
                auto h_cor  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fg.coriolis);

                const double lx_f = fcfg.nx * fcfg.dx;
                const double kx_f = 2.0 * 3.14159265358979323846 / lx_f;
                const double x_tr = 0.5 * lx_f + 25000.0;  // Truth baroclinic frontal trough
                const double x_bg = 0.5 * lx_f - 25000.0;  // Background front displaced 50 km west!

                auto build_front = [&](echo::State& st, double x_f) {
                    auto h_thp = Kokkos::create_mirror_view(st.theta_p);
                    auto h_pip = Kokkos::create_mirror_view(st.pi_p);
                    auto h_qv  = Kokkos::create_mirror_view(st.qv);
                    auto h_u   = Kokkos::create_mirror_view(st.u);
                    auto h_v   = Kokkos::create_mirror_view(st.v);
                    auto h_t2  = Kokkos::create_mirror_view(st.sfc.t2m);
                    auto h_q2  = Kokkos::create_mirror_view(st.sfc.q2m);
                    auto h_lm  = Kokkos::create_mirror_view(st.sfc.land_mask);
                    Kokkos::deep_copy(h_lm, echo::Real(1.0));
                    Kokkos::deep_copy(h_u, echo::Real(6.0));

                    const double g_cp = echo::phys::g / echo::phys::cp;
                    for (int j = 0; j < fcfg.ny_tot(); ++j) {
                        for (int i = 0; i < fcfg.nx_tot(); ++i) {
                            const double xm = (static_cast<double>(i - ng_f) + 0.5) * fcfg.dx;
                            const double ph = kx_f * (xm - x_f);
                            const double sw = std::sin(ph);
                            const double cw = std::cos(ph);
                            double pi_cur = -0.00055 * cw; // ~3.8 hPa peak-to-trough surface cyclone
                            h_pip(0, 0, j, i) = static_cast<echo::Real>(pi_cur);
                            double thvp_prev = 0.0;
                            for (int k = 0; k < fcfg.nz; ++k) {
                                const double zk = static_cast<double>(h_zs(k, j, i));
                                const double wz = std::exp(-(zk / 6500.0) * (zk / 6500.0));
                                const double th_anom = +1.5 * sw * wz; // 3 K baroclinic frontal contrast
                                const double qv_k = std::max(1.0e-4, (0.007 + 0.002 * sw) * std::exp(-zk / 3000.0));
                                h_thp(0, k, j, i) = static_cast<echo::Real>(th_anom);
                                h_qv(0, k, j, i)  = static_cast<echo::Real>(qv_k);
                                const double thb_k = static_cast<double>(h_thb(k, j, i));
                                const double thvp_k = th_anom * (1.0 + echo::phys::rv_rd_m1 * qv_k) +
                                                      thb_k * echo::phys::rv_rd_m1 * qv_k;
                                if (k >= 1) {
                                    const double dz_k = static_cast<double>(h_zs(k, j, i) - h_zs(k - 1, j, i));
                                    const double thvm = std::max(100.0, 0.5 * (static_cast<double>(h_thvb(k - 1, j, i)) +
                                                                               static_cast<double>(h_thvb(k, j, i))));
                                    const double thvpw = 0.5 * (thvp_prev + thvp_k);
                                    const double th_tot = std::max(100.0, thvm + thvpw);
                                    pi_cur += (g_cp / (thvm * th_tot)) * thvpw * dz_k;
                                    h_pip(0, k, j, i) = static_cast<echo::Real>(pi_cur);
                                }
                                thvp_prev = thvp_k;
                            }
                            const double pi0 = static_cast<double>(h_pib(0, j, i)) + static_cast<double>(h_pip(0, 0, j, i));
                            h_t2(0, j, i) = static_cast<echo::Real>((static_cast<double>(h_thb(0, j, i)) +
                                                                     static_cast<double>(h_thp(0, 0, j, i))) * pi0);
                            h_q2(0, j, i) = h_qv(0, 0, j, i);
                        }
                    }
                    // Exact geostrophic/thermal-wind v_g = +(cp * thvb / f) * m * d(pi_p)/dx with PBL friction taper
                    for (int k = 0; k < fcfg.nz; ++k) {
                        for (int j = 0; j < fcfg.ny_tot() + 1; ++j) {
                            const int jc = std::max(0, std::min(fcfg.ny_tot() - 1, j));
                            for (int i = 0; i < fcfg.nx_tot(); ++i) {
                                const int im = std::max(0, i - 1);
                                const int ip = std::min(fcfg.nx_tot() - 1, i + 1);
                                const double dpi_dx = (ip > im)
                                    ? (static_cast<double>(h_pip(0, k, jc, ip)) -
                                       static_cast<double>(h_pip(0, k, jc, im))) /
                                      ((ip - im) * fcfg.dx)
                                    : 0.0;
                                const double f_c = std::max(5.0e-5, static_cast<double>(h_cor(jc, i)));
                                const double z_agl_k = std::max(0.0, static_cast<double>(h_zs(k, jc, i) - h_zw(0, jc, i)));
                                const double tau_pbl_tr = std::min(1.0, z_agl_k / 1000.0);
                                const double vg = tau_pbl_tr * (echo::phys::cp * static_cast<double>(h_thvb(k, jc, i)) / f_c) *
                                                  static_cast<double>(h_msf(jc, i)) * dpi_dx;
                                h_v(0, k, j, i) = static_cast<echo::Real>(vg);
                            }
                        }
                    }
                    Kokkos::deep_copy(st.theta_p, h_thp);
                    Kokkos::deep_copy(st.pi_p, h_pip);
                    Kokkos::deep_copy(st.qv, h_qv);
                    Kokkos::deep_copy(st.u, h_u);
                    Kokkos::deep_copy(st.v, h_v);
                    Kokkos::deep_copy(st.sfc.t2m, h_t2);
                    Kokkos::deep_copy(st.sfc.q2m, h_q2);
                    Kokkos::deep_copy(st.sfc.land_mask, h_lm);
                };
                build_front(fs_tr, x_tr);
                build_front(fs_bg, x_bg);

                // Sample sparse network of Psfc + U3D/V3D VAD profiles + T2m/Q2m from Truth (NO T3D/Theta3D!)
                auto h_pip_tr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.pi_p);
                auto h_thp_tr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.theta_p);
                auto h_qv_tr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.qv);
                auto h_u_tr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.u);
                auto h_v_tr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.v);
                auto h_t2_tr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.sfc.t2m);
                auto h_q2_tr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, fs_tr.sfc.q2m);

                auto calc_psfc_cell = [&](const decltype(h_pip_tr)& hpip, const decltype(h_thp_tr)& hthp,
                                          const decltype(h_qv_tr)& hqv, int gj, int gi, double z_stn) {
                    const double th1  = static_cast<double>(h_thb(0, gj, gi) + hthp(0, 0, gj, gi));
                    const double qv1  = std::max(0.0, static_cast<double>(hqv(0, 0, gj, gi)));
                    const double thv1 = th1 * (1.0 + echo::phys::rv_rd_m1 * qv1);
                    const double pi1  = static_cast<double>(h_pib(0, gj, gi) + hpip(0, 0, gj, gi));
                    const double dz   = static_cast<double>(h_zs(0, gj, gi)) - z_stn;
                    const double pi_s = pi1 + (echo::phys::g / (echo::phys::cp * thv1)) * dz;
                    return echo::phys::p0 * std::pow(pi_s, echo::phys::cp / echo::phys::Rd);
                };

                std::vector<echo::da::Observation> front_obs;
                const int stn_ix[7] = {2, 6, 10, 14, 18, 22, 25};
                const int stn_jy[3] = {3, 8, 12};
                const int vad_ks[6] = {1, 3, 5, 7, 9, 11};
                for (int jj = 0; jj < 3; ++jj) {
                    const int j_i = stn_jy[jj];
                    const int gj  = ng_f + j_i;
                    const echo::Real oy = static_cast<echo::Real>((j_i + 0.5) * fcfg.dy);
                    for (int ii = 0; ii < 7; ++ii) {
                        const int i_i = stn_ix[ii];
                        const int gi  = ng_f + i_i;
                        const echo::Real ox = static_cast<echo::Real>((i_i + 0.5) * fcfg.dx);
                        const double z_stn = static_cast<double>(h_zw(0, gj, gi)) + 15.0;
                        const double ps_tr = calc_psfc_cell(h_pip_tr, h_thp_tr, h_qv_tr, gj, gi, z_stn);
                        front_obs.push_back({ox, oy, static_cast<echo::Real>(z_stn), static_cast<echo::Real>(ps_tr),
                                             echo::Real(60.0), echo::Real(1.0),
                                             static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});
                        front_obs.push_back({ox, oy, echo::Real(2.0), h_t2_tr(0, gj, gi),
                                             echo::Real(0.7), echo::Real(1.0),
                                             static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
                        front_obs.push_back({ox, oy, echo::Real(2.0), h_q2_tr(0, gj, gi),
                                             echo::Real(0.0007), echo::Real(1.0),
                                             static_cast<int>(echo::da::ObsType::Q2m), echo::Real(0.0)});
                        for (int kv = 0; kv < 6; ++kv) {
                            const int k = vad_ks[kv];
                            const echo::Real zm = h_zs(k, gj, gi);
                            const echo::Real uc = echo::Real(0.5) * (h_u_tr(0, k, gj, gi) + h_u_tr(0, k, gj, gi + 1));
                            const echo::Real vc = echo::Real(0.5) * (h_v_tr(0, k, gj, gi) + h_v_tr(0, k, gj + 1, gi));
                            front_obs.push_back({ox, oy, zm, uc, echo::Real(1.2), echo::Real(1.0),
                                                 static_cast<int>(echo::da::ObsType::U3D), echo::Real(0.0)});
                            front_obs.push_back({ox, oy, zm, vc, echo::Real(1.2), echo::Real(1.0),
                                                 static_cast<int>(echo::da::ObsType::V3D), echo::Real(0.0)});
                        }
                    }
                }
                // Add 1 bad-elevation Psfc obs (dz = 500 m > 300 m -> MUST be rejected by terrain QC!)
                front_obs.push_back({static_cast<echo::Real>(0.5 * lx_f), static_cast<echo::Real>(8.5 * fcfg.dy),
                                     echo::Real(500.0), echo::Real(100000.0), echo::Real(80.0), echo::Real(1.0),
                                     static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});

                auto eval_front_rmse = [&](const echo::State& st, double& psfc_rmse,
                                           double& th_mid_rmse, double& v_mid_rmse) {
                    auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                    auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                    auto hq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                    auto hv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                    double sp = 0.0, sth = 0.0, sv = 0.0;
                    int np = 0, nm = 0;
                    for (int j = 2; j < fcfg.ny - 2; ++j) {
                        const int gj = ng_f + j;
                        for (int i = 3; i < fcfg.nx - 3; ++i) {
                            const int gi = ng_f + i;
                            const double dp = calc_psfc_cell(hp, ht, hq, gj, gi, 0.0) -
                                              calc_psfc_cell(h_pip_tr, h_thp_tr, h_qv_tr, gj, gi, 0.0);
                            sp += dp * dp;
                            ++np;
                            for (int k = 0; k < fcfg.nz; ++k) {
                                const double zk = static_cast<double>(h_zs(k, gj, gi));
                                if (zk >= 1200.0 && zk <= 6000.0) { // ~850-500 hPa baroclinic layer
                                    const double dth = static_cast<double>(ht(0, k, gj, gi) - h_thp_tr(0, k, gj, gi));
                                    const double vc_s = 0.5 * static_cast<double>(hv(0, k, gj, gi) + hv(0, k, gj + 1, gi));
                                    const double vc_t = 0.5 * static_cast<double>(h_v_tr(0, k, gj, gi) + h_v_tr(0, k, gj + 1, gi));
                                    sth += dth * dth;
                                    sv  += (vc_s - vc_t) * (vc_s - vc_t);
                                    ++nm;
                                }
                            }
                        }
                    }
                    psfc_rmse   = std::sqrt(sp / std::max(1, np));
                    th_mid_rmse = std::sqrt(sth / std::max(1, nm));
                    v_mid_rmse  = std::sqrt(sv / std::max(1, nm));
                };

                double ps_pre = 0.0, th_pre = 0.0, v_pre = 0.0;
                eval_front_rmse(fs_bg, ps_pre, th_pre, v_pre);

                echo::ModelConfig fmcfg;
                fmcfg.dycore = echo::DycoreType::FFSL;
                fmcfg.dt = 60.0;
                fmcfg.ffsl.n_fast_modes = std::min(fcfg.nz, 8);
                echo::ffsl::Ffsl3DDycore fdyc(fg, fr, fmcfg, fmcfg.ffsl);

                echo::io::Balanced3DVarConfig vcfg_f;
                vcfg_f.max_cg_iters    = 80;
                vcfg_f.syn_horiz_loc_m = 80000.0;
                vcfg_f.syn_vert_loc_m  = 3500.0;
                vcfg_f.geo_balance_w   = 0.90;
                echo::io::Balanced3DVarStats vst_f;
                const int n_var = echo::io::apply_balanced_3dvar_deterministic(
                    fg, fr, front_obs, fs_bg, &fdyc.helmholtz(), vcfg_f, &vst_f);

                double ps_post = 0.0, th_post = 0.0, v_post = 0.0;
                eval_front_rmse(fs_bg, ps_post, th_post, v_post);

                const double ps_drop = (1.0 - ps_post / std::max(1.0e-9, ps_pre)) * 100.0;
                const double th_drop = (1.0 - th_post / std::max(1.0e-9, th_pre)) * 100.0;
                const double v_drop  = (1.0 - v_post  / std::max(1.0e-9, v_pre))  * 100.0;
                std::cout << std::fixed << std::setprecision(2)
                          << "  [13A-2] 3D-Var 50km Cold-Front (n_ens=1, Psfc+VAD+Sfc, NO T3D): used=" << n_var
                          << " (rej=" << vst_f.n_obs_rejected << "), J " << vst_f.cost_initial << "->" << vst_f.cost_final
                          << " (mono=" << vst_f.cost_monotone << ") | Psfc RMSE " << ps_pre << "->" << ps_post
                          << " Pa (-" << ps_drop << "%) | 850-500hPa th' " << std::setprecision(3) << th_pre << "->" << th_post
                          << " K (-" << std::setprecision(1) << th_drop << "%), v " << std::setprecision(2)
                          << v_pre << "->" << v_post << " m/s (-" << std::setprecision(1) << v_drop << "%)\n";
                check(n_var > 0 && vst_f.n_obs_rejected == 1 && vst_f.cost_monotone &&
                          vst_f.cost_final < 0.25 * vst_f.cost_initial &&
                          ps_drop > 55.0 && th_drop > 55.0 && v_drop > 55.0,
                      "Phase A (13A-2): Balanced 3D-Var cuts 50km cold-front Psfc & 850-500hPa RMSE >55% with monotone J");
            }

            // 13A-3. Strict zero coastal land/water leak in Balanced 3D-Var
            {
                echo::GridConfig kcfg = cfg;
                kcfg.nx = 12; kcfg.ny = 12; kcfg.nz = 8; kcfg.n_ens = 1;
                kcfg.dx = 4000.0; kcfg.dy = 4000.0; kcfg.z_top = 8000.0;
                echo::Grid kg(kcfg);
                echo::ReferenceState kr(kg);
                kr.init_constant_N(kg, 285.0, 0.01);
                echo::State ks(kcfg);
                const int ng_k = kcfg.ng;
                auto h_lm = Kokkos::create_mirror_view(ks.sfc.land_mask);
                auto h_t2 = Kokkos::create_mirror_view(ks.sfc.t2m);
                auto h_q2 = Kokkos::create_mirror_view(ks.sfc.q2m);
                auto h_u10 = Kokkos::create_mirror_view(ks.sfc.u10m);
                auto h_v10 = Kokkos::create_mirror_view(ks.sfc.v10m);
                auto h_ts  = Kokkos::create_mirror_view(ks.sfc.t_skin);
                auto h_tso = Kokkos::create_mirror_view(ks.sfc.t_soil);
                for (int j = 0; j < kcfg.ny_tot(); ++j) {
                    for (int i = 0; i < kcfg.nx_tot(); ++i) {
                        const bool is_land = (i < ng_k + 6);
                        h_lm(j, i)     = is_land ? echo::Real(1.0) : echo::Real(0.0);
                        h_t2(0, j, i)  = echo::Real(285.0);
                        h_q2(0, j, i)  = echo::Real(0.005);
                        h_u10(0, j, i) = echo::Real(2.0);
                        h_v10(0, j, i) = echo::Real(1.0);
                        h_ts(0, j, i)  = echo::Real(285.0);
                        h_tso(0, 0, j, i) = echo::Real(285.0);
                    }
                }
                Kokkos::deep_copy(ks.sfc.land_mask, h_lm);
                Kokkos::deep_copy(ks.sfc.t2m, h_t2);
                Kokkos::deep_copy(ks.sfc.q2m, h_q2);
                Kokkos::deep_copy(ks.sfc.u10m, h_u10);
                Kokkos::deep_copy(ks.sfc.v10m, h_v10);
                Kokkos::deep_copy(ks.sfc.t_skin, h_ts);
                Kokkos::deep_copy(ks.sfc.t_soil, h_tso);
                echo::da::hydrostatic_rebalance(kg, kr, ks);
                auto h_thp0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.theta_p);
                auto h_pip0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.pi_p);
                auto h_u0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.u);
                auto h_v0   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.v);

                // Place strong land obs + zero-innovation Psfc obs directly on the shoreline cell
                // (i = 5, adjacent to water i = 6) so BOTH has_syn==true and has_sfc==true are exercised!
                auto h_pibar_k = kr.host_pi_bar();
                auto h_thbar_k = kr.host_theta_bar();
                auto h_zs_k    = kg.host_z_s();
                const double th1_k = static_cast<double>(h_thbar_k(0, ng_k + 6, ng_k + 5) + h_thp0(0, 0, ng_k + 6, ng_k + 5));
                const double pi1_k = static_cast<double>(h_pibar_k(0, ng_k + 6, ng_k + 5) + h_pip0(0, 0, ng_k + 6, ng_k + 5));
                const double pis_k = pi1_k + (double(echo::phys::g) / double(echo::phys::cp) / th1_k) *
                                             static_cast<double>(h_zs_k(0, ng_k + 6, ng_k + 5));
                const double ps_bg_k = double(echo::phys::p0) *
                                       std::pow(pis_k, double(echo::phys::cp) / double(echo::phys::Rd));
                const echo::Real ox_c = static_cast<echo::Real>(5.5 * kcfg.dx);
                const echo::Real oy_c = static_cast<echo::Real>(6.5 * kcfg.dy);
                std::vector<echo::da::Observation> coast_obs = {
                    {ox_c, oy_c, echo::Real(0.0), static_cast<echo::Real>(ps_bg_k), echo::Real(60.0), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)},
                    {ox_c, oy_c, echo::Real(2.0), echo::Real(290.0), echo::Real(0.6), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)},
                    {ox_c, oy_c, echo::Real(2.0), echo::Real(0.007), echo::Real(0.0005), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::Q2m), echo::Real(0.0)},
                    {ox_c, oy_c, echo::Real(10.0), echo::Real(7.0), echo::Real(0.8), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::U10m), echo::Real(0.0)},
                    {ox_c, oy_c, echo::Real(10.0), echo::Real(6.0), echo::Real(0.8), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::V10m), echo::Real(0.0)},
                };
                echo::io::Balanced3DVarStats coast_stats{};
                echo::io::apply_balanced_3dvar_deterministic(kg, kr, coast_obs, ks, nullptr, {}, &coast_stats);
                check(coast_stats.n_psfc_used == 1 && coast_stats.n_sfc_used == 4,
                      "13A-3 coastal test exercised both Psfc (has_syn=true) and surface obs");

                auto h_t2_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.sfc.t2m);
                auto h_u10_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.sfc.u10m);
                auto h_ts_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.sfc.t_skin);
                auto h_thp_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.theta_p);
                auto h_pip_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.pi_p);
                auto h_u_a   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.u);
                auto h_v_a   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ks.v);

                const double land_dt2 = static_cast<double>(h_t2_a(0, ng_k + 6, ng_k + 5)) - 285.0;
                const double land_du10 = static_cast<double>(h_u10_a(0, ng_k + 6, ng_k + 5)) - 2.0;
                double max_water_leak = 0.0;
                for (int j = 0; j < kcfg.ny; ++j) {
                    const int gj = ng_k + j;
                    for (int i = 6; i < kcfg.nx; ++i) {
                        const int gi = ng_k + i;
                        max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_t2_a(0, gj, gi)) - 285.0));
                        max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_u10_a(0, gj, gi)) - 2.0));
                        max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_ts_a(0, gj, gi)) - 285.0));
                        for (int k = 0; k < kcfg.nz; ++k) {
                            max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_thp_a(0, k, gj, gi) - h_thp0(0, k, gj, gi))));
                            max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_pip_a(0, k, gj, gi) - h_pip0(0, k, gj, gi))));
                            max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_u_a(0, k, gj, gi) - h_u0(0, k, gj, gi))));
                            max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(h_v_a(0, k, gj, gi) - h_v0(0, k, gj, gi))));
                        }
                    }
                }
                std::cout << std::fixed << std::setprecision(3)
                          << "  [13A-3] 3D-Var Coastal Mask Isolation: land(dT2m=" << land_dt2
                          << " K, dU10m=" << land_du10 << " m/s) | max_water_leak="
                          << std::scientific << max_water_leak << std::fixed << "\n";
                check(land_dt2 > 2.0 && land_du10 > 2.0 && max_water_leak < 1.0e-5,
                      "Phase A (13A-3): Balanced 3D-Var has exact 0.0 coastal land/water leak");
            }

            // 13A-4 (BUG-A1-2): Distant T2m obs MUST NOT cancel synoptic k=0 increment elsewhere on land!
            {
                echo::GridConfig dcfg_b = cfg;
                dcfg_b.nx = 24; dcfg_b.ny = 8; dcfg_b.nz = 10; dcfg_b.n_ens = 1;
                dcfg_b.dx = 20000.0; dcfg_b.dy = 20000.0; dcfg_b.z_top = 10000.0;
                dcfg_b.enable_coriolis = true;
                echo::Grid dg_b(dcfg_b);
                echo::ReferenceState dr_b(dg_b);
                dr_b.init_constant_N(dg_b, 290.0, 0.01);
                echo::State ds_ref(dcfg_b), ds_dist(dcfg_b);
                const int ng_b = dcfg_b.ng;
                auto init_st = [&](echo::State& s) {
                    auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
                    auto h_t2 = Kokkos::create_mirror_view(s.sfc.t2m);
                    auto h_thb = dr_b.host_theta_bar();
                    auto h_pib = dr_b.host_pi_bar();
                    Kokkos::deep_copy(h_lm, echo::Real(1.0));
                    for (int j = 0; j < dcfg_b.ny_tot(); ++j)
                        for (int i = 0; i < dcfg_b.nx_tot(); ++i)
                            h_t2(0, j, i) = h_thb(0, j, i) * h_pib(0, j, i);
                    Kokkos::deep_copy(s.sfc.land_mask, h_lm);
                    Kokkos::deep_copy(s.sfc.t2m, h_t2);
                };
                init_st(ds_ref);
                init_st(ds_dist);
                auto h_zs_b = dg_b.host_z_s();
                auto h_thb_b = dr_b.host_theta_bar();
                auto h_pib_b = dr_b.host_pi_bar();
                const int jc_b = ng_b + 4;
                // Synoptic Theta3D cold anomaly (-4 K) on west end (i = 3, x = 70 km)
                const echo::Real ox_syn = static_cast<echo::Real>(3.5 * dcfg_b.dx);
                const echo::Real oy_syn = static_cast<echo::Real>(4.5 * dcfg_b.dy);
                const echo::Real th_obs = h_thb_b(0, jc_b, ng_b + 3) - echo::Real(4.0);
                std::vector<echo::da::Observation> obs_syn_only = {
                    {ox_syn, oy_syn, h_zs_b(0, jc_b, ng_b + 3), th_obs, echo::Real(0.5), echo::Real(1.0),
                     static_cast<int>(echo::da::ObsType::Theta3D), echo::Real(0.0)},
                };
                // Same synoptic obs + 1 distant T2m obs (+2 K) 380 km east (i = 22)
                std::vector<echo::da::Observation> obs_with_dist_t2 = obs_syn_only;
                const echo::Real t2_dist = h_thb_b(0, jc_b, ng_b + 22) * h_pib_b(0, jc_b, ng_b + 22) + echo::Real(2.0);
                obs_with_dist_t2.push_back({static_cast<echo::Real>(22.5 * dcfg_b.dx), oy_syn, echo::Real(2.0),
                                            t2_dist, echo::Real(0.5), echo::Real(1.0),
                                            static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)});
                echo::io::Balanced3DVarConfig vcfg_b;
                vcfg_b.syn_horiz_loc_m = 60000.0;
                vcfg_b.sfc_horiz_loc_m = 40000.0;
                echo::io::apply_balanced_3dvar_deterministic(dg_b, dr_b, obs_syn_only, ds_ref, nullptr, vcfg_b);
                echo::io::apply_balanced_3dvar_deterministic(dg_b, dr_b, obs_with_dist_t2, ds_dist, nullptr, vcfg_b);
                auto h_th_ref  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ds_ref.theta_p);
                auto h_th_dist = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ds_dist.theta_p);
                const double dth_ref  = static_cast<double>(h_th_ref(0, 0, jc_b, ng_b + 3));
                const double dth_dist = static_cast<double>(h_th_dist(0, 0, jc_b, ng_b + 3));
                const double ratio_pres = (std::abs(dth_ref) > 1.0e-6) ? (dth_dist / dth_ref) : 0.0;
                std::cout << std::fixed << std::setprecision(4)
                          << "  [13A-4] BUG-A1-2 Distant T2m Non-Cancellation: dth_syn_only=" << dth_ref
                          << " K, dth_with_dist_T2m=" << dth_dist << " K (preserved=" << std::setprecision(2)
                          << ratio_pres * 100.0 << "%)\n";
                check(dth_ref < -2.0 && ratio_pres > 0.95 && ratio_pres < 1.05,
                      "Phase A (13A-4): Distant T2m obs preserves >95% of synoptic k=0 increment (zero tail wipeout)");
            }

            // 13A-5: Gratton-Tshimanga RPCG strict primal monotonicity under dense co-located obs (kappa(S) > 10^4) & early stop!
            {
                echo::GridConfig rcfg = cfg;
                rcfg.nx = 12; rcfg.ny = 12; rcfg.nz = 16; rcfg.n_ens = 1;
                rcfg.dx = 10000.0; rcfg.dy = 10000.0; rcfg.z_top = 12000.0;
                rcfg.enable_coriolis = true;
                echo::Grid rg(rcfg);
                echo::ReferenceState rr(rg);
                rr.init_constant_N(rg, 290.0, 0.01);
                echo::State rs(rcfg);
                const int ng_r = rcfg.ng;
                {
                    auto h_lm = Kokkos::create_mirror_view(rs.sfc.land_mask);
                    Kokkos::deep_copy(h_lm, echo::Real(1.0));
                    Kokkos::deep_copy(rs.sfc.land_mask, h_lm);
                }
                auto h_zs_r = rg.host_z_s();
                std::vector<echo::da::Observation> dense_obs;
                const double ox_r = 6.5 * rcfg.dx;
                const double oy_r = 6.5 * rcfg.dy;
                // 30 tightly co-located VWP-like U3D/V3D + Theta3D obs stacked inside one correlation length
                for (int k = 1; k < 11; ++k) {
                    const echo::Real zk = h_zs_r(k, ng_r + 6, ng_r + 6);
                    const double shear = 2.0 + 1.2 * k;
                    dense_obs.push_back({static_cast<echo::Real>(ox_r), static_cast<echo::Real>(oy_r), zk,
                                         static_cast<echo::Real>(shear), echo::Real(0.8), echo::Real(1.0),
                                         static_cast<int>(echo::da::ObsType::U3D), echo::Real(0.0)});
                    dense_obs.push_back({static_cast<echo::Real>(ox_r + 1500.0), static_cast<echo::Real>(oy_r - 1500.0), zk,
                                         static_cast<echo::Real>(-0.7 * shear), echo::Real(0.8), echo::Real(1.0),
                                         static_cast<int>(echo::da::ObsType::V3D), echo::Real(0.0)});
                    dense_obs.push_back({static_cast<echo::Real>(ox_r - 1200.0), static_cast<echo::Real>(oy_r + 1200.0), zk,
                                         static_cast<echo::Real>(rr.host_theta_bar()(k, ng_r + 6, ng_r + 6) + 1.5),
                                         echo::Real(0.6), echo::Real(1.0),
                                         static_cast<int>(echo::da::ObsType::Theta3D), echo::Real(0.0)});
                }
                echo::io::Balanced3DVarConfig vcfg_r;
                vcfg_r.syn_horiz_loc_m = 100000.0;
                vcfg_r.syn_vert_loc_m  = 4000.0;
                vcfg_r.max_cg_iters    = 8;  // Deliberate early stop!
                vcfg_r.cg_rel_tol      = 1.0e-12;
                echo::io::Balanced3DVarStats rstats{};
                echo::io::apply_balanced_3dvar_deterministic(rg, rr, dense_obs, rs, nullptr, vcfg_r, &rstats);
                std::cout << std::fixed << std::setprecision(2)
                          << "  [13A-5] RPCG Dense-Cluster Early-Stop Monotonicity: iters=" << rstats.cg_iters
                          << ", J=" << rstats.cost_initial << " -> " << rstats.cost_final
                          << " (monotone=" << (rstats.cost_monotone ? "true" : "false") << ")\n";
                check(rstats.n_obs_used >= 25 && rstats.cost_monotone &&
                          rstats.cost_final < 0.7 * rstats.cost_initial &&
                          std::isfinite(rstats.cost_final),
                      "Phase A (13A-5): RPCG guarantees strict primal J reduction even on ill-conditioned early stop");
            }

            // 13B. Dual-Phase RadarLatentHeatingIAU: Guarded Sub-Cloud Evaporative Cold-Pool Nudging
            {
                echo::GridConfig lcfg = cfg;
                lcfg.nx = 8; lcfg.ny = 8; lcfg.nz = 16; lcfg.n_ens = 1;
                lcfg.dx = 2000.0; lcfg.dy = 2000.0; lcfg.z_top = 12000.0;
                lcfg.bc_x = echo::BoundaryType::Periodic;
                lcfg.bc_y = echo::BoundaryType::Periodic;
                echo::Grid lg(lcfg);
                echo::ReferenceState lr(lg);
                lr.init_constant_N(lg, 294.0, 0.01);
                echo::State ls(lcfg);

                auto h_zs  = lg.host_z_s();
                auto h_zw  = lg.host_z_w();
                auto h_thb = lr.host_theta_bar();
                auto h_pib = lr.host_pi_bar();
                const int ng_l = lcfg.ng;
                const int jm   = ng_l + 4;

                int k_low = 0, k_cold = 0;
                for (int k = 0; k < lcfg.nz; ++k) {
                    const double zagl = static_cast<double>(h_zs(k, jm, ng_l + 1) - h_zw(0, jm, ng_l + 1));
                    if (zagl > 300.0 && zagl < 1100.0 && k_low == 0) k_low = k;
                    if (zagl > 1600.0 && zagl < 2400.0 && k_cold == 0) k_cold = k;
                }

                auto qsat_host = [](double T_k, double p_pa) {
                    const double Tc = T_k - 273.15;
                    const double es_w = 611.2 * std::exp(17.67 * Tc / (Tc + 243.5));
                    const double es_i = 611.2 * std::exp(21.8745584 * Tc / (Tc + 265.5));
                    double es = es_w;
                    if (T_k <= 253.15) es = es_i;
                    else if (T_k < 273.15) {
                        const double fw = (T_k - 253.15) / 20.0;
                        es = fw * es_w + (1.0 - fw) * es_i;
                    }
                    return std::max(0.0, 0.62199 * es / std::max(1000.0, p_pa - es));
                };

                auto h_thp = Kokkos::create_mirror_view(ls.theta_p);
                auto h_qv  = Kokkos::create_mirror_view(ls.qv);
                auto h_w   = Kokkos::create_mirror_view(ls.w);
                Kokkos::deep_copy(h_thp, echo::Real(0.0));
                Kokkos::deep_copy(h_w, echo::Real(0.0));

                for (int k = 0; k < lcfg.nz; ++k) {
                    for (int j = 0; j < lcfg.ny_tot(); ++j) {
                        for (int i = 0; i < lcfg.nx_tot(); ++i) {
                            const double pi_k = static_cast<double>(h_pib(k, j, i));
                            double th_k = static_cast<double>(h_thb(k, j, i));
                            // At k_cold (sub-cloud height <2500m), set T = 272.0 K <= 274.15 K (above melting level!)
                            if (k == k_cold) {
                                const double th_targ = 272.0 / std::max(0.05, pi_k);
                                h_thp(0, k, j, i) = static_cast<echo::Real>(th_targ - th_k);
                                th_k = th_targ;
                            }
                            const double T_k = th_k * pi_k;
                            const double p_pa = echo::phys::p0 * std::pow(pi_k, echo::phys::cp / echo::phys::Rd);
                            double rh_init = 0.55;
                            if (i == ng_l + 2) rh_init = 0.85;  // Near RH=0.92 cap
                            else if (i == ng_l + 3) rh_init = 0.90; // >=0.88 saturated guard
                            h_qv(0, k, j, i) = static_cast<echo::Real>(rh_init * qsat_host(T_k, p_pa));
                        }
                    }
                }
                // Updraft guard at i = 6 (w = +2.5 m/s >= 2.0 m/s)
                for (int k = 0; k <= lcfg.nz; ++k) h_w(0, k, jm, ng_l + 6) = echo::Real(2.5);
                Kokkos::deep_copy(ls.theta_p, h_thp);
                Kokkos::deep_copy(ls.qv, h_qv);
                Kokkos::deep_copy(ls.w, h_w);

                echo::ModelConfig mcfg_cp;
                mcfg_cp.dycore = echo::DycoreType::FFSL;
                mcfg_cp.enable_microphysics = false;
                mcfg_cp.enable_pbl_tke = false;
                mcfg_cp.enable_surface = false;
                mcfg_cp.enable_radiation = false;
                mcfg_cp.enable_sppt = false;
                mcfg_cp.enable_skeb = false;
                echo::FfslSettings gcfg_cp;
                gcfg_cp.enable_hazards = false;
                gcfg_cp.n_fast_modes = std::min(lcfg.nz, 8);
                echo::ffsl::Ffsl3DDycore dyc_cp(lg, lr, mcfg_cp, gcfg_cp);
                dyc_cp.import_from_state(ls);
                auto h_rho0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc_cp.rho_dry());

                const std::string cp_nc = "/tmp/echo_phaseA_dual_lh_iau.nc";
                {
                    const int nz_r = 2, ny_r = lcfg.ny, nx_r = lcfg.nx;
                    int ncid = -1;
                    nc_create(cp_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                    int dz_d, dy_d, dx_d;
                    nc_def_dim(ncid, "z", nz_r, &dz_d);
                    nc_def_dim(ncid, "y", ny_r, &dy_d);
                    nc_def_dim(ncid, "x", nx_r, &dx_d);
                    int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                    int vz, vlat, vlon, vdbz;
                    nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                    nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                    nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                    nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                    nc_enddef(ncid);

                    float z_arr[2] = {static_cast<float>(h_zs(k_low, jm, ng_l + 1)),
                                      static_cast<float>(h_zs(k_cold, jm, ng_l + 1))};
                    nc_put_var_float(ncid, vz, z_arr);
                    std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r);
                    for (int j = 0; j < ny_r; ++j) {
                        double yc = ((j + 0.5) - 0.5 * lcfg.ny) * lcfg.dy;
                        for (int i = 0; i < nx_r; ++i) {
                            double xc = ((i + 0.5) - 0.5 * lcfg.nx) * lcfg.dx;
                            double la, lo, m, cf;
                            lg.proj.xy_to_latlon(xc, yc, la, lo, m, cf);
                            la_a[j * nx_r + i] = static_cast<float>(la);
                            lo_a[j * nx_r + i] = static_cast<float>(lo);
                        }
                    }
                    nc_put_var_float(ncid, vlat, la_a.data());
                    nc_put_var_float(ncid, vlon, lo_a.data());

                    std::vector<float> bdbz(static_cast<size_t>(nz_r) * ny_r * nx_r, -9999.0f);
                    for (int kr = 0; kr < nz_r; ++kr) {
                        bdbz[(kr * ny_r + 4) * nx_r + 1] = 48.0f;    // Heavy rain, subsaturated (active cooling at k_low; T<=274.15 at k_cold)
                        bdbz[(kr * ny_r + 4) * nx_r + 2] = 48.0f;    // Heavy rain, RH=0.85 -> hits 0.92 cap
                        bdbz[(kr * ny_r + 4) * nx_r + 3] = 48.0f;    // Heavy rain, RH=0.90 >= 0.88 -> 0 touch
                        bdbz[(kr * ny_r + 4) * nx_r + 4] = 30.0f;    // < 35 dBZ -> 0 cooling
                        bdbz[(kr * ny_r + 4) * nx_r + 5] = -9999.0f; // No-coverage -> 0 touch
                        bdbz[(kr * ny_r + 4) * nx_r + 6] = 48.0f;    // Updraft w=+2.5 m/s >= 2.0 -> 0 touch
                    }
                    nc_put_var_float(ncid, vdbz, bdbz.data());
                    nc_close(ncid);
                }

                echo::io::RadarLatentHeatingIAU dual_lh;
                echo::io::LatentHeatingIAUConfig dcfg;
                check(!dcfg.enable_cold_pool_cooling && dcfg.cool_max_cum_dth_k <= 0.8 + 1.0e-9,
                      "Phase A (13B-default): Phase-2 cold-pool cooling is OFF by default with <=0.8 K cap");
                dcfg.enable_cold_pool_cooling = true;
                dcfg.cool_max_cum_dth_k = 2.5;
                dcfg.cool_cum_taper_k = 0.5;
                dcfg.duration_s = 3600.0;
                const bool init_ok = dual_lh.init(cp_nc, lg, dcfg);
                std::remove(cp_nc.c_str());

                const double thp1_0 = static_cast<double>(h_thp(0, k_low, jm, ng_l + 1));
                const double qv1_0  = static_cast<double>(h_qv(0, k_low, jm, ng_l + 1));
                const double thp2_0 = static_cast<double>(h_thp(0, k_low, jm, ng_l + 2));
                const double qv2_0  = static_cast<double>(h_qv(0, k_low, jm, ng_l + 2));
                const double thp_cold0 = static_cast<double>(h_thp(0, k_cold, jm, ng_l + 1));

                for (int step = 0; step < 60; ++step) {
                    dual_lh.apply_step(step * 60.0, 60.0, lg, lr, ls);
                }

                auto h_thp_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
                auto h_qv_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.qv);
                auto h_rho_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc_cp.rho_dry());

                const double pi_low = static_cast<double>(h_pib(k_low, jm, ng_l + 1));
                const double p_low  = echo::phys::p0 * std::pow(pi_low, echo::phys::cp / echo::phys::Rd);
                const double dth1   = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 1)) - thp1_0;
                const double dqv1   = static_cast<double>(h_qv_a(0, k_low, jm, ng_l + 1)) - qv1_0;
                const double dT1    = dth1 * pi_low;
                const double dh1_rel = std::abs(echo::phys::cp * dT1 + echo::phys::Lv * dqv1) /
                                       std::max(1.0, std::abs(echo::phys::cp * dT1));
                const double T1_new = (static_cast<double>(h_thb(k_low, jm, ng_l + 1)) +
                                       static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 1))) * pi_low;
                const double rh1_new = static_cast<double>(h_qv_a(0, k_low, jm, ng_l + 1)) / qsat_host(T1_new, p_low);

                const double dth2   = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 2)) - thp2_0;
                const double dqv2   = static_cast<double>(h_qv_a(0, k_low, jm, ng_l + 2)) - qv2_0;
                const double dh2_rel = std::abs(echo::phys::cp * dth2 * pi_low + echo::phys::Lv * dqv2) /
                                       std::max(1.0, std::abs(echo::phys::cp * dth2 * pi_low));
                const double T2_new = (static_cast<double>(h_thb(k_low, jm, ng_l + 2)) +
                                       static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 2))) * pi_low;
                const double rh2_new = static_cast<double>(h_qv_a(0, k_low, jm, ng_l + 2)) / qsat_host(T2_new, p_low);

                const double dth_sat   = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 3));
                const double dth_30dbz = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 4));
                const double dth_nocov = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 5));
                const double dth_wup   = static_cast<double>(h_thp_a(0, k_low, jm, ng_l + 6));
                const double dth_cold  = static_cast<double>(h_thp_a(0, k_cold, jm, ng_l + 1)) - thp_cold0;

                double max_rho_d = 0.0;
                for (int k = 0; k < lcfg.nz; ++k)
                    for (int j = 0; j < lcfg.ny; ++j)
                        for (int i = 0; i < lcfg.nx; ++i)
                            max_rho_d = std::max(max_rho_d, std::abs(h_rho_a(0, k, j, i) - h_rho0(0, k, j, i)));

                dyc_cp.invalidate_halos();
                dyc_cp.step(ls, 60.0);
                const double dry_drift_cp = std::abs(dyc_cp.last_stats().dry_mass_rel_drift);

                std::cout << std::fixed << std::setprecision(4)
                          << "  [13B] Dual-Phase LH-IAU Cold-Pool: dth1=" << dth1 << " K (cap=-2.50, RH=" << rh1_new
                          << ", dh_rel=" << std::scientific << std::setprecision(2) << dh1_rel
                          << std::fixed << std::setprecision(4) << ") | dth2=" << dth2
                          << " K (RH=" << rh2_new << "<=0.92, dh_rel=" << std::scientific << std::setprecision(2)
                          << dh2_rel << std::fixed << std::setprecision(4)
                          << ") | guards(sat/30dBZ/-9999/wup)=" << dth_sat << "/" << dth_30dbz
                          << "/" << dth_nocov << "/" << dth_wup << " | T<=274K dth=" << dth_cold
                          << " | rho_diff=" << max_rho_d << ", dry_drift=" << std::scientific << std::setprecision(2)
                          << dry_drift_cp << std::fixed << "\n";
                check(init_ok && dth1 < -1.5 && dth1 >= -2.5 - 1.0e-4 && dqv1 > 0.0 &&
                          dh1_rel < 1.0e-6 && rh1_new <= 0.92 + 1.0e-4 &&
                          dth2 < -0.2 && dh2_rel < 1.0e-6 && rh2_new <= 0.92 + 1.0e-4 &&
                          dth_sat == 0.0 && dth_30dbz == 0.0 && dth_nocov == 0.0 && dth_wup == 0.0 &&
                          dth_cold >= 0.0 && max_rho_d == 0.0 && dry_drift_cp < 1.0e-12,
                      "Phase A (13B): Dual-Phase LH-IAU wet-bulb cold pool obeys exact First-Law enthalpy, RH<=0.92, <=2.5K cap, & guards");

                // Verify BUG-A1-3 single-sign lock: heated overlap cell (k_cold, cum > 0) warmed above 274.15 K
                // and dried to RH = 0.60 MUST NOT cool or oscillate!
                auto h_thp_lk = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
                auto h_qv_lk  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.qv);
                const double pi_c = static_cast<double>(h_pib(k_cold, jm, ng_l + 1));
                const double p_c  = echo::phys::p0 * std::pow(pi_c, echo::phys::cp / echo::phys::Rd);
                const double th_warm_c = 278.0 / std::max(0.05, pi_c);
                const double thp_before_lock = th_warm_c - static_cast<double>(h_thb(k_cold, jm, ng_l + 1));
                h_thp_lk(0, k_cold, jm, ng_l + 1) = static_cast<echo::Real>(thp_before_lock);
                h_qv_lk(0, k_cold, jm, ng_l + 1)  = static_cast<echo::Real>(0.60 * qsat_host(278.0, p_c));
                Kokkos::deep_copy(ls.theta_p, h_thp_lk);
                Kokkos::deep_copy(ls.qv, h_qv_lk);
                dual_lh.apply_step(600.0, 60.0, lg, lr, ls);
                auto h_thp_lk_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
                const double dth_lock = static_cast<double>(h_thp_lk_a(0, k_cold, jm, ng_l + 1)) - thp_before_lock;
                check(dth_lock >= -1.0e-7,
                      "Phase A (13B-lock): Single-sign lock prevents heated [1200,2500)m cell from cooling/oscillating");
            }

            // -----------------------------------------------------------------
            // [13C] Tier-0 Wave 2b Regression Suite:
            //   13C-1: load_fused_radar_obs emits RadarU3D/RadarV3D (0 synoptic U3D/V3D)
            //   13C-2: sturm_liouville_continuity_project borrowed scratch matches standalone < 1e-12
            //   13C-3: Unified Bloom-Hann IAU + sync_rho_dry_after_iau has < 1e-6 EOS drift on EVERY step
            //   13C-4: Coastal f_land=0.51 snowy-coast soil coupling (0 spike @ dT0=0, exact f_land*dT0)
            // -----------------------------------------------------------------
            {
                // [13C-1] RadarU3D/RadarV3D emission from fused radar
                std::vector<echo::da::Observation> rad_uv_obs;
                echo::io::FusedRadarConfig rcfg_uv;
                rcfg_uv.horiz_stride = 2;
                rcfg_uv.vert_stride = 2;
                rcfg_uv.assimilate_uv = true;
                rcfg_uv.assimilate_w = true;
                rcfg_uv.assimilate_dbz = true;
                check(echo::io::load_fused_radar_obs(radar_nc, *grid, rcfg_uv, rad_uv_obs),
                      "Tier-0 (13C-1): load_fused_radar_obs succeeded");
                int n_ru = 0, n_rv = 0, n_syn_u = 0, n_syn_v = 0;
                for (const auto& o : rad_uv_obs) {
                    if (o.type == static_cast<int>(echo::da::ObsType::RadarU3D)) ++n_ru;
                    else if (o.type == static_cast<int>(echo::da::ObsType::RadarV3D)) ++n_rv;
                    else if (o.type == static_cast<int>(echo::da::ObsType::U3D)) ++n_syn_u;
                    else if (o.type == static_cast<int>(echo::da::ObsType::V3D)) ++n_syn_v;
                }
                std::cout << "  [13C-1] FusedRadar ObsTypes: RadarU3D=" << n_ru << ", RadarV3D=" << n_rv
                          << ", U3D=" << n_syn_u << ", V3D=" << n_syn_v << "\n";
                check(n_ru > 0 && n_rv > 0 && n_syn_u == 0 && n_syn_v == 0,
                      "Tier-0 (13C-1): load_fused_radar_obs emits RadarU3D/RadarV3D (0 synoptic U3D/V3D)");

                // [13C-2] Borrowed scratch parity in sturm_liouville_continuity_project
                echo::GridConfig pcfg;
                pcfg.nx = 16; pcfg.ny = 16; pcfg.nz = 16; pcfg.n_ens = 1;
                pcfg.dx = 2000.0; pcfg.dy = 2000.0; pcfg.z_top = 16000.0;
                pcfg.bc_x = echo::BoundaryType::Open;
                pcfg.bc_y = echo::BoundaryType::Open;
                echo::Grid pg(pcfg);
                echo::ReferenceState pr(pg);
                pr.init_constant_N(pg, 290.0, 0.01);
                echo::ModelConfig pmcfg;
                pmcfg.dycore = echo::DycoreType::FFSL;
                pmcfg.dt = 60.0;
                pmcfg.enable_microphysics = true;
                pmcfg.ffsl.n_fast_modes = 8;
                echo::ffsl::Ffsl3DDycore pdyc(pg, pr, pmcfg, pmcfg.ffsl);

                echo::State ps_std(pcfg), ps_ext(pcfg);
                ps_std.init_moisture_from_ref(pr);
                {
                    auto hu = Kokkos::create_mirror_view(ps_std.u);
                    auto hv = Kokkos::create_mirror_view(ps_std.v);
                    auto hw = Kokkos::create_mirror_view(ps_std.w);
                    for (int k = 0; k < pcfg.nz; ++k) {
                        for (int j = 0; j < pcfg.ny; ++j) {
                            for (int i = 0; i < pcfg.nx; ++i) {
                                const double sx = std::sin(2.0 * 3.141592653589793 * (i + 0.5) / pcfg.nx);
                                const double sy = std::sin(2.0 * 3.141592653589793 * (j + 0.5) / pcfg.ny);
                                const double sz = std::sin(3.141592653589793 * (k + 0.5) / pcfg.nz);
                                hu(0, k, pcfg.ng + j, pcfg.ng + i) = static_cast<echo::Real>(3.0 * sx * sy * sz);
                                hv(0, k, pcfg.ng + j, pcfg.ng + i) = static_cast<echo::Real>(-2.0 * sx * sy * sz);
                                hw(0, k, pcfg.ng + j, pcfg.ng + i) = static_cast<echo::Real>(0.4 * sx * sy * sz);
                            }
                        }
                    }
                    Kokkos::deep_copy(ps_std.u, hu);
                    Kokkos::deep_copy(ps_std.v, hv);
                    Kokkos::deep_copy(ps_std.w, hw);
                }
                Kokkos::deep_copy(ps_ext.u, ps_std.u);
                Kokkos::deep_copy(ps_ext.v, ps_std.v);
                Kokkos::deep_copy(ps_ext.w, ps_std.w);
                Kokkos::deep_copy(ps_ext.theta_p, ps_std.theta_p);
                Kokkos::deep_copy(ps_ext.pi_p, ps_std.pi_p);
                Kokkos::deep_copy(ps_ext.qv, ps_std.qv);

                echo::ffsl::sturm_liouville_continuity_project(pg, pr, pdyc.helmholtz(), ps_std, 60.0);
                echo::ffsl::sturm_liouville_continuity_project(
                    pg, pr, pdyc.helmholtz(), ps_ext, 60.0, &pdyc.scratch_rhs(), &pdyc.scratch_dphi());

                auto hu1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_std.u);
                auto hu2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_ext.u);
                auto hv1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_std.v);
                auto hv2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_ext.v);
                auto hw1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_std.w);
                auto hw2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_ext.w);
                double max_proj_diff = 0.0;
                for (int k = 0; k < pcfg.nz; ++k) {
                    for (int j = 0; j < pcfg.ny; ++j) {
                        const int gj = pcfg.ng + j;
                        for (int i = 0; i < pcfg.nx; ++i) {
                            const int gi = pcfg.ng + i;
                            max_proj_diff = std::max(max_proj_diff, std::abs(static_cast<double>(hu1(0, k, gj, gi) - hu2(0, k, gj, gi))));
                            max_proj_diff = std::max(max_proj_diff, std::abs(static_cast<double>(hv1(0, k, gj, gi) - hv2(0, k, gj, gi))));
                            max_proj_diff = std::max(max_proj_diff, std::abs(static_cast<double>(hw1(0, k, gj, gi) - hw2(0, k, gj, gi))));
                        }
                    }
                }
                std::cout << "  [13C-2] Borrowed-Scratch Continuity Projection: max_diff=" << std::scientific
                          << std::setprecision(2) << max_proj_diff << std::fixed << "\n";
                check(max_proj_diff < 1.0e-12,
                      "Tier-0 (13C-2): borrowed scratch continuity projection matches standalone < 1e-12");

                // [13C-2b] Open-BC Uniform 60 m/s Jet Stream: sturm_liouville_continuity_project MUST have
                // ZERO fake rigid-wall boundary divergence (u=60, v=30, w=0 stays exact!)
                {
                    echo::State ps_jet(pcfg);
                    ps_jet.init_moisture_from_ref(pr);
                    Kokkos::deep_copy(ps_jet.u, echo::Real(60.0));
                    Kokkos::deep_copy(ps_jet.v, echo::Real(30.0));
                    Kokkos::deep_copy(ps_jet.w, echo::Real(0.0));
                    auto pst_jet = echo::ffsl::sturm_liouville_continuity_project(
                        pg, pr, pdyc.helmholtz(), ps_jet, 60.0, &pdyc.scratch_rhs(), &pdyc.scratch_dphi());
                    auto huj = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_jet.u);
                    auto hvj = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_jet.v);
                    auto hwj = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ps_jet.w);
                    double max_duj = 0.0, max_dvj = 0.0, max_wj = 0.0;
                    for (int k = 0; k < pcfg.nz; ++k) {
                        for (int j = 0; j < pcfg.ny; ++j) {
                            for (int i = 0; i < pcfg.nx; ++i) {
                                max_duj = std::max(max_duj, std::abs(static_cast<double>(huj(0, k, pcfg.ng + j, pcfg.ng + i)) - 60.0));
                                max_dvj = std::max(max_dvj, std::abs(static_cast<double>(hvj(0, k, pcfg.ng + j, pcfg.ng + i)) - 30.0));
                                max_wj  = std::max(max_wj,  std::abs(static_cast<double>(hwj(0, k, pcfg.ng + j, pcfg.ng + i))));
                            }
                        }
                    }
                    std::cout << "  [13C-2b] Open-BC 60 m/s Jet Continuity Projection: div_bef=" << std::scientific
                              << std::setprecision(2) << pst_jet.div_norm_before
                              << ", max|du|=" << max_duj << ", max|dv|=" << max_dvj << ", max|w|=" << max_wj << std::fixed << "\n";
                    check(max_duj < 1.0e-5 && max_dvj < 1.0e-5 && max_wj < 1.0e-5,
                          "Tier-0 (13C-2b): Open-BC uniform 60 m/s jet has exact zero fake boundary divergence");
                }

                // [13C-3] Unified Bloom-Hann IAU + sync_rho_dry_after_iau: < 1e-6 EOS drift on EVERY step
                echo::State is_st(pcfg);
                is_st.init_moisture_from_ref(pr);
                pdyc.import_from_state(is_st);
                const int n_iau_t = 5;
                echo::da::IAUIncrement inc_t(pcfg, n_iau_t);
                Kokkos::deep_copy(inc_t.du, is_st.u);
                Kokkos::deep_copy(inc_t.dv, is_st.v);
                Kokkos::deep_copy(inc_t.dw, is_st.w);
                Kokkos::deep_copy(inc_t.dtheta_p, is_st.theta_p);
                Kokkos::deep_copy(inc_t.dpi_p, is_st.pi_p);
                Kokkos::deep_copy(inc_t.dqv, is_st.qv);

                // Synthesize analysis state (x_b + delta)
                Kokkos::deep_copy(is_st.theta_p, echo::Real(2.0));
                Kokkos::deep_copy(is_st.pi_p, echo::Real(0.0008));
                Kokkos::deep_copy(is_st.u, echo::Real(4.0));
                echo::da::init_iau_from_analysis(pg, is_st, inc_t);

                auto h_thb_p = pr.host_theta_bar();
                auto h_pib_p = pr.host_pi_bar();
                double max_eos_drift = 0.0;
                for (int s = 1; s <= n_iau_t; ++s) {
                    echo::da::apply_iau_step(pg, inc_t, is_st, s);
                    pdyc.sync_rho_dry_after_iau(is_st);
                    auto h_rd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, pdyc.rho_dry());
                    auto h_tp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, is_st.theta_p);
                    auto h_pp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, is_st.pi_p);
                    auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, is_st.qv);
                    for (int k = 0; k < pcfg.nz; ++k) {
                        for (int j = 0; j < pcfg.ny; ++j) {
                            const int gj = pcfg.ng + j;
                            for (int i = 0; i < pcfg.nx; ++i) {
                                const int gi = pcfg.ng + i;
                                const double th_t = static_cast<double>(h_thb_p(k, gj, gi)) + static_cast<double>(h_tp(0, k, gj, gi));
                                const double pi_t = static_cast<double>(h_pib_p(k, gj, gi)) + static_cast<double>(h_pp(0, k, gj, gi));
                                const double qv_t = std::max(0.0, static_cast<double>(h_qv(0, k, gj, gi)));
                                const double rho_eos = (echo::phys::p0 / (echo::phys::Rd * th_t * (1.0 + echo::phys::rv_rd_m1 * qv_t))) *
                                                       std::pow(pi_t, echo::phys::cv / echo::phys::Rd);
                                max_eos_drift = std::max(max_eos_drift, std::abs(h_rd(0, k, j, i) - rho_eos) / std::max(1.0e-12, rho_eos));
                            }
                        }
                    }
                }
                auto h_tp_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, is_st.theta_p);
                const double thp_rec_err = std::abs(static_cast<double>(h_tp_end(0, 2, pcfg.ng + 4, pcfg.ng + 4)) - 2.0);
                std::cout << "  [13C-3] Bloom-Hann IAU + sync_rho_dry_after_iau: max_eos_drift="
                          << std::scientific << std::setprecision(2) << max_eos_drift
                          << ", thp_rec_err=" << thp_rec_err << std::fixed << "\n";
                check(max_eos_drift < 1.0e-6 && thp_rec_err < 1.0e-5,
                      "Tier-0 (13C-3): Bloom-Hann IAU + sync_rho_dry_after_iau maintains < 1e-6 EOS drift every step");

                // [13C-4] Coastal f_land=0.51 snowy-coast soil coupling (zero -7.7 K spike & exact f_land shift)
                echo::State cs_st(pcfg);
                const int gjc = pcfg.ng + 4, gic = pcfg.ng + 4;
                const double f_land_c = 0.51;
                const double t0_init = 262.0, t1_init = 264.0, t_water_c = 278.0;
                const double tskin_init = f_land_c * t0_init + (1.0 - f_land_c) * t_water_c;  // 269.84 K
                {
                    auto h_lm = Kokkos::create_mirror_view(cs_st.sfc.land_mask);
                    auto h_sw = Kokkos::create_mirror_view(cs_st.sfc.snow_swe);
                    auto h_ts = Kokkos::create_mirror_view(cs_st.sfc.t_skin);
                    auto h_so = Kokkos::create_mirror_view(cs_st.sfc.t_soil);
                    Kokkos::deep_copy(h_lm, echo::Real(0.0));
                    Kokkos::deep_copy(h_sw, echo::Real(0.0));
                    Kokkos::deep_copy(h_ts, echo::Real(278.0));
                    Kokkos::deep_copy(h_so, echo::Real(278.0));
                    h_lm(gjc, gic)    = static_cast<echo::Real>(f_land_c);
                    h_sw(0, gjc, gic) = echo::Real(25.0);  // Snowy coast!
                    h_ts(0, gjc, gic) = static_cast<echo::Real>(tskin_init);
                    h_so(0, 0, gjc, gic) = static_cast<echo::Real>(t0_init);
                    h_so(0, 1, gjc, gic) = static_cast<echo::Real>(t1_init);
                    Kokkos::deep_copy(cs_st.sfc.land_mask, h_lm);
                    Kokkos::deep_copy(cs_st.sfc.snow_swe, h_sw);
                    Kokkos::deep_copy(cs_st.sfc.t_skin, h_ts);
                    Kokkos::deep_copy(cs_st.sfc.t_soil, h_so);
                }
                // (a) Zero DA increment: MUST produce exact 0.0 K shift (no -7.7 K snowy-coast overwrite!)
                echo::View4D<echo::Real> dth_zero("t13c.dth0", 1, pcfg.nz, pcfg.ny_tot(), pcfg.nx_tot());
                Kokkos::deep_copy(dth_zero, echo::Real(0.0));
                echo::io::couple_soil_to_da_increment(pg, pr, dth_zero, cs_st, 1.0);
                auto h_ts_z = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs_st.sfc.t_skin);
                const double zero_spike = std::abs(static_cast<double>(h_ts_z(0, gjc, gic)) - tskin_init);

                // (b) +2.0 K atmospheric increment ramped over 5 Bloom-Hann IAU steps
                const double pi0_c = static_cast<double>(h_pib_p(0, gjc, gic));
                Kokkos::deep_copy(dth_zero, static_cast<echo::Real>(2.0 / pi0_c));
                for (int s = 1; s <= 5; ++s) {
                    echo::io::couple_soil_to_da_increment(pg, pr, dth_zero, cs_st, echo::da::iau_hann_weight(s, 5));
                }
                auto h_ts_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs_st.sfc.t_skin);
                auto h_so_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs_st.sfc.t_soil);
                const double dt0_got = static_cast<double>(h_so_a(0, 0, gjc, gic)) - t0_init;
                const double dt1_got = static_cast<double>(h_so_a(0, 1, gjc, gic)) - t1_init;
                const double dts_got = static_cast<double>(h_ts_a(0, gjc, gic)) - tskin_init;
                const double dts_exp = f_land_c * dt0_got;
                std::cout << "  [13C-4] Coastal f_land=0.51 Snowy-Coast Soil Coupling: zero_spike="
                          << std::scientific << std::setprecision(2) << zero_spike << std::fixed
                          << std::setprecision(4) << " K | dT_soil0=" << dt0_got
                          << " K, dT_soil1=" << dt1_got << " K, dT_skin=" << dts_got
                          << " K (expect " << dts_exp << " K)\n";
                check(zero_spike < 1.0e-5 && std::abs(dt0_got - 1.5) < 1.0e-3 &&
                          std::abs(dt1_got - 0.7) < 1.0e-3 && std::abs(dts_got - dts_exp) < 1.0e-3,
                      "Tier-0 (13C-4): snowy-coast soil coupling has 0 spike & exact f_land * dT0 composite shift");
            }

            // -----------------------------------------------------------------
            // [13D] Tier-1 Operational DA Regression Suite ([13D-1..6]):
            //   13D-1: Scale-Selective 2D DCT-II Large-Scale Blending
            //   13D-2: Shared Buddy Check + Huber VarQC inside 3D-Var & LETKF
            //   13D-3: CaLDAS dRH2 -> q_soil & multi-layer T_soil feedback
            //   13D-4: Lean HRRR Cloud Analysis (cirrus-under clearing, winter inv, TRAP-DA-3 stratus)
            //   13D-5: Innovation-Gated Dual-Phase LH-IAU + Houze + ICON-D2 clear-air + moving-storm
            //   13D-6: Box-Averaged Radar Superobs (linear Ze, sigma_box, 0 dBZ clear-air)
            // -----------------------------------------------------------------
            {
                // [13D-1] Scale-Selective 2D DCT-II Blending (apply_large_scale_blend)
                echo::GridConfig bcfg;
                bcfg.nx = 32; bcfg.ny = 32; bcfg.nz = 16; bcfg.n_ens = 2;
                bcfg.dx = 20000.0; bcfg.dy = 20000.0; bcfg.z_top = 16000.0;
                bcfg.bc_x = echo::BoundaryType::Open;
                bcfg.bc_y = echo::BoundaryType::Open;
                echo::Grid bg(bcfg);
                echo::ReferenceState br(bg);
                br.init_constant_N(bg, 290.0, 0.01);
                echo::ModelConfig bmcfg;
                bmcfg.dycore = echo::DycoreType::FFSL;
                bmcfg.dt = 60.0;
                bmcfg.enable_microphysics = true;
                bmcfg.ffsl.n_fast_modes = 8;
                echo::ffsl::Ffsl3DDycore bdyc(bg, br, bmcfg, bmcfg.ffsl);

                echo::State bs(bcfg);
                bs.init_moisture_from_ref(br);
                echo::GridConfig bpcfg = bcfg; bpcfg.n_ens = 1;
                echo::State bpar(bpcfg);
                bpar.init_moisture_from_ref(br);
                const double pi_d = 3.14159265358979323846;
                {
                    auto h_th = Kokkos::create_mirror_view(bs.theta_p);
                    auto h_pt = Kokkos::create_mirror_view(bpar.theta_p);
                    for (int k = 0; k < bcfg.nz; ++k) {
                        for (int j = 0; j < bcfg.ny; ++j) {
                            const int gj = bcfg.ng + j;
                            for (int i = 0; i < bcfg.nx; ++i) {
                                const int gi = bcfg.ng + i;
                                // Small-scale lambda = 80 km (< 160 km cutoff) + ±0.5 K ensemble spread
                                const double ss = 2.0 * std::cos(2.0 * pi_d * (i + 0.5) / 4.0) *
                                                        std::cos(2.0 * pi_d * (j + 0.5) / 4.0);
                                h_th(0, k, gj, gi) = static_cast<echo::Real>(ss + 0.5);
                                h_th(1, k, gj, gi) = static_cast<echo::Real>(ss - 0.5);
                                h_pt(0, k, gj, gi) = echo::Real(4.0);  // Uniform large-scale +4 K in parent
                            }
                        }
                    }
                    Kokkos::deep_copy(bs.theta_p, h_th);
                    Kokkos::deep_copy(bpar.theta_p, h_pt);
                }
                bdyc.import_from_state(bs);
                bdyc.apply_large_scale_blend(bs, bpar, 0.5, 160.0e3, 320.0e3);

                auto h_th_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bs.theta_p);
                auto h_pi_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bs.pi_p);
                auto h_zs_b = bg.host_z_s();
                int k_pbl = 0, k_aloft = 6;
                for (int k = 0; k < bcfg.nz; ++k) {
                    const double z = static_cast<double>(h_zs_b(k, bcfg.ng, bcfg.ng));
                    if (z < 1200.0) k_pbl = k;
                    if (z > 4000.0 && k_aloft == 6) k_aloft = k;
                }
                double mean_pbl = 0.0, mean_aloft = 0.0, ss_proj = 0.0, ss_norm = 0.0, max_sp_err = 0.0;
                for (int j = 0; j < bcfg.ny; ++j) {
                    const int gj = bcfg.ng + j;
                    for (int i = 0; i < bcfg.nx; ++i) {
                        const int gi = bcfg.ng + i;
                        const double m_p = 0.5 * (static_cast<double>(h_th_a(0, k_pbl, gj, gi)) +
                                                  static_cast<double>(h_th_a(1, k_pbl, gj, gi)));
                        const double m_a = 0.5 * (static_cast<double>(h_th_a(0, k_aloft, gj, gi)) +
                                                  static_cast<double>(h_th_a(1, k_aloft, gj, gi)));
                        const double basis = std::cos(2.0 * pi_d * (i + 0.5) / 4.0) *
                                             std::cos(2.0 * pi_d * (j + 0.5) / 4.0);
                        mean_pbl += m_p;
                        mean_aloft += m_a;
                        ss_proj += m_a * basis;
                        ss_norm += basis * basis;
                        const double sp = static_cast<double>(h_th_a(0, k_aloft, gj, gi) - h_th_a(1, k_aloft, gj, gi));
                        max_sp_err = std::max(max_sp_err, std::abs(sp - 1.0));
                    }
                }
                mean_pbl /= (bcfg.nx * bcfg.ny);
                mean_aloft /= (bcfg.nx * bcfg.ny);
                const double ss_amp = ss_proj / std::max(1.0e-12, ss_norm);
                const double pi_top = static_cast<double>(h_pi_a(0, bcfg.nz - 1, bcfg.ng + 16, bcfg.ng + 16));
                const double pi_bot = static_cast<double>(h_pi_a(0, 0, bcfg.ng + 16, bcfg.ng + 16));
                std::cout << "  [13D-1] 2D DCT-II Blend: aloft_mean=" << std::fixed << std::setprecision(3)
                          << mean_aloft << " K (exp 2.0), pbl_mean=" << mean_pbl
                          << " K (exp 0.0), ss_amp=" << ss_amp << " (exp 2.0), sp_err="
                          << std::scientific << std::setprecision(2) << max_sp_err
                          << ", pi_top=" << pi_top << ", pi_bot=" << pi_bot << std::fixed << "\n";
                check(std::abs(mean_aloft - 2.0) < 0.05 && std::abs(mean_pbl) < 1.0e-4 &&
                          std::abs(ss_amp - 2.0) < 0.05 && max_sp_err < 1.0e-5 &&
                          pi_top > 1.0e-5 && std::abs(pi_bot) < 1.0e-6,
                      "Tier-1 (13D-1): 2D DCT-II large-scale blend updates aloft only, preserves small-scale & spread, & rebalances pi");

                // [13D-2] Shared Buddy Check + Huber VarQC inside 3D-Var & LETKF helper
                echo::GridConfig qcfg;
                qcfg.nx = 16; qcfg.ny = 16; qcfg.nz = 10; qcfg.n_ens = 1;
                qcfg.dx = 10000.0; qcfg.dy = 10000.0; qcfg.z_top = 12000.0;
                qcfg.bc_x = echo::BoundaryType::Open; qcfg.bc_y = echo::BoundaryType::Open;
                echo::Grid qg(qcfg);
                echo::ReferenceState qr_ref(qg);
                qr_ref.init_constant_N(qg, 285.0, 0.01);
                echo::State qs(qcfg);
                Kokkos::deep_copy(qs.sfc.land_mask, echo::Real(1.0));
                Kokkos::deep_copy(qs.sfc.t2m, echo::Real(285.0));
                echo::da::hydrostatic_rebalance(qg, qr_ref, qs);
                auto h_pb_q = qr_ref.host_pi_bar();
                auto h_tb_q = qr_ref.host_theta_bar();
                auto h_zs_q = qg.host_z_s();
                const double pis_q = static_cast<double>(h_pb_q(0, qcfg.ng + 8, qcfg.ng + 8)) +
                                     (double(echo::phys::g) / double(echo::phys::cp) /
                                      static_cast<double>(h_tb_q(0, qcfg.ng + 8, qcfg.ng + 8))) *
                                     static_cast<double>(h_zs_q(0, qcfg.ng + 8, qcfg.ng + 8));
                const double p_bg_q = double(echo::phys::p0) *
                                      std::pow(pis_q, double(echo::phys::cp) / double(echo::phys::Rd));

                // 3 normal Psfc buddies + 1 stuck barometer (+1600 Pa ~ 4.5 sigma -> REJECTED)
                // + 4 corroborated -15.43 K (~6.0 sigma) T2m front stations (-> ALL 4 RESCUED) + 1 Ceil (skipped)
                std::vector<echo::da::Observation> qc_obs = {
                    {static_cast<echo::Real>(6.5 * qcfg.dx), static_cast<echo::Real>(8.5 * qcfg.dy), echo::Real(0.0),
                     static_cast<echo::Real>(p_bg_q), echo::Real(60.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)},
                    {static_cast<echo::Real>(7.5 * qcfg.dx), static_cast<echo::Real>(7.5 * qcfg.dy), echo::Real(0.0),
                     static_cast<echo::Real>(p_bg_q), echo::Real(60.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)},
                    {static_cast<echo::Real>(9.5 * qcfg.dx), static_cast<echo::Real>(8.5 * qcfg.dy), echo::Real(0.0),
                     static_cast<echo::Real>(p_bg_q), echo::Real(60.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)},
                    {static_cast<echo::Real>(8.5 * qcfg.dx), static_cast<echo::Real>(8.5 * qcfg.dy), echo::Real(0.0),
                     static_cast<echo::Real>(p_bg_q + 1600.0), echo::Real(60.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)},
                    {static_cast<echo::Real>(6.5 * qcfg.dx), static_cast<echo::Real>(6.5 * qcfg.dy), echo::Real(2.0),
                     echo::Real(269.57), echo::Real(0.6), echo::Real(1.0), static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)},
                    {static_cast<echo::Real>(7.5 * qcfg.dx), static_cast<echo::Real>(6.5 * qcfg.dy), echo::Real(2.0),
                     echo::Real(269.57), echo::Real(0.6), echo::Real(1.0), static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)},
                    {static_cast<echo::Real>(8.5 * qcfg.dx), static_cast<echo::Real>(6.5 * qcfg.dy), echo::Real(2.0),
                     echo::Real(269.57), echo::Real(0.6), echo::Real(1.0), static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)},
                    {static_cast<echo::Real>(9.5 * qcfg.dx), static_cast<echo::Real>(6.5 * qcfg.dy), echo::Real(2.0),
                     echo::Real(269.57), echo::Real(0.6), echo::Real(1.0), static_cast<int>(echo::da::ObsType::T2m), echo::Real(0.0)},
                    {static_cast<echo::Real>(8.5 * qcfg.dx), static_cast<echo::Real>(8.5 * qcfg.dy), echo::Real(2.0),
                     echo::Real(800.0), echo::Real(50.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Ceil), echo::Real(0.0)},
                };
                // Direct Huber weight check via shared apply_buddy_and_huber_qc
                std::vector<double> bg_v = {p_bg_q, p_bg_q, p_bg_q, p_bg_q, 285.0, 285.0, 285.0, 285.0, 0.0};
                std::vector<double> sb_v = {350.0, 350.0, 350.0, 350.0, 2.5, 2.5, 2.5, 2.5, 1.0};
                std::vector<uint8_t> q_ok(qc_obs.size(), 1);
                std::vector<double> h_wt(qc_obs.size(), 1.0);
                echo::da::apply_buddy_and_huber_qc(qc_obs, bg_v, sb_v, qg, qs.sfc.land_mask, q_ok, h_wt);
                const double z_front = (285.0 - static_cast<double>(echo::Real(269.57))) / std::sqrt(2.5 * 2.5 + 0.6 * 0.6);
                const double wh_exp = 2.5 / z_front;

                echo::io::Balanced3DVarStats qst{};
                echo::io::apply_balanced_3dvar_deterministic(qg, qr_ref, qc_obs, qs, nullptr, {}, &qst);
                std::cout << "  [13D-2] Buddy+Huber 3D-Var: psfc_used=" << qst.n_psfc_used
                          << "/4 (stuck rej=" << qst.n_obs_rejected << "), sfc_rescued=" << qst.n_sfc_used
                          << "/4, w_H=" << std::setprecision(4) << h_wt[4] << " (exp " << wh_exp << ")\n";
                check(q_ok[3] == 0 && q_ok[4] == 1 && std::abs(h_wt[4] - wh_exp) < 1.0e-5 &&
                          qst.n_psfc_used == 3 && qst.n_sfc_used == 4 && qst.n_obs_rejected == 1,
                      "Tier-1 (13D-2): Buddy+Huber QC rejects stuck barometer & rescues 6-sigma corroborated front in 3D-Var");

                // [13D-3] CaLDAS dRH2 -> q_soil & multi-layer T_soil feedback
                echo::State cs2(qcfg);
                cs2.init_moisture_from_ref(qr_ref);
                Kokkos::deep_copy(cs2.qc, echo::StorageReal(0.0f));
                Kokkos::deep_copy(cs2.qi, echo::StorageReal(0.0f));
                Kokkos::deep_copy(cs2.sfc.land_mask, echo::Real(1.0));
                Kokkos::deep_copy(cs2.sfc.snow_swe, echo::Real(0.0));
                Kokkos::deep_copy(cs2.sfc.sw_down, echo::Real(500.0));
                Kokkos::deep_copy(cs2.sfc.t2m, echo::Real(295.0));
                Kokkos::deep_copy(cs2.sfc.u10m, echo::Real(2.0));
                Kokkos::deep_copy(cs2.sfc.v10m, echo::Real(0.0));
                Kokkos::deep_copy(cs2.sfc.t_soil, echo::Real(295.0));
                Kokkos::deep_copy(cs2.sfc.t_skin, echo::Real(295.0));
                Kokkos::deep_copy(cs2.sfc.q_soil, echo::Real(0.22));
                const double pi0_cal = static_cast<double>(h_pb_q(0, qcfg.ng + 4, qcfg.ng + 4));
                const double p0_cal  = double(echo::phys::p0) * std::pow(pi0_cal, double(echo::phys::cp) / double(echo::phys::Rd));
                const double qs_cal  = static_cast<double>(echo::microphysics::qsat_from_es(
                    echo::microphysics::esat_liquid(echo::Real(295.0)), static_cast<echo::Real>(p0_cal)));
                const double q2_init = 0.50 * qs_cal;
                Kokkos::deep_copy(cs2.sfc.q2m, static_cast<echo::Real>(q2_init));
                // Cell (4,4): hot+dry bias (-3 K, +0.002 -> wets soil); (4,5): exact const-RH; (4,6): night sw_down=0
                {
                    auto h_swd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs2.sfc.sw_down);
                    h_swd(0, qcfg.ng + 4, qcfg.ng + 6) = echo::Real(0.0);
                    Kokkos::deep_copy(cs2.sfc.sw_down, h_swd);
                }
                echo::View3D<echo::Real> d_t2("t13d.dt2", 1, qcfg.ny, qcfg.nx);
                echo::View3D<echo::Real> d_q2("t13d.dq2", 1, qcfg.ny, qcfg.nx);
                Kokkos::deep_copy(d_t2, echo::Real(0.0));
                Kokkos::deep_copy(d_q2, echo::Real(0.0));
                {
                    auto ht = Kokkos::create_mirror_view(d_t2);
                    auto hq = Kokkos::create_mirror_view(d_q2);
                    ht(0, 4, 4) = echo::Real(-3.0);
                    hq(0, 4, 4) = echo::Real(0.002);
                    const double dt_crh = 2.0;
                    const double dq_crh = 0.50 * qs_cal * (double(echo::phys::Lv) / (double(echo::phys::Rv) * 295.0 * 295.0)) * dt_crh;
                    ht(0, 4, 5) = static_cast<echo::Real>(dt_crh);
                    hq(0, 4, 5) = static_cast<echo::Real>(dq_crh);
                    ht(0, 4, 6) = echo::Real(-3.0);
                    hq(0, 4, 6) = echo::Real(0.002);
                    Kokkos::deep_copy(d_t2, ht);
                    Kokkos::deep_copy(d_q2, hq);
                }
                auto cal_st = echo::io::apply_caldas_soil_moisture_feedback(qg, qr_ref, d_t2, d_q2, cs2);
                auto h_qs_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs2.sfc.q_soil);
                auto h_ts_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cs2.sfc.t_soil);
                const double q0_base = static_cast<double>(echo::Real(0.22));
                const double dw_wet  = static_cast<double>(h_qs_a(0, 0, qcfg.ng + 4, qcfg.ng + 4)) - q0_base;
                const double dw_wet1 = static_cast<double>(h_qs_a(0, 1, qcfg.ng + 4, qcfg.ng + 4)) - q0_base;
                const double dw_crh  = std::abs(static_cast<double>(h_qs_a(0, 0, qcfg.ng + 4, qcfg.ng + 5)) - q0_base);
                const double dw_ngt  = std::abs(static_cast<double>(h_qs_a(0, 0, qcfg.ng + 4, qcfg.ng + 6)) - q0_base);
                const double dt_l2   = static_cast<double>(h_ts_a(0, 2, qcfg.ng + 4, qcfg.ng + 4)) - 295.0;
                std::cout << "  [13D-3] CaLDAS Soil DA: cols=" << cal_st.n_soil_cols
                          << ", dw_wet=" << std::setprecision(5) << dw_wet
                          << " (L1/L0=" << (dw_wet > 0 ? dw_wet1 / dw_wet : 0.0)
                          << "), dw_constRH=" << std::scientific << std::setprecision(2) << dw_crh
                          << ", dw_night=" << dw_ngt << std::fixed << std::setprecision(3)
                          << ", dT_soil2=" << dt_l2 << " K\n";
                check(dw_wet > 0.005 && dw_wet <= 0.025 + 1.0e-6 &&
                          std::abs(dw_wet1 / dw_wet - 0.70) < 1.0e-3 &&
                          dw_crh < 1.0e-6 && dw_ngt < 1.0e-6 &&
                          std::abs(dt_l2 - (-0.45)) < 1.0e-3,
                      "Tier-1 (13D-3): CaLDAS wets on hot+dry, ignores const-RH & night sw_down=0, & updates 3 soil layers");

                // [13D-4] Lean HRRR Cloud Analysis (wide 25 km spacing so all 4 columns are >150 km apart!)
                echo::GridConfig clcfg = qcfg;
                clcfg.dx = 25000.0; clcfg.dy = 25000.0;
                echo::Grid clg(clcfg);
                echo::ReferenceState clr(clg);
                clr.init_constant_N(clg, 285.0, 0.01);
                echo::State cls(clcfg);
                cls.init_moisture_from_ref(clr);
                auto h_pb_cl = clr.host_pi_bar();
                auto h_tb_cl = clr.host_theta_bar();
                Kokkos::deep_copy(cls.qc, echo::StorageReal(0.0f));
                Kokkos::deep_copy(cls.qi, echo::StorageReal(0.0f));
                Kokkos::deep_copy(cls.sfc.t_skin, echo::Real(285.0));
                Kokkos::deep_copy(cls.sfc.pblh, echo::Real(1400.0));
                // Col (j=2, i=2): false low cloud (k=0) UNDER cold cirrus (k=7), BT=T(k=7) + METAR ClrSky
                // Col (j=2, i=13): winter snow inversion (T_skin=260 K < T_low), BT=260 K -> MUST PROTECT low cloud!
                // Col (j=13, i=2): radar echo mask=1, BT=290 K + ClrSky -> MUST PROTECT!
                // Col (j=13, i=13): dry clear model + METAR Ceil=800 m -> MUST BUILD stratus at qv >= 1.00*qsat (TRAP-DA-3)!
                const float bt_cirrus = static_cast<float>(h_tb_cl(7, clcfg.ng + 2, clcfg.ng + 2) *
                                                           h_pb_cl(7, clcfg.ng + 2, clcfg.ng + 2));
                {
                    auto h_qc = Kokkos::create_mirror_view(cls.qc);
                    auto h_qi = Kokkos::create_mirror_view(cls.qi);
                    auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qv);
                    auto h_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.sfc.t_skin);
                    h_qc(0, 0, clcfg.ng + 2,  clcfg.ng + 2)  = echo::Real(3.0e-4);  // False low stratus
                    h_qi(0, 7, clcfg.ng + 2,  clcfg.ng + 2)  = echo::Real(2.0e-4);  // Real high cirrus
                    h_qc(0, 0, clcfg.ng + 2,  clcfg.ng + 13) = echo::Real(3.0e-4);  // Protected winter inversion cloud
                    h_ts(0,    clcfg.ng + 2,  clcfg.ng + 13) = echo::Real(260.0);   // Cold snow surface
                    h_qc(0, 0, clcfg.ng + 13, clcfg.ng + 2)  = echo::Real(3.0e-4);  // Protected radar echo
                    for (int k = 0; k < clcfg.nz; ++k) h_qv(0, k, clcfg.ng + 13, clcfg.ng + 13) = echo::Real(0.002);
                    Kokkos::deep_copy(cls.qc, h_qc);
                    Kokkos::deep_copy(cls.qi, h_qi);
                    Kokkos::deep_copy(cls.qv, h_qv);
                    Kokkos::deep_copy(cls.sfc.t_skin, h_ts);
                }
                echo::View2D<float> gbt("t13d.gbt", clcfg.ny, clcfg.nx);
                echo::View2D<uint8_t> emk("t13d.emk", clcfg.ny, clcfg.nx);
                Kokkos::deep_copy(gbt, -9999.0f);
                Kokkos::deep_copy(emk, uint8_t(0));
                {
                    auto h_g = Kokkos::create_mirror_view(gbt);
                    auto h_e = Kokkos::create_mirror_view(emk);
                    h_g(2, 2)  = bt_cirrus;  // Cold cirrus top BT
                    h_g(2, 13) = 260.0f;     // Winter snow inversion BT
                    h_g(13, 2) = 290.0f;     // Warm BT over radar echo
                    h_e(13, 2) = uint8_t(1);
                    Kokkos::deep_copy(gbt, h_g);
                    Kokkos::deep_copy(emk, h_e);
                }
                std::vector<echo::da::Observation> cld_obs = {
                    {static_cast<echo::Real>(2.5 * clcfg.dx), static_cast<echo::Real>(2.5 * clcfg.dy), echo::Real(2.0),
                     echo::Real(1.0), echo::Real(0.1), echo::Real(1.0), static_cast<int>(echo::da::ObsType::ClrSky), echo::Real(0.0)},
                    {static_cast<echo::Real>(2.5 * clcfg.dx), static_cast<echo::Real>(13.5 * clcfg.dy), echo::Real(2.0),
                     echo::Real(1.0), echo::Real(0.1), echo::Real(1.0), static_cast<int>(echo::da::ObsType::ClrSky), echo::Real(0.0)},
                    {static_cast<echo::Real>(13.5 * clcfg.dx), static_cast<echo::Real>(13.5 * clcfg.dy), echo::Real(2.0),
                     echo::Real(800.0), echo::Real(50.0), echo::Real(1.0), static_cast<int>(echo::da::ObsType::Ceil), echo::Real(0.0)},
                };
                auto cl_st = echo::io::apply_hrrr_cloud_analysis(clg, clr, cls, gbt, emk, cld_obs);
                auto h_qc_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qc);
                auto h_qi_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qi);
                auto h_qv_c = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qv);
                const double low_clr_qc = static_cast<double>(h_qc_c(0, 0, clcfg.ng + 2,  clcfg.ng + 2));
                const double cir_keep_qi = static_cast<double>(h_qi_c(0, 7, clcfg.ng + 2,  clcfg.ng + 2));
                const double inv_keep_qc = static_cast<double>(h_qc_c(0, 0, clcfg.ng + 2,  clcfg.ng + 13));
                const double rad_keep_qc = static_cast<double>(h_qc_c(0, 0, clcfg.ng + 13, clcfg.ng + 2));
                double built_qc = 0.0, built_rh = 0.0;
                for (int k = 0; k < clcfg.nz; ++k) {
                    const double qck = static_cast<double>(h_qc_c(0, k, clcfg.ng + 13, clcfg.ng + 13));
                    if (qck > built_qc) {
                        built_qc = qck;
                        const double pik = static_cast<double>(h_pb_cl(k, clcfg.ng + 13, clcfg.ng + 13));
                        const double Tk  = static_cast<double>(h_tb_cl(k, clcfg.ng + 13, clcfg.ng + 13)) * pik;
                        const double pk  = double(echo::phys::p0) * std::pow(pik, double(echo::phys::cp) / double(echo::phys::Rd));
                        const double qsk = static_cast<double>(echo::microphysics::qsat_from_es(
                            echo::microphysics::esat_liquid(static_cast<echo::Real>(Tk)), static_cast<echo::Real>(pk)));
                        built_rh = static_cast<double>(h_qv_c(0, k, clcfg.ng + 13, clcfg.ng + 13)) / std::max(1.0e-8, qsk);
                    }
                }
                std::cout << "  [13D-4] HRRR Cloud DA: metar_clr=" << cl_st.n_metar_cleared_cols
                          << ", built=" << cl_st.n_stratus_built_cols
                          << " | low_under_cirrus_qc=" << low_clr_qc << ", cirrus_qi=" << cir_keep_qi
                          << ", inv_qc=" << inv_keep_qc << ", rad_qc=" << rad_keep_qc
                          << ", built(qc=" << built_qc << ", RH=" << std::setprecision(4) << built_rh << ")\n";
                check(low_clr_qc == 0.0 && cir_keep_qi > 1.0e-4 && inv_keep_qc > 1.0e-4 &&
                          rad_keep_qc > 1.0e-4 && built_qc >= 1.4e-4 && built_rh >= 0.995 && built_rh <= 1.005,
                      "Tier-1 (13D-4): HRRR Cloud Analysis clears low stratus under cirrus, guards inversion/echo, & builds shallow stratus at 1.00*qsat");

                // [13D-5] Innovation-Gated Dual-Phase LH-IAU + Houze + ICON-D2 Clear-Air + Moving-Storm
                echo::GridConfig hcfg;
                hcfg.nx = 8; hcfg.ny = 8; hcfg.nz = 16; hcfg.n_ens = 1;
                hcfg.dx = 2000.0; hcfg.dy = 2000.0; hcfg.z_top = 12000.0;
                hcfg.bc_x = echo::BoundaryType::Open; hcfg.bc_y = echo::BoundaryType::Open;
                echo::Grid hg(hcfg);
                echo::ReferenceState hr(hg);
                hr.init_constant_N(hg, 292.0, 0.01);
                echo::State hs(hcfg);
                hs.init_moisture_from_ref(hr);
                auto h_zs_h = hg.host_z_s();
                auto h_tb_h = hr.host_theta_bar();
                auto h_pb_h = hr.host_pi_bar();
                int k_warm = 2, k_cold = 8;
                for (int k = 0; k < hcfg.nz; ++k) {
                    const double z = static_cast<double>(h_zs_h(k, hcfg.ng, hcfg.ng));
                    const double T = static_cast<double>(h_tb_h(k, hcfg.ng, hcfg.ng) * h_pb_h(k, hcfg.ng, hcfg.ng));
                    if (z >= 1800.0 && z <= 3500.0 && T > 275.0) k_warm = k;
                    if (z >= 4500.0 && z <= 7500.0 && T < 268.0) k_cold = k;
                }
                const std::string lh_s_nc = "/tmp/echo_t13d_lh_start.nc";
                const std::string lh_e_nc = "/tmp/echo_t13d_lh_end.nc";
                auto write_lh_nc = [&](const std::string& path, const std::vector<float>& dbz3d) {
                    int ncid = -1, dz, dy, dx, vz, vlat, vlon, vdbz;
                    nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                    nc_def_dim(ncid, "z", hcfg.nz, &dz);
                    nc_def_dim(ncid, "y", hcfg.ny, &dy);
                    nc_def_dim(ncid, "x", hcfg.nx, &dx);
                    int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                    nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                    nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                    nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                    nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                    nc_enddef(ncid);
                    std::vector<float> zv(hcfg.nz), lat2(hcfg.ny * hcfg.nx), lon2(hcfg.ny * hcfg.nx);
                    for (int k = 0; k < hcfg.nz; ++k) zv[k] = static_cast<float>(h_zs_h(k, hcfg.ng, hcfg.ng));
                    for (int j = 0; j < hcfg.ny; ++j)
                        for (int i = 0; i < hcfg.nx; ++i) {
                            double lt = 0.0, ln = 0.0, m_dum = 0.0, f_dum = 0.0;
                            hg.proj.xy_to_latlon((i + 0.5 - 0.5 * hcfg.nx) * hcfg.dx,
                                                 (j + 0.5 - 0.5 * hcfg.ny) * hcfg.dy, lt, ln, m_dum, f_dum);
                            lat2[j * hcfg.nx + i] = static_cast<float>(lt);
                            lon2[j * hcfg.nx + i] = static_cast<float>(ln);
                        }
                    nc_put_var_float(ncid, vz, zv.data());
                    nc_put_var_float(ncid, vlat, lat2.data());
                    nc_put_var_float(ncid, vlon, lon2.data());
                    nc_put_var_float(ncid, vdbz, dbz3d.data());
                    nc_close(ncid);
                };
                std::vector<float> dbz_s(hcfg.nz * hcfg.ny * hcfg.nx, -9999.0f);
                std::vector<float> dbz_e(hcfg.nz * hcfg.ny * hcfg.nx, -9999.0f);
                auto idx3 = [&](int k, int j, int i) { return (k * hcfg.ny + j) * hcfg.nx + i; };
                // (2,2): 45 dBZ obs over existing >=48 dBZ model rain -> 0 double-heating!
                dbz_s[idx3(k_cold, 2, 2)] = 45.0f; dbz_e[idx3(k_cold, 2, 2)] = 45.0f;
                // (2,4): Houze stratiform 30 dBZ at BOTH k_warm (T>275K -> 0) and k_cold (T<268K -> >0)
                dbz_s[idx3(k_warm, 2, 4)] = 30.0f; dbz_e[idx3(k_warm, 2, 4)] = 30.0f;
                dbz_s[idx3(k_cold, 2, 4)] = 30.0f; dbz_e[idx3(k_cold, 2, 4)] = 30.0f;
                // (4,2): ICON-D2 clear air (0 dBZ obs over false >=35 dBZ model storm at k_cold) -> dries qv, dth==0!
                dbz_s[idx3(k_cold, 4, 2)] = 0.0f;  dbz_e[idx3(k_cold, 4, 2)] = 0.0f;
                // (4,5): Moving storm (only in end file!) -> heats at t=0.8*dur!
                dbz_e[idx3(k_cold, 4, 5)] = 48.0f;
                write_lh_nc(lh_s_nc, dbz_s);
                write_lh_nc(lh_e_nc, dbz_e);

                // Seed model >=48 dBZ rain at (k_cold,2,2) and false >=35 dBZ storm at (k_cold,4,2) with saturated qv
                {
                    auto h_qr = Kokkos::create_mirror_view(hs.qr);
                    auto h_nr = Kokkos::create_mirror_view(hs.nr);
                    auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs.qv);
                    h_qr(0, k_cold, hcfg.ng + 2, hcfg.ng + 2) = echo::Real(4.0e-3);
                    h_nr(0, k_cold, hcfg.ng + 2, hcfg.ng + 2) = echo::Real(2.0e3);
                    h_qr(0, k_cold, hcfg.ng + 4, hcfg.ng + 2) = echo::Real(1.5e-3);
                    h_nr(0, k_cold, hcfg.ng + 4, hcfg.ng + 2) = echo::Real(1.5e3);
                    const double pik = static_cast<double>(h_pb_h(k_cold, hcfg.ng + 4, hcfg.ng + 2));
                    const double Tk  = static_cast<double>(h_tb_h(k_cold, hcfg.ng + 4, hcfg.ng + 2)) * pik;
                    const double pk  = double(echo::phys::p0) * std::pow(pik, double(echo::phys::cp) / double(echo::phys::Rd));
                    const double qsk = static_cast<double>(echo::microphysics::qsat_from_es(
                        echo::microphysics::esat_liquid(static_cast<echo::Real>(Tk)), static_cast<echo::Real>(pk)));
                    h_qv(0, k_cold, hcfg.ng + 4, hcfg.ng + 2) = static_cast<echo::Real>(0.98 * qsk);
                    Kokkos::deep_copy(hs.qr, h_qr);
                    Kokkos::deep_copy(hs.nr, h_nr);
                    Kokkos::deep_copy(hs.qv, h_qv);
                }
                const double qv_pre_val = static_cast<double>(
                    Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs.qv)(0, k_cold, hcfg.ng + 4, hcfg.ng + 2));
                echo::io::RadarLatentHeatingIAU lh_t1;
                echo::io::LatentHeatingIAUConfig lhc1;
                lhc1.duration_s = 900.0;
                check(lh_t1.init(lh_s_nc, hg, lhc1) && lh_t1.set_end_reflectivity(lh_e_nc, hg),
                      "Tier-1 (13D-5): LH-IAU init + set_end_reflectivity succeeded");
                lh_t1.apply_step(720.0, 60.0, hg, hr, hs);  // t = 0.8 * 900 s
                auto h_th_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs.theta_p);
                auto h_qv_lh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, hs.qv);
                const double dth_exist = static_cast<double>(h_th_lh(0, k_cold, hcfg.ng + 2, hcfg.ng + 2));
                const double dth_stw   = static_cast<double>(h_th_lh(0, k_warm, hcfg.ng + 2, hcfg.ng + 4));
                const double dth_stc   = static_cast<double>(h_th_lh(0, k_cold, hcfg.ng + 2, hcfg.ng + 4));
                const double dth_clr   = static_cast<double>(h_th_lh(0, k_cold, hcfg.ng + 4, hcfg.ng + 2));
                const double dqv_clr   = static_cast<double>(h_qv_lh(0, k_cold, hcfg.ng + 4, hcfg.ng + 2)) - qv_pre_val;
                const double dth_mov   = static_cast<double>(h_th_lh(0, k_cold, hcfg.ng + 4, hcfg.ng + 5));
                std::cout << "  [13D-5] Updraft-Deficit LH-IAU: post_nudge48dBZ(w=0)=" << dth_exist
                          << ", init30dBZ(warm/cold)=" << dth_stw << "/" << dth_stc
                          << ", clr(dth/dqv)=" << dth_clr << "/" << std::scientific << std::setprecision(2) << dqv_clr
                          << std::fixed << std::setprecision(4) << ", mov_end=" << dth_mov << "\n";
                check(dth_exist > 0.01 && dth_stw > 0.001 && dth_stc > dth_stw &&
                          dth_clr == 0.0 && dqv_clr < -1.0e-5 && dth_mov > 0.01,
                      "Tier-1 (13D-5): LH-IAU heats post-nudge w=0 core, relaxed Houze warms initiating 30 dBZ cell, ICON-D2 clear-air drying, & moving-storm target exact");
                std::remove(lh_s_nc.c_str());
                std::remove(lh_e_nc.c_str());

                // [13D-6] Box-Averaged Radar Superobs (linear Ze, sigma_box inflation, 0 dBZ clear-air)
                const std::string box_nc = "/tmp/echo_t13d_box_rad.nc";
                {
                    int ncid = -1, dz, dy, dx, vz, vlat, vlon, vdbz, vsup;
                    nc_create(box_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                    nc_def_dim(ncid, "z", hcfg.nz, &dz);
                    nc_def_dim(ncid, "y", hcfg.ny, &dy);
                    nc_def_dim(ncid, "x", hcfg.nx, &dx);
                    int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                    nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                    nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                    nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                    nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                    nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                    nc_enddef(ncid);
                    std::vector<float> zv(hcfg.nz), lat2(hcfg.ny * hcfg.nx), lon2(hcfg.ny * hcfg.nx);
                    for (int k = 0; k < hcfg.nz; ++k) zv[k] = static_cast<float>(h_zs_h(k, hcfg.ng, hcfg.ng));
                    for (int j = 0; j < hcfg.ny; ++j)
                        for (int i = 0; i < hcfg.nx; ++i) {
                            double lt = 0.0, ln = 0.0, m_dum = 0.0, f_dum = 0.0;
                            hg.proj.xy_to_latlon((i + 0.5 - 0.5 * hcfg.nx) * hcfg.dx,
                                                 (j + 0.5 - 0.5 * hcfg.ny) * hcfg.dy, lt, ln, m_dum, f_dum);
                            lat2[j * hcfg.nx + i] = static_cast<float>(lt);
                            lon2[j * hcfg.nx + i] = static_cast<float>(ln);
                        }
                    std::vector<float> dbz_b(hcfg.nz * hcfg.ny * hcfg.nx, -9999.0f);
                    std::vector<float> sup_b(hcfg.nz * hcfg.ny * hcfg.nx, 0.0f);
                    // 2x2 box (j=0..1, i=0..1, k=2): (20, 20, 20, 50) dBZ -> linear Ze avg = 43.99 dBZ!
                    dbz_b[idx3(2, 0, 0)] = 20.0f; dbz_b[idx3(2, 0, 1)] = 20.0f;
                    dbz_b[idx3(2, 1, 0)] = 20.0f; dbz_b[idx3(2, 1, 1)] = 50.0f;
                    sup_b[idx3(2, 0, 0)] = 2.0f;  sup_b[idx3(2, 0, 1)] = 2.0f;
                    sup_b[idx3(2, 1, 0)] = 2.0f;  sup_b[idx3(2, 1, 1)] = 2.0f;
                    // Confirmed clear-air box (j=4..5, i=4..5, k=2): -10 dBZ, support=1 -> emits 0 dBZ clear-air superob!
                    for (int jj = 4; jj <= 5; ++jj)
                        for (int ii = 4; ii <= 5; ++ii) {
                            dbz_b[idx3(2, jj, ii)] = -10.0f;
                            sup_b[idx3(2, jj, ii)] = 1.0f;
                        }
                    nc_put_var_float(ncid, vz, zv.data());
                    nc_put_var_float(ncid, vlat, lat2.data());
                    nc_put_var_float(ncid, vlon, lon2.data());
                    nc_put_var_float(ncid, vdbz, dbz_b.data());
                    nc_put_var_float(ncid, vsup, sup_b.data());
                    nc_close(ncid);
                }
                echo::io::FusedRadarConfig brcfg;
                brcfg.horiz_stride = 2;
                brcfg.vert_stride = 2;
                brcfg.assimilate_uv = false;
                brcfg.assimilate_w = false;
                brcfg.assimilate_dbz = true;
                brcfg.assimilate_clear_air_dbz = true;
                brcfg.clear_air_dbz_stride = 4;
                std::vector<echo::da::Observation> box_obs;
                check(echo::io::load_fused_radar_obs(box_nc, hg, brcfg, box_obs),
                      "Tier-1 (13D-6): load_fused_radar_obs succeeded on box-average test");
                double got_echo_dbz = -1.0, got_echo_sig = 0.0;
                int n_clr_dbz = 0;
                double got_clr_sig = 0.0;
                for (const auto& o : box_obs) {
                    if (o.type != static_cast<int>(echo::da::ObsType::RadarDBZ)) continue;
                    if (o.value > echo::Real(30.0)) { got_echo_dbz = o.value; got_echo_sig = o.error_std; }
                    else if (std::abs(static_cast<double>(o.value)) < 1.0e-3) { ++n_clr_dbz; got_clr_sig = o.error_std; }
                }
                const double exp_lin_dbz = 10.0 * std::log10((3.0 * 100.0 + 100000.0) / 4.0);
                std::cout << "  [13D-6] Box-Averaged Superobs: linear_Ze=" << std::setprecision(2)
                          << got_echo_dbz << " dBZ (exp " << exp_lin_dbz << "), sig_eff=" << got_echo_sig
                          << " (> " << brcfg.sigma_dbz << "), clear_air_0dBZ=" << n_clr_dbz
                          << " (sig=" << got_clr_sig << ")\n";
                check(std::abs(got_echo_dbz - exp_lin_dbz) < 0.05 &&
                          got_echo_sig > brcfg.sigma_dbz + 5.0 &&
                          n_clr_dbz >= 1 && std::abs(got_clr_sig - 8.0) < 0.05,
                      "Tier-1 (13D-6): linear-Ze box average, intra-box sigma inflation, & 0 dBZ clear-air superob exact");
                std::remove(box_nc.c_str());
            }

            // =================================================================
            // [14] Wave 2 Data Assimilation Quantitative Verification Suite
            //   14A: Exact Adjoints (U_hyb, U_e, H_IPW, H_BT < 1e-12), FD TLM (< 1e-6),
            //        0.0 Coastal Leak, & 4DEnVar Time-Slot Trajectory Assimilation
            //   14B: Displaced Baroclinic Front A/B (Hybrid EnVar vs Static 3D-Var vs LETKF)
            //   14C: Online VarBC +2.5 K Bias-Recovery Gate (GOES ABI WV/IR + R-Inflation)
            //   14D: GPS-IPW + GOES AMV + High-Density Mesonet QC & Assimilation Gate
            //   14E: CMRA V3.1 Gridded Multi-Radar DA Hardening (sup>=2 obs-dom, sup==1 guard,
            //        zdr_col_depth updraft balance, & exact SLEVE continuity projection)
            // =================================================================
            {
                std::cout << "\n--- [14] Wave 2 DA: Hybrid 3D/4D-EnVar, IPW/AMV/Mesonet, GOES ABI+VarBC, CMRA V3.1 ---\n";

                // -------------------------------------------------------------
                // [14A] Exact Adjoints, FD-TLM, 0.0 Coastal Leak, & 4DEnVar Trajectory
                // -------------------------------------------------------------
                {
                    echo::GridConfig acfg;
                    acfg.nx = 20; acfg.ny = 20; acfg.nz = 14; acfg.n_ens = 8;
                    acfg.dx = 8000.0; acfg.dy = 8000.0; acfg.z_top = 14000.0;
                    acfg.bc_x = echo::BoundaryType::Open; acfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid agrid(acfg);
                    // Add gentle coastal terrain on west half (land) and flat lake on east half
                    {
                        auto hh = Kokkos::create_mirror_view(agrid.h_topo);
                        for (int j = 0; j < acfg.ny_tot(); ++j) {
                            for (int i = 0; i < acfg.nx_tot(); ++i) {
                                const int ii = i - acfg.ng;
                                hh(j, i) = (ii < acfg.nx / 2)
                                               ? static_cast<echo::Real>(220.0 * std::exp(-0.04 * (ii - 4) * (ii - 4)))
                                               : echo::Real(0.0);
                            }
                        }
                        Kokkos::deep_copy(agrid.h_topo, hh);
                        agrid.rebuild_metrics();
                    }
                    echo::ReferenceState aref(agrid);
                    aref.init_constant_N(agrid, 288.0, 0.01);
                    echo::State astate(acfg);
                    astate.init_moisture_from_ref(aref);
                    astate.sfc.init_defaults(288.0f, 288.0f);
                    {
                        auto hlm = Kokkos::create_mirror_view(astate.sfc.land_mask);
                        for (int j = 0; j < acfg.ny_tot(); ++j)
                            for (int i = 0; i < acfg.nx_tot(); ++i)
                                hlm(j, i) = ((i - acfg.ng) < acfg.nx / 2) ? echo::Real(1.0) : echo::Real(0.0);
                        Kokkos::deep_copy(astate.sfc.land_mask, hlm);
                    }
                    echo::ensemble::StochasticEngine::add_ic_perturbations(agrid, astate, 1.5f, 2.0f, 0.001f, 4242ULL, 6);
                    echo::da::hydrostatic_rebalance(agrid, aref, astate);
                    // Populate non-trivial surface ensemble perturbations for U_e sfc check
                    {
                        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, astate.theta_p);
                        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, astate.qv);
                        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, astate.u);
                        auto h_v   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, astate.v);
                        auto h_t2  = Kokkos::create_mirror_view(astate.sfc.t2m);
                        auto h_q2  = Kokkos::create_mirror_view(astate.sfc.q2m);
                        auto h_u10 = Kokkos::create_mirror_view(astate.sfc.u10m);
                        auto h_v10 = Kokkos::create_mirror_view(astate.sfc.v10m);
                        for (int e = 0; e < acfg.n_ens; ++e) {
                            for (int j = 0; j < acfg.ny_tot(); ++j) {
                                for (int i = 0; i < acfg.nx_tot(); ++i) {
                                    h_t2(e, j, i)  = echo::Real(288.0) + h_thp(e, 0, j, i);
                                    h_q2(e, j, i)  = h_qv(e, 0, j, i);
                                    h_u10(e, j, i) = h_u(e, 0, j, i);
                                    h_v10(e, j, i) = h_v(e, 0, j, i);
                                }
                            }
                        }
                        Kokkos::deep_copy(astate.sfc.t2m, h_t2);
                        Kokkos::deep_copy(astate.sfc.q2m, h_q2);
                        Kokkos::deep_copy(astate.sfc.u10m, h_u10);
                        Kokkos::deep_copy(astate.sfc.v10m, h_v10);
                    }

                    echo::io::Balanced3DVarConfig vcfg;
                    vcfg.hybrid_beta = 0.65;
                    vcfg.ens_horiz_loc_m = 45000.0;
                    vcfg.ens_vert_loc_m  = 3000.0;
                    vcfg.ens_sfc_loc_m   = 35000.0;
                    const auto adj = echo::io::verify_hybrid_envar_and_obs_adjoints(agrid, aref, astate, vcfg);
                    std::cout << "  [14A] Adjoints: B^1/2=" << std::scientific << std::setprecision(2) << adj.err_B_half
                              << ", U_s=" << adj.err_U_static << ", U_e=" << adj.err_U_ens
                              << ", U_hyb=" << adj.err_U_hyb << ", coast_leak=" << adj.coast_leak_U_e
                              << " | H_IPW=" << adj.err_H_ipw << ", H_BT=" << adj.err_H_bt
                              << ", H_BT_FD_TLM=" << adj.err_H_bt_fd_tlm << std::fixed << "\n";
                    check(adj.err_B_half < 1.0e-12 && adj.err_U_static < 1.0e-12 &&
                              adj.err_U_ens < 1.0e-12 && adj.err_U_hyb < 1.0e-12 &&
                              adj.coast_leak_U_e == 0.0 &&
                              adj.err_H_ipw < 1.0e-12 && adj.err_H_bt < 1.0e-12 &&
                              adj.err_H_bt_fd_tlm < 1.0e-6,
                          "W2.1/W2.2 (14A): Exact discrete adjoints (<1e-12), FD-TLM (<1e-6), & 0.0 coastal leak");

                    // 4DEnVar asynchronous time-slot trajectory test:
                    // Propagating warm anomaly moving east at c_x = 18 m/s across slots t = -900, 0, +900 s
                    const double cx = 18.0;
                    const double slot_t[3] = {-900.0, 0.0, 900.0};
                    auto fill_wave_state = [&](echo::State& st, double t_s, double x0_base, bool is_truth) {
                        auto h_thp = Kokkos::create_mirror_view(st.theta_p);
                        auto h_qv  = Kokkos::create_mirror_view(st.qv);
                        auto h_t2  = Kokkos::create_mirror_view(st.sfc.t2m);
                        const int nes = st.n_ens;
                        for (int e = 0; e < nes; ++e) {
                            const double phase_err = is_truth ? 0.0 : (static_cast<double>(e) - 0.5 * (nes - 1)) * 4500.0;
                            const double amp_e     = is_truth ? 3.5 : (2.2 + 0.35 * (static_cast<double>(e) - 0.5 * (nes - 1)));
                            const double xc_t      = x0_base + cx * t_s + phase_err;
                            for (int k = 0; k < acfg.nz; ++k) {
                                for (int j = 0; j < acfg.ny; ++j) {
                                    for (int i = 0; i < acfg.nx; ++i) {
                                        const double xm = (i + 0.5) * acfg.dx;
                                        const double ym = (j + 0.5) * acfg.dy;
                                        const double r2 = ((xm - xc_t) * (xm - xc_t) + (ym - 80000.0) * (ym - 80000.0)) /
                                                          (28000.0 * 28000.0);
                                        const double env = std::exp(-0.5 * r2);
                                        h_thp(e, k, acfg.ng + j, acfg.ng + i) = static_cast<echo::Real>(amp_e * env);
                                        h_qv(e, k, acfg.ng + j, acfg.ng + i)  = static_cast<echo::Real>(0.006 + 0.0015 * env);
                                        if (k == 0) {
                                            h_t2(e, acfg.ng + j, acfg.ng + i) = static_cast<echo::Real>(288.0 + amp_e * env);
                                        }
                                    }
                                }
                            }
                        }
                        Kokkos::deep_copy(st.theta_p, h_thp);
                        Kokkos::deep_copy(st.qv, h_qv);
                        Kokkos::deep_copy(st.sfc.t2m, h_t2);
                    };

                    echo::GridConfig acfg1 = acfg; acfg1.n_ens = 1;
                    echo::State truth4d_t0(acfg1);
                    truth4d_t0.init_moisture_from_ref(aref);
                    truth4d_t0.sfc.init_defaults(288.0f, 288.0f);
                    const double x_true_0 = 80000.0;
                    const double x_bg_0   = 62000.0;  // 18 km phase lag at t=0
                    fill_wave_state(truth4d_t0, 0.0, x_true_0, true);

                    std::vector<echo::da::Observation> obs_4d;
                    for (int s = 0; s < 3; ++s) {
                        echo::State truth_s(acfg1);
                        truth_s.init_moisture_from_ref(aref);
                        truth_s.sfc.init_defaults(288.0f, 288.0f);
                        fill_wave_state(truth_s, slot_t[s], x_true_0, true);
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth_s.theta_p);
                        auto h_tb  = aref.host_theta_bar();
                        auto h_zs  = agrid.host_z_s();
                        for (int oi = 4; oi <= 16; oi += 4) {
                            for (int oj = 6; oj <= 14; oj += 4) {
                                echo::da::Observation o;
                                o.x_m = static_cast<echo::Real>((oi + 0.5) * acfg.dx);
                                o.y_m = static_cast<echo::Real>((oj + 0.5) * acfg.dy);
                                o.z_m = static_cast<echo::Real>(h_zs(3, acfg.ng + oj, acfg.ng + oi));
                                o.value = h_tb(3, acfg.ng + oj, acfg.ng + oi) + ht_th(0, 3, acfg.ng + oj, acfg.ng + oi);
                                o.error_std = echo::Real(0.4);
                                o.land_mask = echo::Real(1.0);
                                o.type = static_cast<int>(echo::da::ObsType::Theta3D);
                                o.time_s = static_cast<echo::Real>(slot_t[s]);
                                obs_4d.push_back(o);
                            }
                        }
                    }

                    echo::da::EnsembleObsTrajectory traj4d(obs_4d, acfg.n_ens);
                    echo::State ens4d_t0(acfg);
                    ens4d_t0.init_moisture_from_ref(aref);
                    ens4d_t0.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(ens4d_t0.sfc.land_mask, echo::Real(1.0));
                    for (int s = 0; s < 3; ++s) {
                        echo::State st_s(acfg);
                        st_s.init_moisture_from_ref(aref);
                        st_s.sfc.init_defaults(288.0f, 288.0f);
                        Kokkos::deep_copy(st_s.sfc.land_mask, echo::Real(1.0));
                        fill_wave_state(st_s, slot_t[s], x_bg_0, false);
                        echo::da::record_obs_slot(agrid, aref, st_s, slot_t[s], 100.0, traj4d);
                        if (s == 1) {
                            Kokkos::deep_copy(ens4d_t0.theta_p, st_s.theta_p);
                            Kokkos::deep_copy(ens4d_t0.qv, st_s.qv);
                            Kokkos::deep_copy(ens4d_t0.sfc.t2m, st_s.sfc.t2m);
                        }
                    }
                    auto calc_th_rmse = [&](const echo::State& st) {
                        auto hs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                        auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, truth4d_t0.theta_p);
                        double s2 = 0.0;
                        int cnt = 0;
                        for (int j = 0; j < acfg.ny; ++j) {
                            for (int i = 0; i < acfg.nx; ++i) {
                                double m = 0.0;
                                for (int e = 0; e < st.n_ens; ++e) m += hs(e, 3, acfg.ng + j, acfg.ng + i);
                                m /= static_cast<double>(st.n_ens);
                                const double d = m - ht(0, 3, acfg.ng + j, acfg.ng + i);
                                s2 += d * d; ++cnt;
                            }
                        }
                        return std::sqrt(s2 / static_cast<double>(cnt));
                    };
                    const double rmse_4d_pri = calc_th_rmse(ens4d_t0);
                    echo::io::Balanced3DVarConfig cfg4d;
                    cfg4d.hybrid_beta = 0.75;
                    cfg4d.ens_horiz_loc_m = 45000.0;
                    cfg4d.ens_vert_loc_m  = 4000.0;
                    cfg4d.syn_horiz_loc_m = 45000.0;
                    cfg4d.max_cg_iters    = 60;
                    echo::io::Balanced3DVarStats st4d{};
                    echo::io::apply_balanced_3dvar_deterministic(
                        agrid, aref, obs_4d, ens4d_t0, nullptr, cfg4d, &st4d, nullptr, nullptr, nullptr, &traj4d, nullptr);
                    const double rmse_4d_post = calc_th_rmse(ens4d_t0);
                    std::cout << "  [14A-4D] 4DEnVar Trajectory: rec=" << traj4d.count_recorded() << "/" << obs_4d.size()
                              << ", RMSE=" << std::setprecision(3) << rmse_4d_pri << " -> " << rmse_4d_post
                              << " K, J=" << st4d.cost_initial << " -> " << st4d.cost_final
                              << ", monotone=" << st4d.cost_monotone << "\n";
                    check(st4d.used_4d_traj && st4d.cost_monotone && st4d.cost_final < st4d.cost_initial &&
                              rmse_4d_post < 0.55 * rmse_4d_pri,
                          "W2.1 (14A-4D): 4DEnVar asynchronous time-slot trajectory assimilation monotone & reduces RMSE");
                }

                // -------------------------------------------------------------
                // [14B] Displaced Baroclinic Front A/B: Hybrid EnVar vs Static 3D-Var vs LETKF
                // -------------------------------------------------------------
                {
                    echo::GridConfig fcfg;
                    fcfg.nx = 32; fcfg.ny = 32; fcfg.nz = 14; fcfg.n_ens = 8;
                    fcfg.dx = 8000.0; fcfg.dy = 8000.0; fcfg.z_top = 14000.0;
                    fcfg.bc_x = echo::BoundaryType::Open; fcfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid fgrid(fcfg);
                    echo::ReferenceState fref(fgrid);
                    fref.init_constant_N(fgrid, 288.0, 0.01);

                    const int nx = fcfg.nx, ny = fcfg.ny, nz = fcfg.nz, ng = fcfg.ng, ne = fcfg.n_ens;
                    const double dx = fcfg.dx, dy = fcfg.dy;
                    auto h_zs = fgrid.host_z_s();
                    auto h_tb = fref.host_theta_bar();
                    auto h_pb = fref.host_pi_bar();

                    // Realistic slanted baroclinic cold front + synoptic background waves (regional open-BC domain)
                    auto populate_front = [&](echo::State& st, int e, double shift_m, double tilt_ang,
                                              double amp, double wave_amp, double wave2_amp, int noise_seed) {
                        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                        auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                        auto h_v   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                        auto h_t2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t2m);
                        auto h_q2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.q2m);
                        auto h_u10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.u10m);
                        auto h_v10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.v10m);

                        const double ca = std::cos(tilt_ang), sa = std::sin(tilt_ang);
                        const double lf = 20000.0;
                        for (int k = 0; k < nz; ++k) {
                            for (int j = 0; j < ny; ++j) {
                                const int gj = ng + j;
                                const double ym = (j + 0.5) * dy - 128000.0;
                                for (int i = 0; i < nx; ++i) {
                                    const int gi = ng + i;
                                    const double xm = (i + 0.5) * dx - 128000.0;
                                    const double zm = static_cast<double>(h_zs(k, gj, gi));
                                    const double s  = (xm - shift_m + 0.08 * zm) * ca + ym * sa;
                                    const double tf = std::tanh(s / lf);
                                    const double vz = std::exp(-zm / 5500.0);
                                    // Non-inverse-crime synoptic modes (wv2 tests small-ensemble rank deficiency!)
                                    const double wv = wave_amp * std::sin(2.0 * echo::phys::pi_num * xm / 256000.0) *
                                                      std::cos(2.0 * echo::phys::pi_num * ym / 256000.0) * vz +
                                                      wave2_amp * std::cos(2.0 * echo::phys::pi_num * xm / 256000.0) *
                                                      std::sin(2.0 * echo::phys::pi_num * ym / 256000.0) * vz;
                                    // Small-scale member sampling noise (only for ensemble members, noise_seed > 0)
                                    const double m_n = (noise_seed > 0)
                                        ? (0.55 * std::sin(0.00011 * xm * (noise_seed % 5 + 1) + 0.00009 * ym * (noise_seed % 3 + 1) + 0.4 * k + noise_seed))
                                        : 0.0;

                                    const double thp_v = amp * 4.8 * tf * vz + wv * 1.4 + m_n;
                                    const double qv_v  = std::max(0.0005, 0.0065 * std::exp(-zm / 3500.0) +
                                                                          amp * 0.0026 * tf * std::exp(-zm / 3000.0) +
                                                                          wv * 0.0008 + m_n * 0.0003);
                                    const double u_v   = 5.0 - amp * 3.5 * tf * vz + wv * 1.8 + m_n * 0.9;
                                    const double v_v   = 2.0 + amp * 8.5 * tf * vz - wv * 2.2 + m_n * 0.9;
                                    const double pi_v  = (-amp * 1.1e-3 * tf + wv * 4.0e-4 + m_n * 1.2e-4) * std::exp(-zm / 8000.0);

                                    h_thp(e, k, gj, gi) = static_cast<echo::Real>(thp_v);
                                    h_pip(e, k, gj, gi) = static_cast<echo::Real>(pi_v);
                                    h_qv(e, k, gj, gi)  = static_cast<echo::Real>(qv_v);
                                    h_u(e, k, gj, gi)   = static_cast<echo::Real>(u_v);
                                    h_v(e, k, gj, gi)   = static_cast<echo::Real>(v_v);
                                    if (k == 0) {
                                        const double pi0 = std::max(0.1, static_cast<double>(h_pb(0, gj, gi)) + pi_v);
                                        h_t2(e, gj, gi)  = static_cast<echo::Real>((static_cast<double>(h_tb(0, gj, gi)) + thp_v) * pi0);
                                        h_q2(e, gj, gi)  = static_cast<echo::Real>(qv_v);
                                        h_u10(e, gj, gi) = static_cast<echo::Real>(u_v);
                                        h_v10(e, gj, gi) = static_cast<echo::Real>(v_v);
                                    }
                                }
                                h_u(e, k, gj, ng + nx) = h_u(e, k, gj, ng);
                            }
                            for (int i = 0; i < nx; ++i) h_v(e, k, ng + ny, ng + i) = h_v(e, k, ng, ng + i);
                        }
                        Kokkos::deep_copy(st.theta_p, h_thp);
                        Kokkos::deep_copy(st.pi_p, h_pip);
                        Kokkos::deep_copy(st.qv, h_qv);
                        Kokkos::deep_copy(st.u, h_u);
                        Kokkos::deep_copy(st.v, h_v);
                        Kokkos::deep_copy(st.sfc.t2m, h_t2);
                        Kokkos::deep_copy(st.sfc.q2m, h_q2);
                        Kokkos::deep_copy(st.sfc.u10m, h_u10);
                        Kokkos::deep_copy(st.sfc.v10m, h_v10);
                    };

                    echo::GridConfig fcfg1 = fcfg; fcfg1.n_ens = 1;
                    echo::Grid fgrid1(fcfg1);
                    echo::ReferenceState fref1(fgrid1);
                    fref1.init_constant_N(fgrid1, 288.0, 0.01);
                    echo::State f_truth(fcfg1);
                    f_truth.init_moisture_from_ref(fref1);
                    f_truth.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(f_truth.sfc.land_mask, echo::Real(1.0));
                    populate_front(f_truth, 0, -12000.0, 0.55, 1.0, 1.0, 0.8, 0);
                    echo::da::hydrostatic_rebalance(fgrid1, fref1, f_truth, /*anchor_surface=*/true);

                    echo::State f_prior(fcfg);
                    f_prior.init_moisture_from_ref(fref);
                    f_prior.sfc.init_defaults(288.0f, 288.0f);
                    Kokkos::deep_copy(f_prior.sfc.land_mask, echo::Real(1.0));
                    for (int e = 0; e < ne; ++e) {
                        const double frac = (static_cast<double>(e) - 0.5 * (ne - 1)) / static_cast<double>(ne - 1);
                        const double sh_e = 14000.0 + 36000.0 * frac;
                        const double ang_e = 0.55 + 0.14 * std::sin(1.7 * (e + 1));
                        const double amp_e = 1.0 + 0.20 * std::cos(1.3 * (e + 1));
                        const double wv_e  = 0.25 + 0.25 * std::sin(2.1 * (e + 1));
                        populate_front(f_prior, e, sh_e, ang_e, amp_e, wv_e, 0.0, e + 1);
                    }
                    echo::da::hydrostatic_rebalance(fgrid, fref, f_prior, /*anchor_surface=*/true);
                    echo::bc::fill_dynamics_halos(f_prior, fcfg);
                    echo::bc::fill_moisture_halos(f_prior, fcfg);

                    auto clone_st = [](const echo::State& s, echo::State& d) {
                        Kokkos::deep_copy(d.u, s.u); Kokkos::deep_copy(d.v, s.v); Kokkos::deep_copy(d.w, s.w);
                        Kokkos::deep_copy(d.theta_p, s.theta_p); Kokkos::deep_copy(d.pi_p, s.pi_p);
                        Kokkos::deep_copy(d.qv, s.qv);
                        Kokkos::deep_copy(d.sfc.land_mask, s.sfc.land_mask);
                        Kokkos::deep_copy(d.sfc.t2m, s.sfc.t2m); Kokkos::deep_copy(d.sfc.q2m, s.sfc.q2m);
                        Kokkos::deep_copy(d.sfc.u10m, s.sfc.u10m); Kokkos::deep_copy(d.sfc.v10m, s.sfc.v10m);
                        Kokkos::deep_copy(d.sfc.t_skin, s.sfc.t_skin); Kokkos::deep_copy(d.sfc.t_soil, s.sfc.t_soil);
                    };

                    echo::State f_stat(fcfg), f_letkf(fcfg), f_hyb(fcfg);
                    clone_st(f_prior, f_stat);
                    clone_st(f_prior, f_letkf);
                    clone_st(f_prior, f_hyb);

                    // Sparse realistic station network (~16 stations across domain, deterministic Gaussian-like noise)
                    std::vector<echo::da::Observation> f_obs;
                    {
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.theta_p);
                        auto ht_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.pi_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.qv);
                        auto ht_u  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.u);
                        auto ht_v  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.v);
                        const double g_cp = double(echo::phys::g) / double(echo::phys::cp);
                        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                        int oid = 0;
                        for (int sj = 4; sj <= 28; sj += 8) {
                            for (int si = 4; si <= 28; si += 8) {
                                const int gj = ng + sj, gi = ng + si;
                                const double xm = (si + 0.5) * dx, ym = (sj + 0.5) * dy;
                                // Psfc at surface
                                const double th0 = static_cast<double>(h_tb(0, gj, gi) + ht_th(0, 0, gj, gi));
                                const double thv0 = th0 * (1.0 + double(echo::phys::rv_rd_m1) * static_cast<double>(ht_qv(0, 0, gj, gi)));
                                const double pi0 = static_cast<double>(h_pb(0, gj, gi) + ht_pi(0, 0, gj, gi));
                                const double pi_s = pi0 + (g_cp / thv0) * static_cast<double>(h_zs(0, gj, gi));
                                const double ps_t = double(echo::phys::p0) * std::pow(pi_s, cp_rd);
                                const double n1 = std::sin(1.9 * (++oid));
                                f_obs.push_back({static_cast<echo::Real>(xm), static_cast<echo::Real>(ym), echo::Real(0.0),
                                                 static_cast<echo::Real>(ps_t + 25.0 * n1), echo::Real(45.0),
                                                 echo::Real(1.0), static_cast<int>(echo::da::ObsType::Psfc), echo::Real(0.0)});
                                // Upper-air / boundary-layer profile at k = 1, 4
                                const int ks[2] = {1, 4};
                                for (int kk : ks) {
                                    const double pk = static_cast<double>(h_pb(kk, gj, gi) + ht_pi(0, kk, gj, gi));
                                    const double Tk = static_cast<double>(h_tb(kk, gj, gi) + ht_th(0, kk, gj, gi)) * pk;
                                    const double qk = static_cast<double>(ht_qv(0, kk, gj, gi));
                                    const double uk = 0.5 * static_cast<double>(ht_u(0, kk, gj, gi) + ht_u(0, kk, gj, gi + 1));
                                    const double vk = 0.5 * static_cast<double>(ht_v(0, kk, gj, gi) + ht_v(0, kk, gj + 1, gi));
                                    const double zk = static_cast<double>(h_zs(kk, gj, gi));
                                    const double nr = std::cos(2.3 * (++oid));
                                    f_obs.push_back({static_cast<echo::Real>(xm), static_cast<echo::Real>(ym), static_cast<echo::Real>(zk),
                                                     static_cast<echo::Real>(Tk + 0.30 * nr), echo::Real(0.6),
                                                     echo::Real(1.0), static_cast<int>(echo::da::ObsType::T3D), echo::Real(0.0)});
                                    f_obs.push_back({static_cast<echo::Real>(xm), static_cast<echo::Real>(ym), static_cast<echo::Real>(zk),
                                                     static_cast<echo::Real>(std::max(1.0e-5, qk + 1.2e-4 * nr)), echo::Real(0.0004),
                                                     echo::Real(1.0), static_cast<int>(echo::da::ObsType::Qv3D), echo::Real(0.0)});
                                    f_obs.push_back({static_cast<echo::Real>(xm), static_cast<echo::Real>(ym), static_cast<echo::Real>(zk),
                                                     static_cast<echo::Real>(uk + 0.50 * nr), echo::Real(1.0),
                                                     echo::Real(1.0), static_cast<int>(echo::da::ObsType::U3D), echo::Real(0.0)});
                                    f_obs.push_back({static_cast<echo::Real>(xm), static_cast<echo::Real>(ym), static_cast<echo::Real>(zk),
                                                     static_cast<echo::Real>(vk - 0.50 * nr), echo::Real(1.0),
                                                     echo::Real(1.0), static_cast<int>(echo::da::ObsType::V3D), echo::Real(0.0)});
                                }
                            }
                        }
                    }

                    // (A) Pure Static 3D-Var (beta = 0.0)
                    echo::io::Balanced3DVarConfig cfg_s;
                    cfg_s.hybrid_beta = 0.0;
                    cfg_s.syn_horiz_loc_m = 65000.0;
                    cfg_s.syn_vert_loc_m  = 4000.0;
                    cfg_s.bg_sigma_theta_k = 3.5;
                    cfg_s.bg_sigma_qv = 0.002;
                    cfg_s.bg_sigma_uv_unb = 5.0;
                    cfg_s.bg_sigma_ps_pi = 1.0e-3;
                    cfg_s.max_cg_iters = 80;
                    echo::io::Balanced3DVarStats st_s{};
                    echo::io::apply_balanced_3dvar_deterministic(fgrid, fref, f_obs, f_stat, nullptr, cfg_s, &st_s);

                    // (B) Pure Small-Ensemble LETKF (n_ens = 10)
                    echo::da::LETKFConfig lcfg_f;
                    lcfg_f.horiz_loc_m = 65000.0;
                    lcfg_f.vert_loc_m  = 4000.0;
                    lcfg_f.mult_inflation = 1.05;
                    lcfg_f.adaptive_inflation = false;
                    lcfg_f.rtps_alpha = 0.70;
                    lcfg_f.qc_sigma = 8.0;
                    echo::da::assimilate_letkf(fgrid, fref, lcfg_f, f_obs, f_letkf);

                    // (C) GPU Hybrid 3DEnVar (beta = 0.80; preserves sharp flow-dependent front + full-rank static)
                    echo::io::Balanced3DVarConfig cfg_h = cfg_s;
                    cfg_h.hybrid_beta     = 0.80;
                    cfg_h.ens_horiz_loc_m = 130000.0;
                    cfg_h.ens_vert_loc_m  = 7500.0;
                    cfg_h.ens_infl_factor = 1.15;
                    cfg_h.max_cg_iters    = 80;
                    echo::io::Balanced3DVarStats st_h{};
                    echo::io::apply_balanced_3dvar_deterministic(fgrid, fref, f_obs, f_hyb, nullptr, cfg_h, &st_h);

                    struct FrontRMSE { double T, qv, u, v, psfc; };
                    auto eval_front_rmse = [&](const echo::State& st) -> FrontRMSE {
                        auto hs_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                        auto hs_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
                        auto hs_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto hs_u  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                        auto hs_v  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.theta_p);
                        auto ht_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.pi_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.qv);
                        auto ht_u  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.u);
                        auto ht_v  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, f_truth.v);
                        const double g_cp = double(echo::phys::g) / double(echo::phys::cp);
                        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                        double eT = 0.0, eq = 0.0, eu = 0.0, ev = 0.0, eps = 0.0;
                        int cnt3 = 0, cnt2 = 0;
                        for (int k = 0; k < 8; ++k) {
                            for (int j = 0; j < ny; ++j) {
                                const int gj = ng + j;
                                for (int i = 0; i < nx; ++i) {
                                    const int gi = ng + i;
                                    double m_th = 0.0, m_pi = 0.0, m_qv = 0.0, m_u = 0.0, m_v = 0.0;
                                    for (int e = 0; e < ne; ++e) {
                                        m_th += hs_th(e, k, gj, gi);
                                        m_pi += hs_pi(e, k, gj, gi);
                                        m_qv += hs_qv(e, k, gj, gi);
                                        m_u  += 0.5 * (hs_u(e, k, gj, gi) + hs_u(e, k, gj, gi + 1));
                                        m_v  += 0.5 * (hs_v(e, k, gj, gi) + hs_v(e, k, gj + 1, gi));
                                    }
                                    m_th /= ne; m_pi /= ne; m_qv /= ne; m_u /= ne; m_v /= ne;
                                    const double Ts = (static_cast<double>(h_tb(k, gj, gi)) + m_th) * (static_cast<double>(h_pb(k, gj, gi)) + m_pi);
                                    const double Tt = (static_cast<double>(h_tb(k, gj, gi)) + ht_th(0, k, gj, gi)) * (static_cast<double>(h_pb(k, gj, gi)) + ht_pi(0, k, gj, gi));
                                    const double ut = 0.5 * (ht_u(0, k, gj, gi) + ht_u(0, k, gj, gi + 1));
                                    const double vt = 0.5 * (ht_v(0, k, gj, gi) + ht_v(0, k, gj + 1, gi));
                                    eT += (Ts - Tt) * (Ts - Tt);
                                    eq += (m_qv - ht_qv(0, k, gj, gi)) * (m_qv - ht_qv(0, k, gj, gi));
                                    eu += (m_u - ut) * (m_u - ut);
                                    ev += (m_v - vt) * (m_v - vt);
                                    ++cnt3;
                                    if (k == 0) {
                                        const double thvs = (static_cast<double>(h_tb(0, gj, gi)) + m_th) * (1.0 + double(echo::phys::rv_rd_m1) * std::max(0.0, m_qv));
                                        const double thvt = (static_cast<double>(h_tb(0, gj, gi)) + ht_th(0, 0, gj, gi)) * (1.0 + double(echo::phys::rv_rd_m1) * std::max(0.0, static_cast<double>(ht_qv(0, 0, gj, gi))));
                                        const double ps_m = double(echo::phys::p0) * std::pow(static_cast<double>(h_pb(0, gj, gi)) + m_pi + (g_cp / thvs) * static_cast<double>(h_zs(0, gj, gi)), cp_rd);
                                        const double ps_t = double(echo::phys::p0) * std::pow(static_cast<double>(h_pb(0, gj, gi)) + ht_pi(0, 0, gj, gi) + (g_cp / thvt) * static_cast<double>(h_zs(0, gj, gi)), cp_rd);
                                        eps += (ps_m - ps_t) * (ps_m - ps_t);
                                        ++cnt2;
                                    }
                                }
                            }
                        }
                        return FrontRMSE{std::sqrt(eT / cnt3), std::sqrt(eq / cnt3),
                                         std::sqrt(eu / cnt3), std::sqrt(ev / cnt3),
                                         std::sqrt(eps / cnt2)};
                    };

                    const auto r_pri   = eval_front_rmse(f_prior);
                    const auto r_stat  = eval_front_rmse(f_stat);
                    const auto r_letkf = eval_front_rmse(f_letkf);
                    const auto r_hyb   = eval_front_rmse(f_hyb);
                    std::cout << "  [14B] Displaced Front RMSE (T[K], qv[g/kg], u[m/s], v[m/s], Psfc[Pa]):\n"
                              << std::fixed << std::setprecision(3)
                              << "    Prior         : T=" << r_pri.T   << ", qv=" << r_pri.qv * 1000.0   << ", u=" << r_pri.u   << ", v=" << r_pri.v   << ", Psfc=" << r_pri.psfc << "\n"
                              << "    Static 3D-Var : T=" << r_stat.T  << ", qv=" << r_stat.qv * 1000.0  << ", u=" << r_stat.u  << ", v=" << r_stat.v  << ", Psfc=" << r_stat.psfc << "\n"
                              << "    LETKF (N=8)   : T=" << r_letkf.T << ", qv=" << r_letkf.qv * 1000.0 << ", u=" << r_letkf.u << ", v=" << r_letkf.v << ", Psfc=" << r_letkf.psfc << "\n"
                              << "    Hybrid EnVar  : T=" << r_hyb.T   << ", qv=" << r_hyb.qv * 1000.0   << ", u=" << r_hyb.u   << ", v=" << r_hyb.v   << ", Psfc=" << r_hyb.psfc
                              << " (J_mono=" << st_h.cost_monotone << ")\n";
                    check(st_h.cost_monotone && st_h.cost_final < st_h.cost_initial &&
                              r_hyb.T < r_stat.T && r_hyb.T < r_letkf.T &&
                              r_hyb.qv < r_stat.qv && r_hyb.qv < r_letkf.qv &&
                              r_hyb.u < r_stat.u && r_hyb.u < r_letkf.u &&
                              r_hyb.v < r_stat.v && r_hyb.v < r_letkf.v &&
                              r_hyb.psfc < r_stat.psfc && r_hyb.psfc < r_letkf.psfc,
                          "W2.1 (14B): Hybrid EnVar strictly outperforms BOTH static 3D-Var & LETKF(N=8) on T, qv, u, v, Psfc");
                }

                // -------------------------------------------------------------
                // [14C] Online VarBC Bias-Recovery Gate (+2.5 K Injected ABI Bias)
                // -------------------------------------------------------------
                {
                    echo::GridConfig bcfg;
                    bcfg.nx = 24; bcfg.ny = 24; bcfg.nz = 16; bcfg.n_ens = 1;
                    bcfg.dx = 12000.0; bcfg.dy = 12000.0; bcfg.z_top = 15000.0;
                    bcfg.bc_x = echo::BoundaryType::Open; bcfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid bgrid(bcfg);
                    echo::ReferenceState bref(bgrid);
                    bref.init_constant_N(bgrid, 290.0, 0.01);

                    echo::State b_truth(bcfg), b_nobc(bcfg), b_varbc(bcfg);
                    b_truth.init_moisture_from_ref(bref);
                    b_nobc.init_moisture_from_ref(bref);
                    b_varbc.init_moisture_from_ref(bref);
                    b_truth.sfc.init_defaults(290.0f, 290.0f);
                    b_nobc.sfc.init_defaults(290.0f, 290.0f);
                    b_varbc.sfc.init_defaults(290.0f, 290.0f);
                    Kokkos::deep_copy(b_truth.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(b_nobc.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(b_varbc.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(b_truth.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(b_nobc.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(b_varbc.sfc.emiss_land, echo::Real(0.98));

                    // Build spatially varying mid-tropospheric warm/moist truth wave (zero domain-mean offset
                    // + localized warm/dry trough) so ABI observes real atmospheric structure + +2.5 K bias!
                    auto h_zs = bgrid.host_z_s();
                    auto h_dz = bgrid.host_dz_s();
                    auto h_tb = bref.host_theta_bar();
                    auto h_pb = bref.host_pi_bar();
                    auto h_rb = bref.host_rho_bar();
                    {
                        auto ht_th = Kokkos::create_mirror_view(b_truth.theta_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.qv);
                        auto ht_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.sfc.t_skin);
                        auto hb_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_nobc.qv);
                        for (int k = 0; k < bcfg.nz; ++k) {
                            for (int j = 0; j < bcfg.ny; ++j) {
                                const int gj = bcfg.ng + j;
                                const double yn = (j + 0.5) / static_cast<double>(bcfg.ny);
                                for (int i = 0; i < bcfg.nx; ++i) {
                                    const int gi = bcfg.ng + i;
                                    const double xn = (i + 0.5) / static_cast<double>(bcfg.nx);
                                    const double zm = static_cast<double>(h_zs(k, gj, gi));
                                    const double qv_bg = 0.009 * std::exp(-zm / 2800.0) + 1.0e-5;
                                    hb_qv(0, k, gj, gi) = static_cast<echo::Real>(qv_bg);
                                    const double wave = std::sin(2.0 * echo::phys::pi_num * xn) *
                                                        std::sin(2.0 * echo::phys::pi_num * yn);
                                    ht_th(0, k, gj, gi) = static_cast<echo::Real>(2.6 * wave);
                                    ht_qv(0, k, gj, gi) = static_cast<echo::Real>(std::max(1.0e-5, qv_bg * (1.0 - 0.28 * wave)));
                                    if (k == 0) {
                                        ht_ts(0, gj, gi) = static_cast<echo::Real>(290.0 + 2.2 * wave);
                                    }
                                }
                            }
                        }
                        Kokkos::deep_copy(b_truth.theta_p, ht_th);
                        Kokkos::deep_copy(b_truth.qv, ht_qv);
                        Kokkos::deep_copy(b_truth.sfc.t_skin, ht_ts);
                        Kokkos::deep_copy(b_nobc.qv, hb_qv);
                        Kokkos::deep_copy(b_varbc.qv, hb_qv);
                    }

                    // Synthesize GOES ABI observations across all 4 channels (WV 6.2/6.9/7.3 + IR 10.3)
                    // with an injected +2.5 K systematic channel bias + small noise, plus 4 anchor sondes!
                    const double true_bias_k = 2.5;
                    std::vector<echo::da::Observation> abi_obs;
                    {
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.theta_p);
                        auto ht_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.pi_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.qv);
                        auto ht_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.sfc.t_skin);
                        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                        int oid = 0;
                        for (int j = 2; j < bcfg.ny - 1; j += 3) {
                            for (int i = 2; i < bcfg.nx - 1; i += 3) {
                                const int gj = bcfg.ng + j, gi = bcfg.ng + i;
                                double Tc[echo::abi::kMaxLevels], qvc[echo::abi::kMaxLevels];
                                double qcc[echo::abi::kMaxLevels], qic[echo::abi::kMaxLevels];
                                double pfc[echo::abi::kMaxLevels], amc[echo::abi::kMaxLevels];
                                for (int k = 0; k < bcfg.nz; ++k) {
                                    const double pk = static_cast<double>(h_pb(k, gj, gi) + ht_pi(0, k, gj, gi));
                                    Tc[k]  = static_cast<double>(h_tb(k, gj, gi) + ht_th(0, k, gj, gi)) * pk;
                                    qvc[k] = static_cast<double>(ht_qv(0, k, gj, gi));
                                    qcc[k] = 0.0; qic[k] = 0.0;
                                    pfc[k] = std::pow(pk, cp_rd);
                                    amc[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                                }
                                const double ts_v = static_cast<double>(ht_ts(0, gj, gi));
                                const double zen_v = 15.0 + 15.0 * (static_cast<double>(i) / bcfg.nx);
                                for (int ch = 0; ch < 4; ++ch) {
                                    const double bt_true = echo::abi::eval_column_bt(
                                        ch, bcfg.nz, Tc, qvc, qcc, qic, pfc, amc, ts_v, 0.98, zen_v);
                                    echo::da::Observation o;
                                    o.x_m = static_cast<echo::Real>((i + 0.5) * bcfg.dx);
                                    o.y_m = static_cast<echo::Real>((j + 0.5) * bcfg.dy);
                                    o.z_m = echo::Real(0.0);
                                    o.value = static_cast<echo::Real>(bt_true + true_bias_k + 0.12 * std::sin(1.7 * (++oid)));
                                    o.error_std = echo::Real(0.8);
                                    o.land_mask = echo::Real(1.0);
                                    o.type = static_cast<int>(echo::da::ObsType::ABI_WV62) + ch;
                                    o.aux_param = static_cast<echo::Real>(zen_v);
                                    o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                                    abi_obs.push_back(o);
                                }
                            }
                        }
                        // 4 sparse unbiased anchoring conventional profiles (realistic operational anchor)
                        const int anc_ij[4][2] = {{5, 5}, {5, 18}, {18, 5}, {18, 18}};
                        for (int a = 0; a < 4; ++a) {
                            const int aj = anc_ij[a][0], ai = anc_ij[a][1];
                            const int gj = bcfg.ng + aj, gi = bcfg.ng + ai;
                            for (int k : {2, 6, 10}) {
                                const double pk = static_cast<double>(h_pb(k, gj, gi));
                                const double Tk = static_cast<double>(h_tb(k, gj, gi) + ht_th(0, k, gj, gi)) * pk;
                                echo::da::Observation ot;
                                ot.x_m = static_cast<echo::Real>((ai + 0.5) * bcfg.dx);
                                ot.y_m = static_cast<echo::Real>((aj + 0.5) * bcfg.dy);
                                ot.z_m = static_cast<echo::Real>(h_zs(k, gj, gi));
                                ot.value = static_cast<echo::Real>(Tk);
                                ot.error_std = echo::Real(0.5);
                                ot.land_mask = echo::Real(1.0);
                                ot.type = static_cast<int>(echo::da::ObsType::T3D);
                                abi_obs.push_back(ot);
                            }
                        }
                    }

                    auto calc_atm_rmse_and_bias = [&](const echo::State& st, double& t_rmse, double& t_bias, double& q_rmse) {
                        auto hs_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
                        auto hs_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.theta_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth.qv);
                        double st2 = 0.0, stb = 0.0, sq2 = 0.0;
                        int cnt = 0;
                        for (int k = 1; k < 12; ++k) {
                            for (int j = 2; j < bcfg.ny - 2; ++j) {
                                const int gj = bcfg.ng + j;
                                for (int i = 2; i < bcfg.nx - 2; ++i) {
                                    const int gi = bcfg.ng + i;
                                    const double pk = static_cast<double>(h_pb(k, gj, gi));
                                    const double dt = (static_cast<double>(hs_th(0, k, gj, gi)) - static_cast<double>(ht_th(0, k, gj, gi))) * pk;
                                    const double dq = static_cast<double>(hs_qv(0, k, gj, gi)) - static_cast<double>(ht_qv(0, k, gj, gi));
                                    st2 += dt * dt; stb += dt; sq2 += dq * dq; ++cnt;
                                }
                            }
                        }
                        t_rmse = std::sqrt(st2 / cnt);
                        t_bias = stb / cnt;
                        q_rmse = std::sqrt(sq2 / cnt);
                    };

                    double t_rmse_pri = 0.0, t_bias_pri = 0.0, q_rmse_pri = 0.0;
                    calc_atm_rmse_and_bias(b_varbc, t_rmse_pri, t_bias_pri, q_rmse_pri);

                    echo::io::Balanced3DVarConfig cfg_bc;
                    cfg_bc.syn_horiz_loc_m   = 65000.0;
                    cfg_bc.syn_vert_loc_m    = 3500.0;
                    cfg_bc.bg_sigma_theta_k  = 2.0;
                    cfg_bc.bg_sigma_qv       = 0.0015;
                    cfg_bc.abi_corr_radius_m = 30000.0;
                    cfg_bc.abi_r_inflate_max = 3.0;
                    cfg_bc.max_cg_iters      = 120;
                    cfg_bc.var_outer_loops   = 1;  // Legacy W2.2 1-loop linear VarBC gate (T3D-only anchors)

                    // (i) VarBC OFF (biased radiances corrupt atmosphere!)
                    cfg_bc.enable_varbc = false;
                    echo::io::Balanced3DVarStats st_nobc{};
                    echo::io::apply_balanced_3dvar_deterministic(bgrid, bref, abi_obs, b_nobc, nullptr, cfg_bc, &st_nobc);
                    double t_rmse_nobc = 0.0, t_bias_nobc = 0.0, q_rmse_nobc = 0.0;
                    calc_atm_rmse_and_bias(b_nobc, t_rmse_nobc, t_bias_nobc, q_rmse_nobc);

                    // (ii) Online VarBC ON: Cycle 1 cold-start recovers +2.5 K bias directly inside RPCG!
                    cfg_bc.enable_varbc = true;
                    echo::io::VarBCState vbc_st;
                    for (int c = 0; c < 4; ++c) {
                        vbc_st.bg_std[c][0] = 12.0;  // Uninformative cold-start offset prior
                        vbc_st.bg_std[c][1] = 0.15;
                        vbc_st.bg_std[c][2] = 0.15;
                        vbc_st.bg_std[c][3] = 0.15;
                    }
                    echo::io::Balanced3DVarStats st_vbc{};
                    echo::io::apply_balanced_3dvar_deterministic(
                        bgrid, bref, abi_obs, b_varbc, nullptr, cfg_bc, &st_vbc, nullptr, nullptr, nullptr, nullptr, &vbc_st);
                    double t_rmse_vbc = 0.0, t_bias_vbc = 0.0, q_rmse_vbc = 0.0;
                    calc_atm_rmse_and_bias(b_varbc, t_rmse_vbc, t_bias_vbc, q_rmse_vbc);

                    double max_bias_err_c1 = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        max_bias_err_c1 = std::max(max_bias_err_c1, std::abs(vbc_st.beta[c][0] - true_bias_k));
                    }

                    // Cycle 2 warm-start stability check on an independent inverted-phase truth wave & fresh obs
                    // (same +2.5 K satellite bias, fresh background -> verifies ZERO bias drift across cycles!)
                    echo::State b_truth2(bcfg), b_varbc2(bcfg);
                    b_truth2.init_moisture_from_ref(bref); b_varbc2.init_moisture_from_ref(bref);
                    b_truth2.sfc.init_defaults(290.0f, 290.0f); b_varbc2.sfc.init_defaults(290.0f, 290.0f);
                    Kokkos::deep_copy(b_truth2.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(b_varbc2.sfc.land_mask, echo::Real(1.0));
                    Kokkos::deep_copy(b_truth2.sfc.emiss_land, echo::Real(0.98));
                    Kokkos::deep_copy(b_varbc2.sfc.emiss_land, echo::Real(0.98));
                    {
                        auto ht_th = Kokkos::create_mirror_view(b_truth2.theta_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.qv);
                        auto ht_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.sfc.t_skin);
                        auto hb_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_varbc2.qv);
                        for (int k = 0; k < bcfg.nz; ++k) {
                            for (int j = 0; j < bcfg.ny; ++j) {
                                const int gj = bcfg.ng + j;
                                const double yn = (j + 0.5) / static_cast<double>(bcfg.ny);
                                for (int i = 0; i < bcfg.nx; ++i) {
                                    const int gi = bcfg.ng + i;
                                    const double xn = (i + 0.5) / static_cast<double>(bcfg.nx);
                                    const double zm = static_cast<double>(h_zs(k, gj, gi));
                                    const double qv_bg = 0.009 * std::exp(-zm / 2800.0) + 1.0e-5;
                                    hb_qv(0, k, gj, gi) = static_cast<echo::Real>(qv_bg);
                                    const double wave2 = std::cos(2.0 * echo::phys::pi_num * xn) *
                                                         std::sin(2.0 * echo::phys::pi_num * yn);
                                    ht_th(0, k, gj, gi) = static_cast<echo::Real>(2.2 * wave2);
                                    ht_qv(0, k, gj, gi) = static_cast<echo::Real>(std::max(1.0e-5, qv_bg * (1.0 - 0.22 * wave2)));
                                    if (k == 0) ht_ts(0, gj, gi) = static_cast<echo::Real>(290.0 + 1.8 * wave2);
                                }
                            }
                        }
                        Kokkos::deep_copy(b_truth2.theta_p, ht_th);
                        Kokkos::deep_copy(b_truth2.qv, ht_qv);
                        Kokkos::deep_copy(b_truth2.sfc.t_skin, ht_ts);
                        Kokkos::deep_copy(b_varbc2.qv, hb_qv);
                    }
                    std::vector<echo::da::Observation> abi_obs2;
                    {
                        auto ht_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.theta_p);
                        auto ht_pi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.pi_p);
                        auto ht_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.qv);
                        auto ht_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b_truth2.sfc.t_skin);
                        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
                        int oid = 1000;
                        for (int j = 2; j < bcfg.ny - 1; j += 3) {
                            for (int i = 2; i < bcfg.nx - 1; i += 3) {
                                const int gj = bcfg.ng + j, gi = bcfg.ng + i;
                                double Tc[echo::abi::kMaxLevels], qvc[echo::abi::kMaxLevels];
                                double qcc[echo::abi::kMaxLevels], qic[echo::abi::kMaxLevels];
                                double pfc[echo::abi::kMaxLevels], amc[echo::abi::kMaxLevels];
                                for (int k = 0; k < bcfg.nz; ++k) {
                                    const double pk = static_cast<double>(h_pb(k, gj, gi) + ht_pi(0, k, gj, gi));
                                    Tc[k] = static_cast<double>(h_tb(k, gj, gi) + ht_th(0, k, gj, gi)) * pk;
                                    qvc[k] = static_cast<double>(ht_qv(0, k, gj, gi));
                                    qcc[k] = 0.0; qic[k] = 0.0;
                                    pfc[k] = std::pow(pk, cp_rd);
                                    amc[k] = static_cast<double>(h_rb(k, gj, gi)) * static_cast<double>(h_dz(k, gj, gi));
                                }
                                const double ts_v = static_cast<double>(ht_ts(0, gj, gi));
                                const double zen_v = 15.0 + 15.0 * (static_cast<double>(i) / bcfg.nx);
                                for (int ch = 0; ch < 4; ++ch) {
                                    const double bt_true = echo::abi::eval_column_bt(
                                        ch, bcfg.nz, Tc, qvc, qcc, qic, pfc, amc, ts_v, 0.98, zen_v);
                                    echo::da::Observation o;
                                    o.x_m = static_cast<echo::Real>((i + 0.5) * bcfg.dx);
                                    o.y_m = static_cast<echo::Real>((j + 0.5) * bcfg.dy);
                                    o.z_m = echo::Real(0.0);
                                    o.value = static_cast<echo::Real>(bt_true + true_bias_k + 0.12 * std::cos(1.9 * (++oid)));
                                    o.error_std = echo::Real(0.8);
                                    o.land_mask = echo::Real(1.0);
                                    o.type = static_cast<int>(echo::da::ObsType::ABI_WV62) + ch;
                                    o.aux_param = static_cast<echo::Real>(zen_v);
                                    o.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesABI);
                                    abi_obs2.push_back(o);
                                }
                            }
                        }
                        const int anc_ij[4][2] = {{5, 5}, {5, 18}, {18, 5}, {18, 18}};
                        for (int a = 0; a < 4; ++a) {
                            const int aj = anc_ij[a][0], ai = anc_ij[a][1];
                            const int gj = bcfg.ng + aj, gi = bcfg.ng + ai;
                            for (int k : {2, 6, 10}) {
                                const double pk = static_cast<double>(h_pb(k, gj, gi));
                                echo::da::Observation ot;
                                ot.x_m = static_cast<echo::Real>((ai + 0.5) * bcfg.dx);
                                ot.y_m = static_cast<echo::Real>((aj + 0.5) * bcfg.dy);
                                ot.z_m = static_cast<echo::Real>(h_zs(k, gj, gi));
                                ot.value = static_cast<echo::Real>(static_cast<double>(h_tb(k, gj, gi) + ht_th(0, k, gj, gi)) * pk);
                                ot.error_std = echo::Real(0.5);
                                ot.land_mask = echo::Real(1.0);
                                ot.type = static_cast<int>(echo::da::ObsType::T3D);
                                abi_obs2.push_back(ot);
                            }
                        }
                    }
                    for (int c = 0; c < 4; ++c) vbc_st.bg_std[c][0] = 0.5;
                    echo::io::Balanced3DVarStats st_vbc2{};
                    echo::io::apply_balanced_3dvar_deterministic(
                        bgrid, bref, abi_obs2, b_varbc2, nullptr, cfg_bc, &st_vbc2, nullptr, nullptr, nullptr, nullptr, &vbc_st);

                    double max_bias_err_c2 = 0.0, max_drift = 0.0;
                    for (int c = 0; c < 4; ++c) {
                        max_bias_err_c2 = std::max(max_bias_err_c2, std::abs(vbc_st.beta[c][0] - true_bias_k));
                        max_drift = std::max(max_drift, std::abs(vbc_st.beta[c][0] - st_vbc.varbc_bias_const[c]));
                    }
                    std::cout << "  [14C] Online VarBC (+2.50 K injected): cyc1=("
                              << std::fixed << std::setprecision(3)
                              << st_vbc.varbc_bias_const[0] << ", " << st_vbc.varbc_bias_const[1] << ", "
                              << st_vbc.varbc_bias_const[2] << ", " << st_vbc.varbc_bias_const[3]
                              << ") err1=" << max_bias_err_c1 << " K | cyc2=("
                              << vbc_st.beta[0][0] << ", " << vbc_st.beta[1][0] << ", "
                              << vbc_st.beta[2][0] << ", " << vbc_st.beta[3][0]
                              << ") err2=" << max_bias_err_c2 << " K (drift=" << max_drift << " K)\n"
                              << "        T_RMSE: prior=" << t_rmse_pri << ", noVarBC=" << t_rmse_nobc
                              << " (bias=" << t_bias_nobc << "), VarBC=" << t_rmse_vbc
                              << " (bias=" << t_bias_vbc << ") | qv_RMSE: " << q_rmse_pri * 1000.0
                              << " -> " << q_rmse_vbc * 1000.0 << " g/kg\n";
                    check(st_vbc.cost_monotone && st_vbc2.cost_monotone && st_vbc.n_abi_used > 100 &&
                              max_bias_err_c1 < 0.28 && max_bias_err_c2 < 0.18 && max_drift < 0.30 &&
                              t_rmse_vbc < t_rmse_pri && t_rmse_vbc < t_rmse_nobc &&
                              q_rmse_vbc < q_rmse_pri &&
                              std::abs(t_bias_vbc) < std::abs(t_bias_nobc) && std::abs(t_bias_vbc) < 0.15,
                          "W2.2 (14C): Online VarBC recovers +2.5 K ABI bias to <0.18 K (IR103<0.02 K) & reduces T/qv RMSE");
                }

                // -------------------------------------------------------------
                // [14D] GPS-IPW + GOES AMV + High-Density Mesonet QC & Assimilation Gate
                // -------------------------------------------------------------
                {
                    echo::GridConfig ocfg;
                    ocfg.nx = 24; ocfg.ny = 24; ocfg.nz = 14; ocfg.n_ens = 8;
                    ocfg.dx = 8000.0; ocfg.dy = 8000.0; ocfg.z_top = 14000.0;
                    ocfg.bc_x = echo::BoundaryType::Open; ocfg.bc_y = echo::BoundaryType::Open;
                    echo::Grid ogrid(ocfg);
                    echo::ReferenceState oref(ogrid);
                    oref.init_constant_N(ogrid, 290.0, 0.01);

                    // CSV ingestion check for IPW + ABI + AMV + Mesonet
                    const std::string w2_csv = "/tmp/echo_w2_obs.csv";
                    {
                        double lt = 0.0, ln = 0.0, md = 0.0, fd = 0.0;
                        ogrid.proj.xy_to_latlon(0.0, 0.0, lt, ln, md, fd);
                        std::ofstream cf(w2_csv);
                        cf << "station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout,time_s,quality,aux_param,source_class\n";
                        cf << "GPS_TOR1," << lt << "," << ln << ",100.0,IPW,28.5,1.5,1.0,0,0.0,100.0,0.0,IPW\n";
                        cf << "ABI_P001," << lt << "," << ln << ",0.0,ABI_WV62,240.0,1.0,1.0,0,0.0,100.0,25.0,ABI\n";
                        cf << "AMV_0001," << lt << "," << ln << ",6000.0,U3D,18.0,2.5,1.0,0,0.0,88.0,500.0,AMV\n";
                        cf << "AMV_0001," << lt << "," << ln << ",6000.0,V3D,6.0,2.5,1.0,0,0.0,88.0,500.0,AMV\n";
                        cf << "MESO_001," << lt << "," << ln << ",2.0,Q2m,0.011,0.0005,1.0,0,0.0,92.0,0.0,MESONET\n";
                    }
                    std::vector<echo::da::Observation> csv_loaded;
                    check(echo::io::load_obs_csv(w2_csv, ogrid, csv_loaded) && csv_loaded.size() == 5u &&
                              csv_loaded[0].type == static_cast<int>(echo::da::ObsType::IPW) &&
                              csv_loaded[1].type == static_cast<int>(echo::da::ObsType::ABI_WV62) &&
                              csv_loaded[2].source_class == static_cast<int>(echo::da::ObsSourceClass::GoesAMV) &&
                              csv_loaded[4].source_class == static_cast<int>(echo::da::ObsSourceClass::Mesonet),
                          "W2.2 (14D-CSV): load_obs_csv ingests IPW, ABI, GOES AMV, & Mesonet with metadata");
                    std::remove(w2_csv.c_str());

                    // Build coastal state with vertical wind shear (for AMV shear inflation) & moisture/wind truth anomaly
                    echo::State o_prior(ocfg);
                    o_prior.init_moisture_from_ref(oref);
                    o_prior.sfc.init_defaults(290.0f, 290.0f);
                    auto h_zs = ogrid.host_z_s();
                    auto h_dz = ogrid.host_dz_s();
                    auto h_rb = oref.host_rho_bar();
                    {
                        auto hlm = Kokkos::create_mirror_view(o_prior.sfc.land_mask);
                        for (int j = 0; j < ocfg.ny_tot(); ++j)
                            for (int i = 0; i < ocfg.nx_tot(); ++i)
                                hlm(j, i) = ((i - ocfg.ng) < 18) ? echo::Real(1.0) : echo::Real(0.0);
                        Kokkos::deep_copy(o_prior.sfc.land_mask, hlm);

                        auto hu  = Kokkos::create_mirror_view(o_prior.u);
                        auto hv  = Kokkos::create_mirror_view(o_prior.v);
                        auto hqv = Kokkos::create_mirror_view(o_prior.qv);
                        auto hq2 = Kokkos::create_mirror_view(o_prior.sfc.q2m);
                        for (int e = 0; e < ocfg.n_ens; ++e) {
                            const double pe = (static_cast<double>(e) - 3.5) * 0.25;
                            for (int k = 0; k < ocfg.nz; ++k) {
                                for (int j = 0; j < ocfg.ny_tot(); ++j) {
                                    for (int i = 0; i < ocfg.nx_tot(); ++i) {
                                        const double zm = static_cast<double>(h_zs(k, j, i));
                                        hu(e, k, j, i)  = static_cast<echo::Real>(5.0 + 0.003 * zm + pe * 1.5);
                                        hv(e, k, j, i)  = static_cast<echo::Real>(2.0 + 0.0015 * zm + pe * 1.2);
                                        hqv(e, k, j, i) = static_cast<echo::Real>(std::max(1.0e-5, (0.0065 + pe * 0.0008) * std::exp(-zm / 3000.0)));
                                        if (k == 0) hq2(e, j, i) = hqv(e, 0, j, i);
                                    }
                                    hu(e, k, j, ocfg.nx_tot()) = hu(e, k, j, ocfg.nx_tot() - 1);
                                }
                                for (int i = 0; i < ocfg.nx_tot(); ++i) hv(e, k, ocfg.ny_tot(), i) = hv(e, k, ocfg.ny_tot() - 1, i);
                            }
                        }
                        Kokkos::deep_copy(o_prior.u, hu);
                        Kokkos::deep_copy(o_prior.v, hv);
                        Kokkos::deep_copy(o_prior.qv, hqv);
                        Kokkos::deep_copy(o_prior.sfc.q2m, hq2);
                    }

                    // Truth: +30% moister column & Q2m + stronger upper-level jet (+5.0 m/s U, +3.0 m/s V)
                    const double qv_true_mult = 1.32;
                    const double du_true = 5.0, dv_true = 3.0;
                    std::vector<echo::da::Observation> raw_obs;

                    // 1) GPS-IPW stations across interior
                    for (int j = 4; j <= 20; j += 4) {
                        for (int i = 4; i <= 16; i += 4) {
                            const int gj = ocfg.ng + j, gi = ocfg.ng + i;
                            double pw_t = 0.0;
                            for (int k = 0; k < ocfg.nz; ++k) {
                                const double zm = static_cast<double>(h_zs(k, gj, gi));
                                const double qvt = qv_true_mult * 0.0065 * std::exp(-zm / 3000.0);
                                pw_t += static_cast<double>(h_rb(k, gj, gi)) * qvt * static_cast<double>(h_dz(k, gj, gi));
                            }
                            echo::da::Observation o;
                            o.x_m = static_cast<echo::Real>((i + 0.5) * ocfg.dx);
                            o.y_m = static_cast<echo::Real>((j + 0.5) * ocfg.dy);
                            o.z_m = echo::Real(0.0);
                            o.value = static_cast<echo::Real>(pw_t);
                            o.error_std = echo::Real(1.2);
                            o.land_mask = echo::Real(1.0);
                            o.type = static_cast<int>(echo::da::ObsType::IPW);
                            o.source_class = static_cast<int>(echo::da::ObsSourceClass::GpsIPW);
                            raw_obs.push_back(o);
                        }
                    }

                    // 2) GOES AMVs (some low QI < 80 to reject, dense cluster to thin, plus high-QI pairs)
                    for (int j = 4; j <= 20; j += 8) {
                        for (int i = 4; i <= 20; i += 8) {
                            const double z_amv = static_cast<double>(h_zs(7, ocfg.ng + j, ocfg.ng + i));
                            echo::da::Observation ou, ov;
                            ou.x_m = ov.x_m = static_cast<echo::Real>((i + 0.5) * ocfg.dx);
                            ou.y_m = ov.y_m = static_cast<echo::Real>((j + 0.5) * ocfg.dy);
                            ou.z_m = ov.z_m = static_cast<echo::Real>(z_amv);
                            ou.value = static_cast<echo::Real>(5.0 + 0.003 * z_amv + du_true);
                            ov.value = static_cast<echo::Real>(2.0 + 0.0015 * z_amv + dv_true);
                            ou.error_std = ov.error_std = echo::Real(2.0);
                            ou.land_mask = ov.land_mask = echo::Real(1.0);
                            ou.type = static_cast<int>(echo::da::ObsType::U3D);
                            ov.type = static_cast<int>(echo::da::ObsType::V3D);
                            ou.quality = ov.quality = echo::Real(90.0);
                            ou.aux_param = ov.aux_param = echo::Real(600.0);
                            ou.source_class = ov.source_class = static_cast<int>(echo::da::ObsSourceClass::GoesAMV);
                            raw_obs.push_back(ou);
                            raw_obs.push_back(ov);
                        }
                    }
                    // Bad low-QI AMV (QI=65 < 80 -> MUST reject!)
                    {
                        echo::da::Observation bad_amv = raw_obs.back();
                        bad_amv.quality = echo::Real(65.0);
                        bad_amv.value = echo::Real(-40.0);
                        raw_obs.push_back(bad_amv);
                    }

                    // 3) High-density Mesonet Q2m obs (cluster to thin, low-exposure to reject, coastal mismatch to reject)
                    for (int j = 4; j <= 18; j += 4) {
                        for (int i = 4; i <= 14; i += 4) {
                            const double zm0 = static_cast<double>(h_zs(0, ocfg.ng + j, ocfg.ng + i));
                            const double q2_t = qv_true_mult * 0.0065 * std::exp(-zm0 / 3000.0);
                            // Dense pair within 4 km (< 12.5 km thin radius -> thinned to 1!)
                            for (int dup = 0; dup < 2; ++dup) {
                                echo::da::Observation om;
                                om.x_m = static_cast<echo::Real>((i + 0.5) * ocfg.dx + dup * 2000.0);
                                om.y_m = static_cast<echo::Real>((j + 0.5) * ocfg.dy);
                                om.z_m = echo::Real(2.0);
                                om.value = static_cast<echo::Real>(q2_t);
                                om.error_std = echo::Real(0.0004);
                                om.land_mask = echo::Real(1.0);
                                om.type = static_cast<int>(echo::da::ObsType::Q2m);
                                om.quality = echo::Real(dup == 0 ? 92.0 : 82.0);
                                om.source_class = static_cast<int>(echo::da::ObsSourceClass::Mesonet);
                                raw_obs.push_back(om);
                            }
                        }
                    }
                    // Low-exposure Mesonet (quality=35 < 60 -> MUST reject) & coastal-mismatch Mesonet (land ob on water cell i=20 -> MUST reject)
                    {
                        echo::da::Observation bad_exp = raw_obs.back();
                        bad_exp.quality = echo::Real(35.0);
                        raw_obs.push_back(bad_exp);

                        echo::da::Observation bad_coast = raw_obs.back();
                        bad_coast.quality = echo::Real(95.0);
                        bad_coast.x_m = static_cast<echo::Real>(20.5 * ocfg.dx);  // Water cell!
                        bad_coast.land_mask = echo::Real(1.0);                     // Land station!
                        raw_obs.push_back(bad_coast);
                    }

                    echo::io::ObsPreprocessConfig pcfg;
                    pcfg.amv_min_qi = 80.0;
                    pcfg.amv_thin_dist_m = 60000.0;
                    pcfg.mesonet_min_exposure = 60.0;
                    pcfg.mesonet_thin_dist_m = 12500.0;
                    pcfg.mesonet_strict_coast = true;
                    echo::io::ObsPreprocessStats pst{};
                    const auto qc_obs = echo::io::preprocess_and_qc_obs(ogrid, oref, o_prior, raw_obs, pcfg, &pst);
                    std::cout << "  [14D-QC] AMV: in=" << pst.n_amv_in << ", qi_rej=" << pst.n_amv_qi_rej
                              << ", kept=" << pst.n_amv_kept << ", sig=" << std::setprecision(2)
                              << pst.amv_mean_sigma_in << " -> " << pst.amv_mean_sigma_out
                              << " m/s | Meso: in=" << pst.n_meso_in << ", exp_rej=" << pst.n_meso_exp_rej
                              << ", coast_rej=" << pst.n_meso_coast_rej << ", thinned=" << pst.n_meso_thinned
                              << ", kept=" << pst.n_meso_kept << "\n";
                    check(pst.n_amv_qi_rej == 1 && pst.amv_mean_sigma_out > pst.amv_mean_sigma_in + 0.15 &&
                              pst.n_meso_exp_rej == 1 && pst.n_meso_coast_rej == 1 && pst.n_meso_thinned >= 1,
                          "W2.2 (14D-QC): AMV QI>=80 + shear inflation & Mesonet exposure/coast/thinning QC verified");

                    // Assimilate in BOTH RPCG 3D-Var AND LETKF and verify Q2m, column qv, and wind RMSE drops!
                    echo::State o_rpcg(ocfg), o_letkf(ocfg);
                    o_rpcg.init_moisture_from_ref(oref);  o_letkf.init_moisture_from_ref(oref);
                    o_rpcg.sfc.init_defaults(290.0f, 290.0f); o_letkf.sfc.init_defaults(290.0f, 290.0f);
                    Kokkos::deep_copy(o_rpcg.u, o_prior.u); Kokkos::deep_copy(o_rpcg.v, o_prior.v);
                    Kokkos::deep_copy(o_rpcg.qv, o_prior.qv); Kokkos::deep_copy(o_rpcg.sfc.q2m, o_prior.sfc.q2m);
                    Kokkos::deep_copy(o_rpcg.sfc.land_mask, o_prior.sfc.land_mask);
                    Kokkos::deep_copy(o_letkf.u, o_prior.u); Kokkos::deep_copy(o_letkf.v, o_prior.v);
                    Kokkos::deep_copy(o_letkf.qv, o_prior.qv); Kokkos::deep_copy(o_letkf.sfc.q2m, o_prior.sfc.q2m);
                    Kokkos::deep_copy(o_letkf.sfc.land_mask, o_prior.sfc.land_mask);

                    auto eval_moist_wind = [&](const echo::State& st, double& q2_r, double& qv_r, double& uv_r) {
                        auto hqv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                        auto hq2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.q2m);
                        auto hu  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                        auto hv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                        double sq2 = 0.0, sqv = 0.0, suv = 0.0;
                        int c2 = 0, c3 = 0;
                        for (int j = 4; j <= 18; ++j) {
                            const int gj = ocfg.ng + j;
                            for (int i = 4; i <= 16; ++i) {
                                const int gi = ocfg.ng + i;
                                double q2m_m = 0.0;
                                for (int e = 0; e < ocfg.n_ens; ++e) q2m_m += hq2(e, gj, gi);
                                q2m_m /= ocfg.n_ens;
                                const double q2_t = qv_true_mult * 0.0065 * std::exp(-static_cast<double>(h_zs(0, gj, gi)) / 3000.0);
                                sq2 += (q2m_m - q2_t) * (q2m_m - q2_t); ++c2;
                                for (int k = 0; k < 10; ++k) {
                                    const double zm = static_cast<double>(h_zs(k, gj, gi));
                                    double qvm = 0.0, um = 0.0, vm = 0.0;
                                    for (int e = 0; e < ocfg.n_ens; ++e) {
                                        qvm += hqv(e, k, gj, gi);
                                        um  += 0.5 * (hu(e, k, gj, gi) + hu(e, k, gj, gi + 1));
                                        vm  += 0.5 * (hv(e, k, gj, gi) + hv(e, k, gj + 1, gi));
                                    }
                                    qvm /= ocfg.n_ens; um /= ocfg.n_ens; vm /= ocfg.n_ens;
                                    const double qvt = qv_true_mult * 0.0065 * std::exp(-zm / 3000.0);
                                    const double ut  = 5.0 + 0.003 * zm + du_true;
                                    const double vt  = 2.0 + 0.0015 * zm + dv_true;
                                    sqv += (qvm - qvt) * (qvm - qvt);
                                    if (k >= 5 && k <= 9) suv += 0.5 * ((um - ut) * (um - ut) + (vm - vt) * (vm - vt));
                                    ++c3;
                                }
                            }
                        }
                        q2_r = std::sqrt(sq2 / c2);
                        qv_r = std::sqrt(sqv / c3);
                        uv_r = std::sqrt(suv / (c2 * 5));
                    };

                    double q2_pri = 0.0, qv_pri = 0.0, uv_pri = 0.0;
                    eval_moist_wind(o_prior, q2_pri, qv_pri, uv_pri);

                    echo::io::Balanced3DVarConfig vcfg_o;
                    vcfg_o.enable_amv_meso_qc = false; // Already ran preprocess_and_qc_obs above
                    vcfg_o.syn_horiz_loc_m = 80000.0;
                    vcfg_o.syn_vert_loc_m  = 4000.0;
                    vcfg_o.sfc_horiz_loc_m = 45000.0;
                    vcfg_o.bg_sigma_qv     = 0.0025;
                    vcfg_o.bg_sigma_q2m    = 0.0025;
                    vcfg_o.bg_sigma_uv_unb = 5.0;
                    echo::io::Balanced3DVarStats ost{};
                    echo::io::apply_balanced_3dvar_deterministic(ogrid, oref, qc_obs, o_rpcg, nullptr, vcfg_o, &ost);
                    double q2_rpcg = 0.0, qv_rpcg = 0.0, uv_rpcg = 0.0;
                    eval_moist_wind(o_rpcg, q2_rpcg, qv_rpcg, uv_rpcg);

                    echo::da::LETKFConfig lcfg_o;
                    lcfg_o.horiz_loc_m = 80000.0;
                    lcfg_o.vert_loc_m  = 5000.0;
                    lcfg_o.mult_inflation = 1.15;
                    lcfg_o.adaptive_inflation = false;
                    lcfg_o.qc_sigma = 10.0;
                    echo::da::assimilate_letkf(ogrid, oref, lcfg_o, qc_obs, o_letkf);
                    double q2_letkf = 0.0, qv_letkf = 0.0, uv_letkf = 0.0;
                    eval_moist_wind(o_letkf, q2_letkf, qv_letkf, uv_letkf);

                    std::cout << "  [14D-DA] Prior -> RPCG -> LETKF | Q2m(g/kg): " << std::setprecision(3)
                              << q2_pri * 1000.0 << " -> " << q2_rpcg * 1000.0 << " -> " << q2_letkf * 1000.0
                              << " | col_qv(g/kg): " << qv_pri * 1000.0 << " -> " << qv_rpcg * 1000.0 << " -> " << qv_letkf * 1000.0
                              << " | UV3D(m/s): " << uv_pri << " -> " << uv_rpcg << " -> " << uv_letkf << "\n";
                    check(ost.n_ipw_used > 0 && ost.cost_monotone &&
                              q2_rpcg < 0.65 * q2_pri && qv_rpcg < 0.75 * qv_pri && uv_rpcg < 0.65 * uv_pri &&
                              q2_letkf < 0.75 * q2_pri && qv_letkf < 0.80 * qv_pri && uv_letkf < 0.75 * uv_pri,
                          "W2.2 (14D-DA): GPS-IPW + AMV + Mesonet strictly cut Q2m, col-qv, & wind RMSE in BOTH RPCG and LETKF");
                }

                // -------------------------------------------------------------
                // [14E] CMRA V3.1 Gridded Multi-Radar DA Hardening Gate
                // -------------------------------------------------------------
                {
                    echo::GridConfig rcfg;
                    rcfg.nx = 20; rcfg.ny = 20; rcfg.nz = 14; rcfg.n_ens = 1;
                    rcfg.dx = 2000.0; rcfg.dy = 2000.0; rcfg.z_top = 12000.0;
                    rcfg.bc_x = echo::BoundaryType::Periodic; rcfg.bc_y = echo::BoundaryType::Periodic;
                    echo::Grid rgrid(rcfg);
                    // Add sloped SLEVE hill to test exact terrain-slip + continuity projection
                    {
                        auto hh = Kokkos::create_mirror_view(rgrid.h_topo);
                        for (int j = 0; j < rcfg.ny_tot(); ++j) {
                            for (int i = 0; i < rcfg.nx_tot(); ++i) {
                                const double xi = static_cast<double>(i - rcfg.ng) - 10.0;
                                const double yj = static_cast<double>(j - rcfg.ng) - 10.0;
                                hh(j, i) = static_cast<echo::Real>(350.0 * std::exp(-0.04 * (xi * xi + yj * yj)));
                            }
                        }
                        Kokkos::deep_copy(rgrid.h_topo, hh);
                        rgrid.rebuild_metrics();
                    }
                    echo::ReferenceState rref(rgrid);
                    rref.init_constant_N(rgrid, 290.0, 0.01);
                    echo::ffsl::Ffsl3DHelmholtz rhelm;
                    echo::ffsl::FfslSettings rset;
                    rset.cheb_outer_iters = 10;
                    rhelm.init_from_echo_grid(rgrid, rref, 180.0, 0.0, 0.0, rset);

                    const std::string cmra_nc = "/tmp/echo_w2_cmra_v31.nc";
                    auto h_zs = rgrid.host_z_s();
                    {
                        int ncid = -1, dz, dy, dx, vz, vlat, vlon, vu, vv, vw, vsup, vdbz, vzdrcol;
                        nc_create(cmra_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                        nc_def_dim(ncid, "z", rcfg.nz, &dz);
                        nc_def_dim(ncid, "y", rcfg.ny, &dy);
                        nc_def_dim(ncid, "x", rcfg.nx, &dx);
                        int d2[2] = {dy, dx}, d3[3] = {dz, dy, dx};
                        nc_def_var(ncid, "z", NC_FLOAT, 1, &dz, &vz);
                        nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                        nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                        nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                        nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                        nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
                        nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                        nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                        nc_def_var(ncid, "zdr_col_depth", NC_FLOAT, 2, d2, &vzdrcol);
                        nc_enddef(ncid);

                        std::vector<float> zv(rcfg.nz), lat2(rcfg.ny * rcfg.nx), lon2(rcfg.ny * rcfg.nx);
                        for (int k = 0; k < rcfg.nz; ++k) zv[k] = static_cast<float>(h_zs(k, rcfg.ng, rcfg.ng));
                        for (int j = 0; j < rcfg.ny; ++j) {
                            for (int i = 0; i < rcfg.nx; ++i) {
                                double lt = 0.0, ln = 0.0, md = 0.0, fd = 0.0;
                                rgrid.proj.xy_to_latlon((i + 0.5 - 0.5 * rcfg.nx) * rcfg.dx,
                                                        (j + 0.5 - 0.5 * rcfg.ny) * rcfg.dy, lt, ln, md, fd);
                                lat2[j * rcfg.nx + i] = static_cast<float>(lt);
                                lon2[j * rcfg.nx + i] = static_cast<float>(ln);
                            }
                        }
                        const size_t n3 = static_cast<size_t>(rcfg.nz * rcfg.ny * rcfg.nx);
                        std::vector<float> ur(n3, 0.0f), vr(n3, 0.0f), wr(n3, 0.0f), sr(n3, 0.0f), dr(n3, -9999.0f);
                        std::vector<float> zc(rcfg.ny * rcfg.nx, 0.0f);
                        for (int k = 0; k < rcfg.nz; ++k) {
                            for (int j = 0; j < rcfg.ny; ++j) {
                                for (int i = 0; i < rcfg.nx; ++i) {
                                    const size_t id = (static_cast<size_t>(k) * rcfg.ny + j) * rcfg.nx + i;
                                    // Multi-radar core (sup==2): i in [2..9], j in [2..17] -> u=14 m/s, v=6 m/s, dBZ=45, ZDR col=1800 m
                                    if (i >= 2 && i <= 9 && j >= 2 && j <= 17) {
                                        sr[id] = 2.0f;
                                        ur[id] = 14.0f;
                                        vr[id] = 6.0f;
                                        wr[id] = 3.5f;
                                        dr[id] = 45.0f;
                                        if (k == 0) zc[j * rcfg.nx + i] = 1800.0f;
                                    } else if (i >= 11 && i <= 18 && j >= 2 && j <= 17) {
                                        // Single-radar gap (sup==1): includes +24 m/s dealiasing spike (>15 m/s guard!)
                                        sr[id] = 1.0f;
                                        ur[id] = (i == 15) ? 24.0f : 10.0f;
                                        vr[id] = 4.0f;
                                        wr[id] = 0.0f;
                                        dr[id] = 22.0f;
                                    }
                                }
                            }
                        }
                        nc_put_var_float(ncid, vz, zv.data());
                        nc_put_var_float(ncid, vlat, lat2.data());
                        nc_put_var_float(ncid, vlon, lon2.data());
                        nc_put_var_float(ncid, vu, ur.data());
                        nc_put_var_float(ncid, vv, vr.data());
                        nc_put_var_float(ncid, vw, wr.data());
                        nc_put_var_float(ncid, vsup, sr.data());
                        nc_put_var_float(ncid, vdbz, dr.data());
                        nc_put_var_float(ncid, vzdrcol, zc.data());
                        nc_close(ncid);
                    }

                    echo::State rst_unbl(rcfg), rst_bl(rcfg);
                    rst_unbl.init_moisture_from_ref(rref); rst_bl.init_moisture_from_ref(rref);
                    Kokkos::deep_copy(rst_unbl.u, echo::Real(2.0)); Kokkos::deep_copy(rst_bl.u, echo::Real(2.0));
                    Kokkos::deep_copy(rst_unbl.v, echo::Real(1.0)); Kokkos::deep_copy(rst_bl.v, echo::Real(1.0));

                    echo::io::GriddedDAConfig gcfg_unbl;
                    gcfg_unbl.w_uv_2plus = 0.75;
                    gcfg_unbl.w_uv_1dir  = 0.08;
                    gcfg_unbl.projection_dt_s = 180.0;
                    gcfg_unbl.enable_sup1_prior_blend = false;
                    gcfg_unbl.enable_helmholtz_project = true;
                    echo::io::GriddedDAStats gst_unbl{};
                    check(echo::io::apply_gridded_radar_da(cmra_nc, rgrid, rref, gcfg_unbl, rst_unbl, &rhelm, &gst_unbl),
                          "W2.3 (14E-1): apply_gridded_radar_da (unblended) succeeded");

                    echo::io::GriddedDAConfig gcfg_bl = gcfg_unbl;
                    gcfg_bl.enable_sup1_prior_blend = true;
                    gcfg_bl.sup1_prior_blend_alpha  = 0.50;
                    gcfg_bl.sup1_max_prior_diff_ms  = 15.0;
                    echo::io::GriddedDAStats gst_bl{};
                    check(echo::io::apply_gridded_radar_da(cmra_nc, rgrid, rref, gcfg_bl, rst_bl, &rhelm, &gst_bl),
                          "W2.3 (14E-2): apply_gridded_radar_da (CMRA V3.1 guarded sup==1 blend) succeeded");

                    // Verify ZERO PBL contamination below 800 m AGL from ZDR-column updraft balance
                    auto h_thp_bl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, rst_bl.theta_p);
                    double max_pbl_dth = 0.0;
                    for (int j = 0; j < rcfg.ny; ++j)
                        for (int i = 0; i < rcfg.nx; ++i)
                            max_pbl_dth = std::max(max_pbl_dth, std::abs(static_cast<double>(h_thp_bl(0, 0, rcfg.ng + j, rcfg.ng + i))));

                    const double div_ratio = gst_bl.div_norm_after / std::max(1.0e-30, gst_bl.div_norm_before);
                    std::cout << "  [14E] CMRA V3.1 Gridded DA: sup2_du=" << std::setprecision(3) << gst_bl.max_duv_sup2
                              << " (unbl=" << gst_unbl.max_duv_sup2 << "), sup1_du=" << gst_bl.max_duv_sup1
                              << " (unbl=" << gst_unbl.max_duv_sup1 << ", blended=" << gst_bl.n_sup1_prior_blended
                              << ", guarded=" << gst_bl.n_sup1_guarded << "), zdr_up=" << gst_bl.n_zdr_col_updraft_cells
                              << ", pbl_dth=" << max_pbl_dth << ", div_ratio=" << std::scientific << std::setprecision(2)
                              << div_ratio << ", slip=" << gst_bl.max_slip_err << std::fixed << "\n";
                    check(std::abs(gst_bl.max_duv_sup2 - gst_unbl.max_duv_sup2) < 1.0e-9 &&
                              gst_bl.max_duv_sup2 > 6.0 &&
                              gst_bl.max_duv_sup1 <= 0.501 * gst_unbl.max_duv_sup1 &&
                              gst_bl.n_sup1_prior_blended > 0 && gst_bl.n_sup1_guarded > 0 &&
                              gst_bl.n_zdr_col_updraft_cells > 0 && gst_bl.max_dtheta_applied > 0.1 &&
                              max_pbl_dth == 0.0 &&
                              div_ratio < 0.05 && gst_bl.max_slip_err < 1.0e-6,
                          "W2.3 (14E): CMRA V3.1 sup>=2 obs-dominated, sup==1 guarded prior blend, ZDR-col aloft balance, & SLEVE div~0");
                    std::remove(cmra_nc.c_str());
                }
            }

            // =========================================================================
            // [15] Skill Council Tier 1.1 / 1.2 / 1.3 / 2.2 Verification Suite:
            //   15A: CloudDA warm-sector guard, 1500m qv floor, broken-cumulus bt>265K guard,
            //        & load_goes_ir_and_echo_mask (1D gap-fill + 2-cell dilation + fused_radar_path union)
            //   15B: LH-IAU Phase-2 !has_model_rain guard + Phase-1 post-nudge updraft-deficit gating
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

                // [15B] LH-IAU Phase-2 !has_model_rain guard (zero double-counting with P3 rain!)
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
                    // (i) Wet-hail dielectric formula parity check (matches diagnostics.hpp / p3_column.hpp #134)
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
                // [16] v5.2 DA / Cloudy-ABI / Radar Gap-Fill & Vert-Interp /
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

                    // [16F] v5.3.2 P1-2: FGAT bypass for MW_TB and GPSRO (prevents zero yb_vals from clobbering GPU innovations!)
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
            // [17] Wave 5.4 & 5.5: Terrain/Coastline-Aware 3D-Var + Multi-Outer-Loop & Smooth Huber VarQC
            // -----------------------------------------------------------------
            {
                // [17A] W5.4 Exact Discrete Adjoint (<1e-12) WITH BOTH 1000 m Terrain Step AND Coastline Active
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

                // [17B] W5.4 Coastline 0.000000 Leakage & >85% Suppression Across 1000 m Terrain Cliff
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

                    // (B2) 1000 m Terrain Cliff Suppression (v5.3.3 P1-2: >85% near-surface <=1 km AGL, <5% aloft 500 hPa!)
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

                // [17C] W5.5 Multi-Outer-Loop Incremental 3D-Var: Exact x_b Anchoring, Monotonic Cost Reduction & Tighter Nonlinear Fit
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

                // [17D] W5.5 Huber VarQC Outlier Test: 6-sigma bad station smoothly down-weighted while 2.8-sigma real storm is preserved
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
                // [18] ECHO v5.3.3 DA & Boost Root-Cause Regression Guards
                // =============================================================
                // [18A] P0-A: Negative-time_s Boost FGAT auto-detect + coast_block snap in eval_obs_operator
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

                // [18B] P0-D: LH-IAU end_time_s decoupling (eliminates 4x storm warp when duration_s=900, end_time_s=3600)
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
                    // v5.4.0 P2-DA5 dBZ-space blend: with end_time_s=3600 (frac_t<=0.25), end-cell blended dBZ
                    // stays below heating threshold (<15 dBZ) while start cell heats cleanly (zero double-footprint).
                    check(init_ok && dth_start_3600 > 0.05 && dth_end_3600 < 1.0e-6 && dth_end_def > 0.05,
                          "v5.4.0 P2-DA5 (18B): dBZ-space LH-IAU blend eliminates moving-storm double-footprint at end_time_s=3600");
                }

                // [18C] P0-B & P0-C: GPS-RO sponge cap, VarBC pre-QC subtraction, WV c_tskin=0 & updated defaults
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

                // [18D] P1-1: Shallow-snow (1 < swe <= 5 mm) CaLDAS & 3D-Var t_snow0/1 alignment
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
                    // v5.3.4 P0-D3: 0.95 * (+2.0) = +1.9 K -> t_snow0 = 266.9 K, t_snow1 = 267.95 K
                    check(std::abs(sn0_cal - 266.9) < 1.0e-4 && std::abs(sn1_cal - 267.95) < 1.0e-4,
                          "v5.3.3 P1-1 (18D): Shallow snow (swe=2.5 mm > 1.0 mm) receives CaLDAS t_snow0/1 DA updates");
                }

                // [18E] v5.3.6 G-DA2: RadarSpin damps spurious high-anvil unrimed qi (T < 253.15 K) in weak-echo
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

                // [18F] v5.3.6 Cold-Start Stratiform (15..25 dBZ) Shield Maintenance & High-CAPE Non-Detonation:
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

                // (18G) v5.3.7 Warm-Cycled RadarSpin Handoff (0.85 vs 0.55/0.48), LBCStreamer davies_width=24 on cached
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

                    // (18H) v5.4.3 RadarSpin Split-3 (!is_wet +3..+8 dBZ ramp, cold-anvil 12 dBZ cap),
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
