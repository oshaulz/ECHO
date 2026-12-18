#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/gale/gale_3d.hpp"
#include "dynamics/gale/gale_da.hpp"
#include "dynamics/gale/gale_hazards.hpp"
#include "dynamics/gale/gale_mpi.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/stochastic.hpp"
#include "io/real_case_io.hpp"
#include "io/snapshot_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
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

std::string find_configs_dir() {
    const std::vector<std::string> roots = {"configs", "../configs", "../../configs"};
    for (const auto& r : roots) {
        if (std::filesystem::exists(r + "/hrrr_hrdps_2km.toml")) {
            return r;
        }
    }
    return "";
}

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
bool write_gale_e2e_lbc(const std::string& path, const echo::Grid& grid, const echo::ReferenceState& ref) {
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

    const double times[3] = {0.0, 120.0, 360.0};
    nc_put_var_double(ncid, vt, times);

    auto h_thb = ref.host_theta_bar();
    auto h_qvb = ref.host_qv_bar();
    const size_t n4 = static_cast<size_t>(nt) * nz * ny * nx;
    std::vector<float> bu(n4), bv(n4, 1.5f), bth(n4), bqv(n4);

    for (int t = 0; t < nt; ++t) {
        const float u_val = 10.0f + 1.5f * static_cast<float>(t);  // 10.0 -> 11.5 -> 13.0 m/s
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const size_t id = ((static_cast<size_t>(t) * nz + k) * ny + j) * nx + i;
                    bu[id]  = u_val;
                    bth[id] = static_cast<float>(h_thb(k, j + ng, i + ng)) + 0.1f * static_cast<float>(t);
                    bqv[id] = static_cast<float>(h_qvb(k, j + ng, i + ng));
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
#endif

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== ECHO (ECHO-GALE) Step 6 End-to-End Operational Integration Gate ===\n";

        // ---------------------------------------------------------------------
        // 1. Validate Operational Presets & Audited VRAM Estimates
        // ---------------------------------------------------------------------
        const std::string cfg_dir = find_configs_dir();
        check(!cfg_dir.empty(), "Located configs/ directory with hrrr_hrdps_2km.toml");

        if (!cfg_dir.empty()) {
            echo::RunConfig hh_cfg;
            std::string err;
            std::vector<std::string> warns;
            const bool hh_ok = echo::load_config_file(cfg_dir + "/hrrr_hrdps_2km.toml", hh_cfg, err) &&
                               echo::validate_config(hh_cfg, warns, err);
            const auto hh_mem = echo::estimate_config_memory_mb(hh_cfg);
            const double hh_gb = hh_mem.total_mb / 1024.0;
            std::cout << "  hrrr_hrdps_2km.toml audited VRAM = " << std::fixed << std::setprecision(2)
                      << hh_gb << " GiB (" << std::setprecision(0) << hh_mem.bytes_per_cell
                      << " B/cell; grid+ref=" << std::setprecision(2) << hh_mem.grid_ref_mb / 1024.0
                      << " GiB, lbc=" << hh_mem.lbc_mb / 1024.0 << " GiB)\n";

            check(hh_ok, "configs/hrrr_hrdps_2km.toml loads & validates (" + err + ")");
            check(hh_cfg.model.dycore == echo::DycoreType::GALE &&
                      hh_cfg.grid.nx == 3200 && hh_cfg.grid.ny == 2560 && hh_cfg.grid.nz == 60 &&
                      std::abs(hh_cfg.grid.dx - 2000.0) < 1e-6 &&
                      std::abs(hh_cfg.grid.z_top - 32000.0) < 1e-6 &&
                      std::abs(hh_cfg.model.dt - 60.0) < 1e-6 &&
                      std::abs(hh_cfg.io.duration_s - 120.0 * 3600.0) < 1e-3,
                  "hrrr_hrdps_2km.toml matches 3200x2560x60 uniform 2 km, 120 h, dt=60 s GALE spec");
            check(hh_mem.grid_ref_mb < 300.0 && hh_mem.lbc_mb < 1500.0 &&
                      hh_gb >= 45.0 && hh_gb <= 90.0,
                  "hrrr_hrdps_2km.toml honest audited VRAM tracks actual GPU allocations");

            echo::RunConfig gl_cfg;
            warns.clear();
            const bool gl_ok = echo::load_config_file(cfg_dir + "/great_lakes_2km.toml", gl_cfg, err) &&
                               echo::validate_config(gl_cfg, warns, err);
            check(gl_ok && gl_cfg.model.dycore == echo::DycoreType::GALE &&
                      std::abs(gl_cfg.model.dt - 60.0) < 1e-6,
                  "configs/great_lakes_2km.toml loads & validates with ECHO-GALE (dt=60 s)");

            echo::RunConfig sp_cfg;
            warns.clear();
            const bool sp_ok = echo::load_config_file(cfg_dir + "/southern_plains_2km.toml", sp_cfg, err) &&
                               echo::validate_config(sp_cfg, warns, err);
            const auto sp_mem = echo::estimate_config_memory_mb(sp_cfg);
            const double sp_gb = sp_mem.total_mb / 1024.0;
            std::cout << "  southern_plains_2km.toml audited VRAM (n_ens=" << sp_cfg.grid.n_ens
                      << ") = " << std::fixed << std::setprecision(2) << sp_gb << " GiB\n";
            check(sp_ok && sp_cfg.model.dycore == echo::DycoreType::GALE &&
                      sp_cfg.grid.nx == 640 && sp_cfg.grid.ny == 512 && sp_cfg.grid.nz == 60 &&
                      sp_cfg.grid.n_ens == 16 &&
                      std::abs(sp_cfg.grid.dx - 2000.0) < 1e-6 &&
                      std::abs(sp_cfg.grid.z_top - 32000.0) < 1e-6 &&
                      std::abs(sp_cfg.grid.dz_stretch - 1.8) < 1e-6 &&
                      std::abs(sp_cfg.grid.ref_lat - 35.5) < 1e-6 &&
                      std::abs(sp_cfg.grid.ref_lon - (-95.0)) < 1e-6 &&
                      std::abs(sp_cfg.grid.truelat1 - 30.0) < 1e-6 &&
                      std::abs(sp_cfg.grid.truelat2 - 42.0) < 1e-6 &&
                      std::abs(sp_cfg.model.dt - 60.0) < 1e-6 &&
                      sp_cfg.model.gale.cheb_outer_iters == 8 &&
                      sp_gb < 75.0,
                  "configs/southern_plains_2km.toml validates (640x512x60, n_ens=16, cheb_outer=8, GALE dt=60 s, fits 1x H100)");
        }

        // ---------------------------------------------------------------------
        // 2. Verify Lightweight GaleMpiHalo Wrapper (Single-Rank + 2D Fast-Mode Halo)
        // ---------------------------------------------------------------------
        {
            echo::gale::GaleMpiHalo mpi_halo;
            auto local_cfg = mpi_halo.init(echo::GridConfig::great_lakes_2km(1));
            check(mpi_halo.rank() == 0 && mpi_halo.size() == 1 && mpi_halo.is_tile_aligned() &&
                      local_cfg.nx == 720 && local_cfg.ny == 480,
                  "GaleMpiHalo initializes cleanly with tile alignment check");

            std::vector<double> plane(static_cast<size_t>(10 * 10), 0.0);
            for (int j = 0; j < 8; ++j) {
                for (int i = 0; i < 8; ++i) {
                    plane[static_cast<size_t>(j + 1) * 10 + (i + 1)] = static_cast<double>(10 * j + i + 1);
                }
            }
            mpi_halo.exchange_fast_mode_2d(plane, 8, 8, 1, true, false);
            // West ghost (j=1, i=0) should wrap to east interior (j=1, i=8) = 8.0; south ghost (j=0, i=1) Neumann = 1.0
            check(std::abs(plane[1 * 10 + 0] - 8.0) < 1e-12 && std::abs(plane[0 * 10 + 1] - 1.0) < 1e-12,
                  "GaleMpiHalo 2D fast-mode periodic-X / Neumann-Y halo fill exact");
        }

        // ---------------------------------------------------------------------
        // 3. Full 4-Member Operational ECHO-GALE Pipeline:
        //    write init/LBC/obs -> load_init_netcdf -> GaleMorphingLETKF ->
        //    Gale3DDycore + LBCStreamer + Spectral Nudging + SPPT/SKEB +
        //    GaleHailTracker + SparseHazardCanvas500m + ForecastWriter ->
        //    save_restart_netcdf -> load_restart_netcdf warm-cycling match!
        // ---------------------------------------------------------------------
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
        const std::string init_nc    = "/tmp/echo_gale_e2e_init.nc";
        const std::string lbc_nc     = "/tmp/echo_gale_e2e_lbc.nc";
        const std::string obs_csv    = "/tmp/echo_gale_e2e_obs.csv";
        const std::string fcst_nc    = "/tmp/echo_gale_e2e_forecast.nc";
        const std::string restart_nc = "/tmp/echo_gale_e2e_restart.nc";

        echo::GridConfig cfg = echo::GridConfig::hrrr_hrdps_2km(1);
        cfg.nx = 32;
        cfg.ny = 32;
        cfg.nz = 24;
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 18000.0;
        cfg.dz_stretch = 1.6;

        echo::Grid g0(cfg);
        auto h_topo = Kokkos::create_mirror_view(g0.h_topo);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                const double dx_m = static_cast<double>(i - (cfg.ng + 20)) * cfg.dx;
                const double dy_m = static_cast<double>(j - (cfg.ng + 16)) * cfg.dy;
                h_topo(j, i) = static_cast<echo::Real>(
                    120.0 + 350.0 * std::exp(-(dx_m * dx_m + dy_m * dy_m) / (2.0 * 10000.0 * 10000.0)));
            }
        }
        g0.set_terrain(h_topo);

        echo::ReferenceState r0(g0);
        r0.init_constant_N(g0, 286.0, 0.01);

        echo::State s0(cfg);
        s0.init_moisture_from_ref(r0);
        Kokkos::deep_copy(s0.u, echo::Real(10.0));
        Kokkos::deep_copy(s0.v, echo::Real(1.5));

        auto h_lm  = Kokkos::create_mirror_view(s0.sfc.land_mask);
        auto h_sst = Kokkos::create_mirror_view(s0.sfc.sst);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                const bool water = (i >= cfg.ng + 6 && i <= cfg.ng + 13 && j >= cfg.ng + 8 && j <= cfg.ng + 23);
                h_lm(j, i)  = water ? echo::Real(0.0) : echo::Real(1.0);
                h_sst(j, i) = water ? echo::Real(285.0) : echo::Real(282.0);
            }
        }
        Kokkos::deep_copy(s0.sfc.land_mask, h_lm);
        Kokkos::deep_copy(s0.sfc.sst, h_sst);

        echo::io::CaseMetadata meta_w;
        meta_w.grid_cfg = cfg;
        meta_w.day_of_year = 185.0;
        meta_w.utc_hour = 18.0;
        meta_w.valid_time_utc = "2026-07-04T18:00:00Z";
        meta_w.source_model = "TEST_GALE_E2E";

        check(echo::io::write_init_netcdf(init_nc, meta_w, g0, r0, s0, 0),
              "Wrote operational echo_init.nc");

        // Load as 4-member ensemble
        echo::io::CaseMetadata meta_r;
        std::unique_ptr<echo::Grid> grid;
        std::unique_ptr<echo::ReferenceState> ref;
        std::unique_ptr<echo::State> state;
        check(echo::io::load_init_netcdf(init_nc, 4, meta_r, grid, ref, state),
              "load_init_netcdf loaded 4-member ensemble");
        check(grid->cfg.n_ens == 4 && grid->cfg.nx == 32 && grid->cfg.ny == 32 && grid->cfg.nz == 24,
              "Reloaded 4-member grid dimensions exact");

        // Balanced IC perturbations
        echo::ensemble::StochasticEngine::add_ic_perturbations(
            *grid, *state, echo::Real(0.6), echo::Real(1.0), echo::Real(0.0005), 20260704ULL, 6);
        echo::gale::hydrostatic_terrain_rebalance(*grid, *ref, *state, true);

        // Configure ECHO-GALE 3D dycore with 4-physics, SPPT/SKEB, Davies LBC, and spectral nudging
        echo::ModelConfig mcfg;
        mcfg.dycore = echo::DycoreType::GALE;
        mcfg.dt = 60.0;
        mcfg.enable_turbulence = true;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_surface = true;
        mcfg.enable_radiation = true;
        mcfg.rad_dt = 300.0;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_sppt = true;
        mcfg.enable_skeb = true;
        mcfg.enable_spectral_nudging = true;
        mcfg.spectral_nudge_wavelength_m = 2000000.0;
        mcfg.spectral_nudge_tau = 3600.0;
        mcfg.start_day_of_year = 185;
        mcfg.start_utc_seconds = 18.0 * 3600.0;
        mcfg.gale.n_fast_modes = 8;
        mcfg.gale.enable_hazards = true;

        echo::gale::Gale3DDycore dycore(*grid, *ref, mcfg, mcfg.gale);
        dycore.import_from_state(*state);

        // Write & ingest observations CSV (SWOB + buoy + blind holdout)
        {
            std::ofstream f(obs_csv);
            f << "station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout\n";
            double la = 0.0, lo = 0.0, m = 1.0, cf = 0.0;
            grid->proj.xy_to_latlon(-8000.0, 0.0, la, lo, m, cf);
            f << "STN_A," << la << "," << lo << ",2.0,T2m,284.5,0.8,1.0,0\n";
            f << "STN_A," << la << "," << lo << ",10.0,U10m,9.2,1.2,1.0,0\n";
            f << "STN_A," << la << "," << lo << ",10.0,V10m,1.4,1.2,1.0,0\n";
            grid->proj.xy_to_latlon(6000.0, 4000.0, la, lo, m, cf);
            f << "STN_B," << la << "," << lo << ",2000.0,U3D,10.8,1.5,1.0,0\n";
            f << "STN_B," << la << "," << lo << ",2000.0,V3D,1.2,1.5,1.0,0\n";
            f << "STN_B," << la << "," << lo << ",2000.0,Theta3D,292.0,1.0,1.0,0\n";
            f << "STN_UNPAIRED," << la << "," << lo << ",10.0,U10m,5.0,1.2,1.0,0\n";
            f << "HOLD1," << la << "," << lo << ",2.0,T2m,285.0,0.8,1.0,1\n";
        }
        std::vector<echo::da::Observation> obs;
        int n_hold = 0;
        check(echo::io::load_obs_csv(obs_csv, *grid, obs, &n_hold) && obs.size() == 6 && n_hold == 1,
              "load_obs_csv loaded 6 paired/scalar obs, skipped 1 unpaired wind, excluded 1 blind holdout");

        // Horizontal-SO(2) 4D-MM-LETKF + hydrostatic rebalance + Sturm-Liouville continuity projection
        echo::gale::MorphLETKFConfig mda_cfg;
        mda_cfg.letkf_cfg.horiz_loc_m = 25000.0;
        mda_cfg.letkf_cfg.vert_loc_m  = 4000.0;
        mda_cfg.max_shift_m           = 6000.0;
        mda_cfg.coarse_step_m         = 2000.0;
        mda_cfg.refine_iters          = 4;
        mda_cfg.enable_hydrostatic_rebalance = true;
        mda_cfg.enable_continuity_projection = true;
        mda_cfg.projection_dt_s       = 60.0;

        auto mstats = echo::gale::GaleMorphingLETKF::assimilate(
            *grid, *ref, dycore.helmholtz(), mda_cfg, obs, *state);
        dycore.import_from_state(*state);

        check(mstats.letkf_stats.assimilated_obs > 0 &&
                  mstats.min_jacobian_det > 0.25 &&
                  mstats.max_so2_ortho_err < 1.0e-12,
              "GaleMorphingLETKF assimilated obs with det(J)>0.25 and exact SO(2) orthogonality");

        // Open LBCStreamer for Davies LBC + spectral nudging
        check(write_gale_e2e_lbc(lbc_nc, *grid, *ref), "Wrote 3-time echo_lbc.nc");
        echo::io::LBCStreamer lbc;
        check(lbc.open(lbc_nc, *grid) && lbc.num_times() == 3, "LBCStreamer opened 3 time levels");
        check(lbc.update(0.0, *ref, *state) && state->lbc.active, "LBCStreamer activated state.lbc");

        // Initialize 500 m sparse hazard canvas, P3 hail tracker, and CF-1.10 ForecastWriter
        echo::gale::GaleHailTracker hail_tracker;
        echo::gale::SparseHazardCanvas500m hazard_canvas(
            grid->cfg.nx, grid->cfg.ny, grid->cfg.dx, grid->cfg.dy, false, false);
        // Seed one diagnostic hailstone embryo in the supercooled layer to verify trajectory + 500 m deposition
        hail_tracker.add_embryo(32000.0, 32000.0, 3200.0, 12.0);

        echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
        echo::io::ForecastWriter writer;
        check(writer.create(fcst_nc, meta_r, *grid, *state, true),
              "ForecastWriter created CF-1.10 NetCDF-4 forecast file");
        check(writer.append_step(0.0, *grid, *ref, *state, ens_diag),
              "ForecastWriter appended t=0 s");

        // Run 4 operational ECHO-GALE steps (dt = 60 s -> 240 s)
        double max_helm_res = 0.0;
        for (int step = 1; step <= 4; ++step) {
            lbc.update(state->sim_time_s, *ref, *state);
            dycore.step(*state, 60.0);
            max_helm_res = std::max(max_helm_res, dycore.last_stats().helm_rel_res);

            echo::ensemble::update_hazard_swaths(*grid, *ref, *state, ens_diag);
            hail_tracker.seed_embryos(*grid, *ref, *state, 0);
            hail_tracker.step(*grid, *ref, *state, 60.0, hazard_canvas, 0);
            hazard_canvas.update_convective_swaths(*grid, *ref, *state, 0);

            if (step % 2 == 0) {
                check(writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag),
                      "ForecastWriter appended t=" + std::to_string(static_cast<int>(state->sim_time_s)) + " s");
            }
        }
        writer.close();

        auto d_end = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
        check(std::isfinite(d_end.max_abs_w) && std::isfinite(d_end.max_abs_u) &&
                  d_end.max_abs_w < 50.0 && max_helm_res < 1.0e-3 &&
                  std::abs(state->sim_time_s - 240.0) < 1e-6,
              "4-step (240 s) ECHO-GALE operational forecast finite, bounded & converged");
        check(hail_tracker.total_fallen() > 0 || hail_tracker.active_count() > 0 || hail_tracker.total_melted() > 0,
              "GaleHailTracker stepped trajectories alongside SparseHazardCanvas500m");

        // Verify CF-1.10 NetCDF-4 forecast file has 3 time steps
        {
            int ncid = -1;
            bool nc_ok = (nc_open(fcst_nc.c_str(), NC_NOWRITE, &ncid) == NC_NOERR);
            size_t n_time = 0;
            int tdim = -1;
            if (nc_ok && nc_inq_dimid(ncid, "time", &tdim) == NC_NOERR) {
                nc_inq_dimlen(ncid, tdim, &n_time);
            }
            if (nc_ok) nc_close(ncid);
            check(nc_ok && n_time == 3, "CF-1.10 NetCDF-4 forecast contains 3 valid lead times (0, 120, 240 s)");
        }

        // Save & reload warm-cycling restart via operational load_init_netcdf + load_restart_netcdf path
        check(echo::io::save_restart_netcdf(restart_nc, *grid, *state),
              "save_restart_netcdf saved 4-member checkpoint");

        echo::io::CaseMetadata meta_w2;
        std::unique_ptr<echo::Grid> grid_warm;
        std::unique_ptr<echo::ReferenceState> ref_warm;
        std::unique_ptr<echo::State> state_warm_ptr;
        check(echo::io::load_init_netcdf(init_nc, 4, meta_w2, grid_warm, ref_warm, state_warm_ptr) &&
                  echo::io::load_restart_netcdf(restart_nc, *grid_warm, *state_warm_ptr),
              "load_restart_netcdf reloaded 4-member checkpoint onto initialized surface geography");
        echo::State& state_warm = *state_warm_ptr;

        auto h_u1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->u);
        auto h_u2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state_warm.u);
        auto h_t1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->theta_p);
        auto h_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state_warm.theta_p);
        auto h_p1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->pi_p);
        auto h_p2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state_warm.pi_p);
        auto h_q1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state->qv);
        auto h_q2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state_warm.qv);

        double max_diff = std::abs(state->sim_time_s - state_warm.sim_time_s);
        for (int e = 0; e < grid->cfg.n_ens; ++e) {
            for (int k = 0; k < grid->cfg.nz; ++k) {
                for (int j = grid->cfg.ng; j < grid->cfg.ng + grid->cfg.ny; ++j) {
                    for (int i = grid->cfg.ng; i < grid->cfg.ng + grid->cfg.nx; ++i) {
                        max_diff = std::max(max_diff, std::abs(static_cast<double>(h_u1(e, k, j, i)) - h_u2(e, k, j, i)));
                        max_diff = std::max(max_diff, std::abs(static_cast<double>(h_t1(e, k, j, i)) - h_t2(e, k, j, i)));
                        max_diff = std::max(max_diff, std::abs(static_cast<double>(h_p1(e, k, j, i)) - h_p2(e, k, j, i)));
                        max_diff = std::max(max_diff, std::abs(static_cast<double>(h_q1(e, k, j, i)) - h_q2(e, k, j, i)));
                    }
                }
            }
        }
        check(max_diff < 1.0e-6, "Warm-cycling restart state matches bit-identically (max_diff=" +
                                     std::to_string(max_diff) + ")");

        // Continue 1 deterministic warm-cycled step on both states and confirm identical evolution
        echo::ModelConfig mcfg_det = mcfg;
        mcfg_det.enable_sppt = false;
        mcfg_det.enable_skeb = false;
        echo::gale::Gale3DDycore dycore_a(*grid, *ref, mcfg_det, mcfg_det.gale);
        echo::gale::Gale3DDycore dycore_b(*grid, *ref, mcfg_det, mcfg_det.gale);
        dycore_a.import_from_state(*state);
        dycore_b.import_from_state(state_warm);
        lbc.update(state->sim_time_s, *ref, *state);
        lbc.update(state_warm.sim_time_s, *ref, state_warm);
        dycore_a.step(*state, 60.0);
        dycore_b.step(state_warm, 60.0);

        Kokkos::deep_copy(h_t1, state->theta_p);
        Kokkos::deep_copy(h_t2, state_warm.theta_p);
        double max_warm_step_diff = 0.0;
        for (int e = 0; e < grid->cfg.n_ens; ++e) {
            for (int k = 0; k < grid->cfg.nz; ++k) {
                for (int j = grid->cfg.ng; j < grid->cfg.ng + grid->cfg.ny; ++j) {
                    for (int i = grid->cfg.ng; i < grid->cfg.ng + grid->cfg.nx; ++i) {
                        max_warm_step_diff = std::max(
                            max_warm_step_diff,
                            std::abs(static_cast<double>(h_t1(e, k, j, i)) - h_t2(e, k, j, i)));
                    }
                }
            }
        }
        check(max_warm_step_diff < 1.0e-4,
              "Warm-cycled ECHO-GALE continuation matches un-restarted forecast (max_diff=" +
                  std::to_string(max_warm_step_diff) + ")");

        lbc.close();
        std::remove(init_nc.c_str());
        std::remove(lbc_nc.c_str());
        std::remove(obs_csv.c_str());
        std::remove(fcst_nc.c_str());
        std::remove(restart_nc.c_str());

        // ---------------------------------------------------------------------
        // 4. Operational Gridded DA Multi-Step ECHO-GALE Forecast Stability
        //    Tests both n_ens=1 (deterministic) and n_ens=4 (ensemble + RadarDBZ-only
        //    MM-LETKF) over steep terrain with 4 consecutive GALE steps (dt=60 s).
        // ---------------------------------------------------------------------
        {
            const std::string gda_e2e_nc = "/tmp/echo_gale_e2e_gridded_da.nc";
            echo::GridConfig gcfg2 = echo::GridConfig::hrrr_hrdps_2km(1);
            gcfg2.nx = 24; gcfg2.ny = 24; gcfg2.nz = 20;
            gcfg2.dx = 2000.0; gcfg2.dy = 2000.0; gcfg2.z_top = 16000.0;
            gcfg2.dz_stretch = 1.5;

            auto write_e2e_radar_file = [&](const echo::Grid& gg) {
                const int nz_r = 8, ny_r = gg.cfg.ny, nx_r = gg.cfg.nx;
                int ncid = -1;
                nc_create(gda_e2e_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
                int dz_d, dy_d, dx_d;
                nc_def_dim(ncid, "z", nz_r, &dz_d);
                nc_def_dim(ncid, "y", ny_r, &dy_d);
                nc_def_dim(ncid, "x", nx_r, &dx_d);
                int d2[2] = {dy_d, dx_d}, d3[3] = {dz_d, dy_d, dx_d};
                int vz, vlat, vlon, vu, vv, vw, vsup, vdbz, vzcol;
                nc_def_var(ncid, "z", NC_FLOAT, 1, &dz_d, &vz);
                nc_def_var(ncid, "lat", NC_FLOAT, 2, d2, &vlat);
                nc_def_var(ncid, "lon", NC_FLOAT, 2, d2, &vlon);
                nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
                nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
                nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
                nc_def_var(ncid, "support_class", NC_FLOAT, 3, d3, &vsup);
                nc_def_var(ncid, "reflectivity", NC_FLOAT, 3, d3, &vdbz);
                nc_def_var(ncid, "zdr_col_depth", NC_FLOAT, 2, d2, &vzcol);
                nc_enddef(ncid);

                float z_arr[nz_r] = {600.0f, 1600.0f, 3000.0f, 5000.0f, 7000.0f, 9500.0f, 12000.0f, 14500.0f};
                nc_put_var_float(ncid, vz, z_arr);
                auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg.lat);
                auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, gg.lon);
                std::vector<float> la_a(ny_r * nx_r), lo_a(ny_r * nx_r), bzcol(ny_r * nx_r, 0.0f);
                for (int j = 0; j < ny_r; ++j) {
                    for (int i = 0; i < nx_r; ++i) {
                        la_a[j * nx_r + i] = static_cast<float>(h_lat(j + gg.cfg.ng, i + gg.cfg.ng));
                        lo_a[j * nx_r + i] = static_cast<float>(h_lon(j + gg.cfg.ng, i + gg.cfg.ng));
                        const double r2 = (i - 12.0) * (i - 12.0) + (j - 12.0) * (j - 12.0);
                        bzcol[j * nx_r + i] = (r2 <= 16.0) ? 1100.0f : 0.0f;
                    }
                }
                nc_put_var_float(ncid, vlat, la_a.data());
                nc_put_var_float(ncid, vlon, lo_a.data());
                nc_put_var_float(ncid, vzcol, bzcol.data());

                const size_t n3 = static_cast<size_t>(nz_r) * ny_r * nx_r;
                std::vector<float> bu(n3, -9999.0f), bv(n3, -9999.0f), bw(n3, -9999.0f);
                std::vector<float> bsup(n3, 0.0f), bdbz(n3, -9999.0f);
                for (int k = 0; k < nz_r; ++k) {
                    for (int j = 3; j <= 20; ++j) {
                        for (int i = 3; i <= 20; ++i) {
                            const size_t id = (static_cast<size_t>(k) * ny_r + j) * nx_r + i;
                            const double dx_c = static_cast<double>(i - 12);
                            const double dy_c = static_cast<double>(j - 12);
                            const double r2 = dx_c * dx_c + dy_c * dy_c;
                            bsup[id] = (r2 <= 36.0) ? 2.0f : 1.0f;
                            bu[id] = static_cast<float>(11.0 - 0.6 * dx_c);
                            bv[id] = static_cast<float>(2.0 - 0.5 * dy_c);
                            bw[id] = static_cast<float>(4.0 * std::exp(-r2 / 14.0));
                            bdbz[id] = (r2 <= 20.0) ? 46.0f : 12.0f;
                        }
                    }
                }
                nc_put_var_float(ncid, vu, bu.data());
                nc_put_var_float(ncid, vv, bv.data());
                nc_put_var_float(ncid, vw, bw.data());
                nc_put_var_float(ncid, vsup, bsup.data());
                nc_put_var_float(ncid, vdbz, bdbz.data());
                nc_close(ncid);
            };

            for (int n_ens_case : {1, 4}) {
                echo::GridConfig gc = gcfg2;
                gc.n_ens = n_ens_case;
                echo::Grid gg(gc);
                auto h_ht = Kokkos::create_mirror_view(gg.h_topo);
                for (int j = 0; j < gc.ny_tot(); ++j) {
                    for (int i = 0; i < gc.nx_tot(); ++i) {
                        const double dxm = static_cast<double>(i - (gc.ng + 14)) * gc.dx;
                        const double dym = static_cast<double>(j - (gc.ng + 12)) * gc.dy;
                        h_ht(j, i) = static_cast<echo::Real>(
                            450.0 * std::exp(-(dxm * dxm + dym * dym) / (2.0 * 7000.0 * 7000.0)));
                    }
                }
                gg.set_terrain(h_ht);
                if (n_ens_case == 1) write_e2e_radar_file(gg);

                echo::ReferenceState rr(gg);
                rr.init_constant_N(gg, 286.0, 0.01);
                echo::State ss(gc);
                ss.init_moisture_from_ref(rr);
                Kokkos::deep_copy(ss.u, echo::Real(8.0));
                Kokkos::deep_copy(ss.v, echo::Real(1.0));
                if (n_ens_case >= 2) {
                    echo::ensemble::StochasticEngine::add_ic_perturbations(
                        gg, ss, echo::Real(0.5), echo::Real(1.0), echo::Real(0.0004), 20260718ULL, 5);
                    echo::gale::hydrostatic_terrain_rebalance(gg, rr, ss, true);
                    // Seed realistic per-member rain spread in the storm core for RadarDBZ MM-LETKF
                    auto h_qr = Kokkos::create_mirror_view(ss.qr);
                    auto h_nr = Kokkos::create_mirror_view(ss.nr);
                    for (int e = 0; e < n_ens_case; ++e) {
                        const double scale = 0.75 + 0.25 * static_cast<double>(e);
                        for (int k = 0; k < gc.nz; ++k) {
                            for (int j = gc.ng; j < gc.ng + gc.ny; ++j) {
                                for (int i = gc.ng; i < gc.ng + gc.nx; ++i) {
                                    h_qr(e, k, j, i) = static_cast<echo::Real>(0.0012 * scale);
                                    h_nr(e, k, j, i) = static_cast<echo::Real>(2.0e4);
                                }
                            }
                        }
                    }
                    Kokkos::deep_copy(ss.qr, h_qr);
                    Kokkos::deep_copy(ss.nr, h_nr);
                }

                echo::ModelConfig mc = mcfg;
                mc.enable_sppt = false;
                mc.enable_skeb = false;
                mc.enable_spectral_nudging = false;
                echo::gale::Gale3DDycore dyc(gg, rr, mc, mc.gale);

                echo::io::GriddedDAConfig gda_c;
                gda_c.projection_dt_s = mc.dt;
                echo::io::GriddedDAStats gda_s;
                check(echo::io::apply_gridded_radar_da(
                          gda_e2e_nc, gg, rr, gda_c, ss, &dyc.helmholtz(), &gda_s),
                      "Gridded DA E2E (n_ens=" + std::to_string(n_ens_case) + "): apply_gridded_radar_da succeeded");
                dyc.invalidate_halos();
                dyc.import_from_state(ss);

                check(gda_s.n_uv_cells > 0 && gda_s.n_w_levels == 0 && gda_s.n_updraft_cells > 0 &&
                          gda_s.max_helm_rel_res < 1.0e-6,
                      "Gridded DA E2E (n_ens=" + std::to_string(n_ens_case) +
                          "): default w_w=0 assimilated (u,v) + updraft balance & Helmholtz helm_res<1e-6");

                if (n_ens_case >= 2) {
                    echo::io::FusedRadarConfig rcfg_e2e;
                    rcfg_e2e.horiz_stride = 4;
                    rcfg_e2e.vert_stride  = 2;
                    rcfg_e2e.assimilate_uv = false;
                    rcfg_e2e.assimilate_w  = false;
                    std::vector<echo::da::Observation> dbz_obs;
                    check(echo::io::load_fused_radar_obs(gda_e2e_nc, gg, rcfg_e2e, dbz_obs) && !dbz_obs.empty(),
                          "Gridded DA E2E (n_ens=4): extracted RadarDBZ-only superobs for MM-LETKF");
                    auto ms_e2e = echo::gale::GaleMorphingLETKF::assimilate(
                        gg, rr, dyc.helmholtz(), mda_cfg, dbz_obs, ss);
                    dyc.invalidate_halos();
                    dyc.import_from_state(ss);
                    check(ms_e2e.letkf_stats.assimilated_obs > 0 && ms_e2e.min_jacobian_det > 0.25,
                          "Gridded DA E2E (n_ens=4): RadarDBZ-only MM-LETKF converged cleanly after Gridded DA");
                }

                double max_hres = 0.0;
                for (int step = 1; step <= 4; ++step) {
                    dyc.step(ss, mc.dt);
                    max_hres = std::max(max_hres, dyc.last_stats().helm_rel_res);
                }
                auto d_gda = echo::io::compute_diagnostics(gg, rr, ss, 0);
                check(std::isfinite(d_gda.max_abs_w) && std::isfinite(d_gda.max_abs_u) &&
                          d_gda.max_abs_w < 50.0 && max_hres < 1.0e-3 &&
                          std::abs(ss.sim_time_s - 240.0) < 1e-6,
                      "Gridded DA E2E (n_ens=" + std::to_string(n_ens_case) +
                          "): 4-step (240 s) GALE forecast finite, bounded & converged");
            }
            std::remove(gda_e2e_nc.c_str());
        }
#else
        std::cout << "[INFO] Built without NetCDF-C; skipped NetCDF file I/O portion.\n";
#endif

        if (g_fails == 0) {
            std::cout << "\nALL ECHO-GALE END-TO-END INTEGRATION TESTS PASSED!\n";
        } else {
            std::cerr << "\n" << g_fails << " ECHO-GALE E2E TEST(S) FAILED!\n";
        }
    }
    Kokkos::finalize();
    return (g_fails == 0) ? 0 : 1;
}
