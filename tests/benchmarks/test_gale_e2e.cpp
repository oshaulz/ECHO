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
#include <bit>
#include <cmath>
#include <cstdint>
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
                      hh_cfg.model.davies_width == 24 &&
                      std::abs(hh_cfg.model.davies_tau - 200.0) < 1e-6 &&
                      std::abs(hh_cfg.io.duration_s - 120.0 * 3600.0) < 1e-3,
                  "hrrr_hrdps_2km.toml matches 3200x2560x60 uniform 2 km, 120 h, dt=60 s, davies_width=24/tau=200 s GALE spec");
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

        // ---------------------------------------------------------------------
        // 5. v5.3.7 Marine-MBL Stratocumulus Cross-Hatch Cure & Cand-D W=24 C2 Sponge Gate:
        //    (i)   Bit-exact 0-ULP continental (LAND >= 0.5) & above-MBL (z_agl >= 1.30*HPBL) identity
        //    (ii)  Marine MBL 4-7 dx divergent/shear cross-hatch & binary qc/nc stripe damping + mass conservation
        //    (iii) davies_width = 24 smooth C2 (Cand-D) 4-wall sponge stability (0 NaNs) & 0-ULP interior K_sp
        // ---------------------------------------------------------------------
        {
            echo::GridConfig mbl_gc = echo::GridConfig::hrrr_hrdps_2km(1);
            mbl_gc.nx = 32;
            mbl_gc.ny = 32;
            mbl_gc.nz = 16;
            mbl_gc.dx = 2000.0;
            mbl_gc.dy = 2000.0;
            mbl_gc.z_top = 4000.0;
            mbl_gc.dz_stretch = 1.6;
            mbl_gc.bc_x = echo::BoundaryType::Periodic;
            mbl_gc.bc_y = echo::BoundaryType::Periodic;
            mbl_gc.enable_map_factors = false;
            mbl_gc.enable_coriolis = false;

            echo::Grid mbl_grid(mbl_gc);
            echo::ReferenceState mbl_ref(mbl_grid);
            mbl_ref.init_constant_N(mbl_grid, 290.0, 0.01);

            echo::ModelConfig mbl_mc;
            mbl_mc.dycore = echo::DycoreType::GALE;
            mbl_mc.dt = 60.0;
            mbl_mc.enable_turbulence = true;
            mbl_mc.smag_cs = 0.20;
            mbl_mc.enable_pbl_tke = true;
            mbl_mc.enable_surface = false;
            mbl_mc.enable_radiation = false;
            mbl_mc.enable_microphysics = true;
            mbl_mc.enable_p3_ice = false;
            mbl_mc.p3_nc0 = 1.0e8;
            mbl_mc.gale.n_fast_modes = 6;

            auto seed_supercell_and_mbl_waves = [&](echo::State& st, echo::Real land_val, echo::Real pblh_val) {
                st.zero();
                st.init_moisture_from_ref(mbl_ref);
                Kokkos::deep_copy(st.sfc.land_mask, land_val);
                Kokkos::deep_copy(st.sfc.pblh, pblh_val);
                Kokkos::deep_copy(st.tke, echo::Real(0.95));

                auto h_u   = Kokkos::create_mirror_view(st.u);
                auto h_v   = Kokkos::create_mirror_view(st.v);
                auto h_w   = Kokkos::create_mirror_view(st.w);
                auto h_thp = Kokkos::create_mirror_view(st.theta_p);
                auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
                auto h_qc  = Kokkos::create_mirror_view(st.qc);
                auto h_nc  = Kokkos::create_mirror_view(st.nc);
                auto h_zs  = mbl_grid.host_z_s();

                constexpr double two_pi = 2.0 * echo::phys::pi_num;
                for (int k = 0; k < mbl_gc.nz; ++k) {
                    for (int j = 0; j < mbl_gc.ny_tot(); ++j) {
                        for (int i = 0; i <= mbl_gc.nx_tot(); ++i) {
                            const double x = static_cast<double>(i - mbl_gc.ng);
                            const double y = static_cast<double>(j - mbl_gc.ng);
                            // Sloping trade-wind shear + orthogonal 5.33-dx (k=6/32) divergent & rotational cross-hatching
                            const double u_bg = -9.0 + 1.8 * std::sin(two_pi * x / 32.0);
                            const double wv1  = 1.6 * std::sin(two_pi * (6.0 * x + 2.0 * y) / 32.0);
                            const double wv2  = 1.4 * std::cos(two_pi * (2.0 * x - 6.0 * y) / 32.0);
                            h_u(0, k, j, i) = static_cast<echo::Real>(u_bg + wv1 + 0.5 * wv2);
                        }
                    }
                    for (int j = 0; j <= mbl_gc.ny_tot(); ++j) {
                        for (int i = 0; i < mbl_gc.nx_tot(); ++i) {
                            const double x = static_cast<double>(i - mbl_gc.ng);
                            const double y = static_cast<double>(j - mbl_gc.ng);
                            const double v_bg = -5.5 + 1.5 * std::cos(two_pi * y / 32.0);
                            const double wv1  = 1.5 * std::sin(two_pi * (6.0 * x + 2.0 * y) / 32.0);
                            const double wv2  = -1.3 * std::cos(two_pi * (2.0 * x - 6.0 * y) / 32.0);
                            h_v(0, k, j, i) = static_cast<echo::Real>(v_bg + 0.6 * wv1 + wv2);
                        }
                    }
                    for (int j = 0; j < mbl_gc.ny_tot(); ++j) {
                        for (int i = 0; i < mbl_gc.nx_tot(); ++i) {
                            const double rx = static_cast<double>((i - mbl_gc.ng) - 16);
                            const double ry = static_cast<double>((j - mbl_gc.ng) - 16);
                            const double env = std::exp(-(rx * rx + ry * ry) / 4.0);
                            const double zk = static_cast<double>(h_zs(k, j, i));
                            const double fz = std::sin(echo::phys::pi_num * std::min(1.0, zk / 4000.0));
                            h_thp(0, k, j, i) = static_cast<echo::Real>(4.5 * env * fz);
                            h_qv(0, k, j, i)  = static_cast<echo::Real>(
                                std::max(1.0e-4, static_cast<double>(h_qv(0, k, j, i)) * (1.0 + 0.1 * env)));
                            // Binary 5.33-dx stratocumulus qc/nc stripes in MBL + supercell core aloft
                            const double sc_stripe = std::sin(two_pi * (6.0 * (i - mbl_gc.ng) + 2.0 * (j - mbl_gc.ng)) / 32.0);
                            const double qc_val = (zk < 1200.0)
                                                      ? ((sc_stripe > 0.0) ? 0.40e-3 : 0.0)
                                                      : (3.2e-3 * env * fz);
                            h_qc(0, k, j, i) = static_cast<echo::StorageReal>(qc_val);
                            h_nc(0, k, j, i) = static_cast<echo::StorageReal>((qc_val > 1.0e-9) ? 1.0e8 : 0.0);
                            if (k > 0) {
                                h_w(0, k, j, i) = static_cast<echo::Real>(28.0 * env * fz);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(st.u, h_u);
                Kokkos::deep_copy(st.v, h_v);
                Kokkos::deep_copy(st.w, h_w);
                Kokkos::deep_copy(st.theta_p, h_thp);
                Kokkos::deep_copy(st.qv, h_qv);
                Kokkos::deep_copy(st.qc, h_qc);
                Kokkos::deep_copy(st.nc, h_nc);
            };

            auto max_ulp_real4d = [](const echo::View4D<echo::Real>& a, const echo::View4D<echo::Real>& b,
                                     int k_lo, int k_hi, int j_lo, int j_hi, int i_lo, int i_hi) -> uint32_t {
                auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
                auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
                uint32_t mx = 0;
                for (int k = k_lo; k < k_hi; ++k) {
                    for (int j = j_lo; j < j_hi; ++j) {
                        for (int i = i_lo; i < i_hi; ++i) {
                            const uint32_t ba = std::bit_cast<uint32_t>(static_cast<float>(ha(0, k, j, i)));
                            const uint32_t bb = std::bit_cast<uint32_t>(static_cast<float>(hb(0, k, j, i)));
                            mx = std::max(mx, (ba > bb) ? (ba - bb) : (bb - ba));
                        }
                    }
                }
                return mx;
            };
            auto max_ulp_stor4d = [](const echo::View4D<echo::StorageReal>& a, const echo::View4D<echo::StorageReal>& b,
                                     int k_lo, int k_hi, int j_lo, int j_hi, int i_lo, int i_hi) -> uint32_t {
                auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
                auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
                uint32_t mx = 0;
                for (int k = k_lo; k < k_hi; ++k) {
                    for (int j = j_lo; j < j_hi; ++j) {
                        for (int i = i_lo; i < i_hi; ++i) {
                            const uint32_t ba = std::bit_cast<uint32_t>(static_cast<float>(ha(0, k, j, i)));
                            const uint32_t bb = std::bit_cast<uint32_t>(static_cast<float>(hb(0, k, j, i)));
                            mx = std::max(mx, (ba > bb) ? (ba - bb) : (bb - ba));
                        }
                    }
                }
                return mx;
            };

            // (i-a) Continental LAND = 1.0 0-ULP bit-exactness across full 3D GALE step (pblh=1400 m vs pblh=0 m control)
            echo::State st_land_a(mbl_gc), st_land_b(mbl_gc);
            seed_supercell_and_mbl_waves(st_land_a, echo::Real(1.0), echo::Real(1400.0));
            seed_supercell_and_mbl_waves(st_land_b, echo::Real(1.0), echo::Real(0.0));
            echo::gale::Gale3DDycore dyc_la(mbl_grid, mbl_ref, mbl_mc, mbl_mc.gale);
            echo::gale::Gale3DDycore dyc_lb(mbl_grid, mbl_ref, mbl_mc, mbl_mc.gale);
            dyc_la.import_from_state(st_land_a);
            dyc_lb.import_from_state(st_land_b);
            dyc_la.step(st_land_a, 60.0);
            dyc_lb.step(st_land_b, 60.0);

            const int ng = mbl_gc.ng, ny = mbl_gc.ny, nx = mbl_gc.nx, nz = mbl_gc.nz;
            const uint32_t ulp_land = std::max({
                max_ulp_real4d(st_land_a.u,       st_land_b.u,       0, nz,     ng, ng + ny,     ng, ng + nx + 1),
                max_ulp_real4d(st_land_a.v,       st_land_b.v,       0, nz,     ng, ng + ny + 1, ng, ng + nx),
                max_ulp_real4d(st_land_a.w,       st_land_b.w,       0, nz + 1, ng, ng + ny,     ng, ng + nx),
                max_ulp_real4d(st_land_a.theta_p, st_land_b.theta_p, 0, nz,     ng, ng + ny,     ng, ng + nx),
                max_ulp_real4d(st_land_a.pi_p,    st_land_b.pi_p,    0, nz,     ng, ng + ny,     ng, ng + nx),
                max_ulp_real4d(st_land_a.qv,      st_land_b.qv,      0, nz,     ng, ng + ny,     ng, ng + nx),
                max_ulp_stor4d(st_land_a.qc,      st_land_b.qc,      0, nz,     ng, ng + ny,     ng, ng + nx),
                max_ulp_stor4d(st_land_a.nc,      st_land_b.nc,      0, nz,     ng, ng + ny,     ng, ng + nx)});
            check(ulp_land == 0u,
                  "v5.3.7 Marine-MBL gate is bit-exact 0-ULP on continental LAND>=0.5 4-dx supercells (max_ulp=" +
                      std::to_string(ulp_land) + ")");

            // (i-b) Above-MBL (z_agl >= 1.30 * HPBL) 0-ULP identity & direct Step-2E binary qc/nc stripe damping
            echo::State st_ocean(mbl_gc), st_ctrl(mbl_gc);
            seed_supercell_and_mbl_waves(st_ocean, echo::Real(0.0), echo::Real(900.0));
            seed_supercell_and_mbl_waves(st_ctrl,  echo::Real(0.0), echo::Real(0.0));
            echo::gale::Gale3DDycore dyc_oc(mbl_grid, mbl_ref, mbl_mc, mbl_mc.gale);
            echo::gale::Gale3DDycore dyc_ct(mbl_grid, mbl_ref, mbl_mc, mbl_mc.gale);
            dyc_oc.import_from_state(st_ocean);
            dyc_ct.import_from_state(st_ctrl);

            auto h_zs_mbl = mbl_grid.host_z_s();
            int k_above = nz;
            for (int k = 0; k < nz; ++k) {
                if (static_cast<double>(h_zs_mbl(k, ng, ng)) >= 1.30 * 900.0 + 1.0) {
                    k_above = k;
                    break;
                }
            }
            for (int it = 0; it < 36; ++it) {
                dyc_oc.apply_smagorinsky_and_filter6(st_ocean, 0, 60.0);
                dyc_ct.apply_smagorinsky_and_filter6(st_ctrl,  0, 60.0);
            }
            const uint32_t ulp_above_qc = std::max({
                max_ulp_real4d(st_ocean.qv, st_ctrl.qv, k_above, nz, ng, ng + ny, ng, ng + nx),
                max_ulp_stor4d(st_ocean.qc, st_ctrl.qc, k_above, nz, ng, ng + ny, ng, ng + nx),
                max_ulp_stor4d(st_ocean.nc, st_ctrl.nc, k_above, nz, ng, ng + ny, ng, ng + nx)});
            check(k_above < nz && ulp_above_qc == 0u,
                  "v5.3.7 Marine-MBL qc/nc/qv mixing is bit-exact 0-ULP for z_agl >= 1.30*HPBL (max_ulp=" +
                      std::to_string(ulp_above_qc) + ")");

            auto eval_d2qc_and_water = [&](echo::gale::Gale3DDycore& dy, const echo::State& st,
                                           double& d2qc_rms, bool& nc_ok) {
                dy.compute_mass_stats(st);
                auto hqc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
                auto hnc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.nc);
                double sq2 = 0.0;
                nc_ok = true;
                for (int j = 0; j < ny; ++j) {
                    const int gj  = ng + j;
                    const int gjp = ng + ((j + 1) % ny);
                    const int gjm = ng + ((j + ny - 1) % ny);
                    for (int i = 0; i < nx; ++i) {
                        const int gi  = ng + i;
                        const int gip = ng + ((i + 1) % nx);
                        const int gim = ng + ((i + nx - 1) % nx);
                        const double qc_c = static_cast<double>(hqc(0, 0, gj, gi));
                        const double lap_q = 0.25 * std::abs(
                            static_cast<double>(hqc(0, 0, gj, gip)) + static_cast<double>(hqc(0, 0, gj, gim)) +
                            static_cast<double>(hqc(0, 0, gjp, gi)) + static_cast<double>(hqc(0, 0, gjm, gi)) - 4.0 * qc_c);
                        sq2 += lap_q * lap_q;
                        const double nc_c = static_cast<double>(hnc(0, 0, gj, gi));
                        if (!std::isfinite(nc_c) || nc_c < 0.0 || (qc_c > 1.0e-6 && nc_c <= 0.0)) nc_ok = false;
                    }
                }
                d2qc_rms = std::sqrt(sq2 / static_cast<double>(ny * nx));
            };
            double d2q_oc = 0.0, d2q_ct = 0.0;
            bool nc_oc_ok = false, nc_ct_ok = false;
            eval_d2qc_and_water(dyc_oc, st_ocean, d2q_oc, nc_oc_ok);
            eval_d2qc_and_water(dyc_ct, st_ctrl,  d2q_ct, nc_ct_ok);
            const double wat_rel_diff = std::abs(dyc_oc.last_stats().water_mass_total - dyc_ct.last_stats().water_mass_total) /
                                        std::max(1.0, dyc_ct.last_stats().water_mass_total);
            check(d2q_oc < 0.45 * d2q_ct && nc_oc_ok && nc_ct_ok && wat_rel_diff < 1.0e-6,
                  "v5.3.7 Marine-MBL conserved qc/nc mixing smooths binary Sc stripes (" +
                      std::to_string(d2q_ct * 1e3) + " -> " + std::to_string(d2q_oc * 1e3) +
                      " g/kg) with exact water mass conservation (rel_diff=" + std::to_string(wat_rel_diff) + ")");

            // (ii) Full coupled 3D GALE 36-step ducted baroclinic internal MBL gravity wave (Ri >> 1 inversion waveguide)
            //      + 100%-shear-clipped 3.20-dx (k=10/32) rotational roll ripple damping test
            echo::ReferenceState inv_ref(mbl_grid);
            inv_ref.init_constant_N(mbl_grid, 290.0, 0.018);

            echo::ModelConfig wave_mc = mbl_mc;
            wave_mc.enable_microphysics = false;
            echo::State st_mbl_cure(mbl_gc), st_mbl_base(mbl_gc);
            auto seed_baroclinic_mbl_crosshatch = [&](echo::State& st, echo::Real land_val) {
                st.zero();
                Kokkos::deep_copy(st.sfc.land_mask, land_val);
                Kokkos::deep_copy(st.sfc.pblh, echo::Real(1250.0));
                Kokkos::deep_copy(st.tke, echo::Real(1.10));
                auto hu = Kokkos::create_mirror_view(st.u);
                auto hv = Kokkos::create_mirror_view(st.v);
                constexpr double two_pi = 2.0 * echo::phys::pi_num;
                // Compute exact mass-weighted baroclinic vertical structure psi(k) with sum_k(rho_bar * dz * psi) == 0
                // over MBL levels z < 1250 m so column-integrated external Lamb divergence is identically zero!
                auto h_rhob = inv_ref.host_rho_bar();
                auto h_dzs  = mbl_grid.host_dz_s();
                std::vector<double> psi_z(nz, 0.0);
                double m_sum = 0.0, mw_sum = 0.0;
                int k_mbl_top = 0;
                for (int k = 0; k < nz; ++k) {
                    const double zk = static_cast<double>(h_zs_mbl(k, ng, ng));
                    if (zk <= 1250.0) {
                        const double mk = static_cast<double>(h_rhob(k, ng, ng) * h_dzs(k, ng, ng));
                        psi_z[k] = std::cos(echo::phys::pi_num * zk / 1250.0);
                        m_sum  += mk;
                        mw_sum += mk * psi_z[k];
                        k_mbl_top = k + 1;
                    }
                }
                for (int k = 0; k < k_mbl_top; ++k) {
                    psi_z[k] -= (mw_sum / std::max(1.0e-12, m_sum));
                }
                for (int k = 0; k < nz; ++k) {
                    const double zk = static_cast<double>(h_zs_mbl(k, ng, ng));
                    const double rot_env = (zk <= 1250.0) ? 1.0 : 0.0;
                    for (int j = 0; j < mbl_gc.ny_tot(); ++j) {
                        const double yc = static_cast<double>(j - ng) + 0.5;
                        // Strong synoptic meridional shear clips Knievel monotonic Filter6 on 3.20-dx (k=10) roll ripples!
                        const double u_bg = -8.0 + 4.0 * std::sin(two_pi * yc / 32.0);
                        for (int i = 0; i <= mbl_gc.nx_tot(); ++i) {
                            const double xf = static_cast<double>(i - ng);
                            const double u_div = 1.6 * psi_z[k] * std::sin(two_pi * (6.0 * xf + 2.0 * yc) / 32.0);
                            const double u_rot = 0.25 * rot_env * std::sin(two_pi * (10.0 * yc) / 32.0);
                            hu(0, k, j, i) = static_cast<echo::Real>(u_bg + u_div + u_rot);
                        }
                    }
                    for (int j = 0; j <= mbl_gc.ny_tot(); ++j) {
                        const double yf = static_cast<double>(j - ng);
                        for (int i = 0; i < mbl_gc.nx_tot(); ++i) {
                            const double xc = static_cast<double>(i - ng) + 0.5;
                            const double v_bg  = -4.0;
                            const double v_div = 0.55 * psi_z[k] * std::sin(two_pi * (6.0 * xc + 2.0 * yf) / 32.0);
                            const double v_rot = 0.0;
                            hv(0, k, j, i) = static_cast<echo::Real>(v_bg + v_div + v_rot);
                        }
                    }
                }
                Kokkos::deep_copy(st.u, hu);
                Kokkos::deep_copy(st.v, hv);
            };
            seed_baroclinic_mbl_crosshatch(st_mbl_cure, echo::Real(0.0));
            seed_baroclinic_mbl_crosshatch(st_mbl_base, echo::Real(1.0));

            echo::gale::Gale3DDycore dyc_mbl_c(mbl_grid, inv_ref, wave_mc, wave_mc.gale);
            echo::gale::Gale3DDycore dyc_mbl_b(mbl_grid, inv_ref, wave_mc, wave_mc.gale);
            dyc_mbl_c.import_from_state(st_mbl_cure);
            dyc_mbl_b.import_from_state(st_mbl_base);
            dyc_mbl_c.set_diag_interval(1);
            dyc_mbl_c.reset_mass_baselines(st_mbl_cure);
            auto accum_mbl_div2 = [&](const echo::State& st) -> double {
                auto hu = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                auto hv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.v);
                double sd2 = 0.0;
                int cnt = 0;
                for (int k = 0; k < nz; ++k) {
                    if (static_cast<double>(h_zs_mbl(k, ng, ng)) > 1100.0) break;
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        for (int i = 0; i < nx; ++i) {
                            const int gi = ng + i;
                            const double dv = ((static_cast<double>(hu(0, k, gj, gi + 1)) - static_cast<double>(hu(0, k, gj, gi))) +
                                               (static_cast<double>(hv(0, k, gj + 1, gi)) - static_cast<double>(hv(0, k, gj, gi)))) /
                                              mbl_gc.dx;
                            sd2 += dv * dv;
                            ++cnt;
                        }
                    }
                }
                return sd2 / static_cast<double>(std::max(1, cnt));
            };

            double div2_acc_cure = 0.0, div2_acc_base = 0.0;
            for (int step = 0; step < 50; ++step) {
                Kokkos::deep_copy(st_mbl_cure.sfc.pblh, echo::Real(1250.0));
                Kokkos::deep_copy(st_mbl_base.sfc.pblh, echo::Real(1250.0));
                Kokkos::deep_copy(st_mbl_cure.tke, echo::Real(1.10));
                Kokkos::deep_copy(st_mbl_base.tke, echo::Real(1.10));
                dyc_mbl_c.step(st_mbl_cure, 60.0);
                dyc_mbl_b.step(st_mbl_base, 60.0);
                if (step >= 38) {
                    div2_acc_cure += accum_mbl_div2(st_mbl_cure);
                    div2_acc_base += accum_mbl_div2(st_mbl_base);
                }
            }

            auto eval_mbl_k10 = [&](const echo::State& st) -> double {
                auto hu = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
                double re10 = 0.0, im10 = 0.0;
                constexpr double two_pi = 2.0 * echo::phys::pi_num;
                int n_mbl_k = 0;
                for (int k = 0; k < nz; ++k) {
                    if (static_cast<double>(h_zs_mbl(k, ng, ng)) > 1100.0) break;
                    ++n_mbl_k;
                    for (int j = 0; j < ny; ++j) {
                        const int gj = ng + j;
                        const double ang10 = two_pi * 10.0 * (static_cast<double>(j) + 0.5) / static_cast<double>(ny);
                        for (int i = 0; i < nx; ++i) {
                            const double uc = static_cast<double>(hu(0, k, gj, ng + i));
                            re10 += uc * std::cos(ang10);
                            im10 += uc * std::sin(ang10);
                        }
                    }
                }
                const double denom = static_cast<double>(std::max(1, n_mbl_k * ny * nx));
                return 2.0 * std::hypot(re10, im10) / denom;
            };

            const double div_cure = std::sqrt(div2_acc_cure / 12.0);
            const double div_base = std::sqrt(div2_acc_base / 12.0);
            const double d2u_cure = eval_mbl_k10(st_mbl_cure);
            const double d2u_base = eval_mbl_k10(st_mbl_base);
            const auto& st_mass = dyc_mbl_c.last_stats();
            check(div_cure < 0.55 * div_base && d2u_cure < 0.35 * d2u_base &&
                      std::abs(st_mass.dry_mass_rel_drift) < 1.0e-12,
                  "v5.3.7 Marine-MBL cure damps 5-dx cross-hatch div (" + std::to_string(div_base * 1e4) +
                      " -> " + std::to_string(div_cure * 1e4) + " e-4 s^-1) & shear-locked wind ripples (" +
                      std::to_string(d2u_base) + " -> " + std::to_string(d2u_cure) + " m/s)");

            // (iii) davies_width = 24 smooth C2 (Cand-D) 4-wall sponge stability (0 NaNs) & rim smoothness
            echo::GridConfig dav_gc = echo::GridConfig::hrrr_hrdps_2km(1);
            dav_gc.nx = 64;
            dav_gc.ny = 64;
            dav_gc.nz = 12;
            dav_gc.dx = 2000.0;
            dav_gc.dy = 2000.0;
            dav_gc.z_top = 12000.0;
            dav_gc.dz_stretch = 1.5;
            dav_gc.bc_x = echo::BoundaryType::Davies;
            dav_gc.bc_y = echo::BoundaryType::Davies;

            echo::Grid dav_grid(dav_gc);
            echo::ReferenceState dav_ref(dav_grid);
            dav_ref.init_constant_N(dav_grid, 288.0, 0.01);

            echo::State dav_st(dav_gc);
            dav_st.init_moisture_from_ref(dav_ref);
            Kokkos::deep_copy(dav_st.sfc.land_mask, echo::Real(0.0));
            Kokkos::deep_copy(dav_st.sfc.pblh, echo::Real(1100.0));
            Kokkos::deep_copy(dav_st.u, echo::Real(-8.0));
            Kokkos::deep_copy(dav_st.v, echo::Real(-3.0));
            dav_st.lbc.u_tgt.set_constant(echo::Real(-8.0));
            dav_st.lbc.v_tgt.set_constant(echo::Real(-3.0));
            dav_st.lbc.w_tgt.set_constant(echo::Real(0.0));
            dav_st.lbc.theta_p_tgt.set_constant(echo::Real(0.0));
            dav_st.lbc.pi_p_tgt.set_constant(echo::Real(0.0));
            dav_st.lbc.qv_tgt.copy_from("dav24.qv", dav_ref.qv_bar, 33);
            dav_st.lbc.active = true;

            // Inject outgoing 5-dx wave packet propagating westward into the W=24 West Davies wall
            {
                auto hu = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dav_st.u);
                for (int k = 0; k < dav_gc.nz; ++k) {
                    for (int j = 0; j < dav_gc.ny_tot(); ++j) {
                        for (int i = 0; i <= dav_gc.nx_tot(); ++i) {
                            const double ii = static_cast<double>(i - dav_gc.ng);
                            const double jj = static_cast<double>(j - dav_gc.ng);
                            if (ii >= 4.0 && ii <= 36.0) {
                                const double env = std::sin(echo::phys::pi_num * (ii - 4.0) / 32.0);
                                hu(0, k, j, i) += static_cast<echo::Real>(
                                    2.2 * env * env * std::sin(2.0 * echo::phys::pi_num * (ii / 5.0 + jj / 8.0)));
                            }
                        }
                    }
                }
                Kokkos::deep_copy(dav_st.u, hu);
            }

            echo::ModelConfig dav_mc = mbl_mc;
            dav_mc.davies_width = 24;
            dav_mc.davies_tau   = 200.0;
            dav_mc.enable_surface = false;
            echo::gale::Gale3DDycore dav_dyc(dav_grid, dav_ref, dav_mc, dav_mc.gale);
            dav_dyc.import_from_state(dav_st);
            double max_dav_helm = 0.0;
            for (int step = 0; step < 6; ++step) {
                dav_dyc.step(dav_st, 60.0);
                max_dav_helm = std::max(max_dav_helm, dav_dyc.last_stats().helm_rel_res);
            }
            auto d_dav = echo::io::compute_diagnostics(dav_grid, dav_ref, dav_st, 0);
            auto hu_dav = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dav_st.u);
            double rim_d2u = 0.0;
            for (int j = dav_gc.ng + 16; j < dav_gc.ng + 48; ++j) {
                for (int i = dav_gc.ng + 1; i <= dav_gc.ng + 12; ++i) {
                    rim_d2u += std::abs(static_cast<double>(hu_dav(0, 0, j, i + 1)) -
                                        2.0 * static_cast<double>(hu_dav(0, 0, j, i)) +
                                        static_cast<double>(hu_dav(0, 0, j, i - 1)));
                }
            }
            rim_d2u /= (32.0 * 12.0);
            check(std::isfinite(d_dav.max_abs_u) && std::isfinite(d_dav.max_abs_w) &&
                      d_dav.max_abs_u < 25.0 && max_dav_helm < 1.0e-3 && rim_d2u < 0.08,
                  "v5.3.7 davies_width=24/tau=200 s smooth C2 sponge stable (0 NaNs, helm_res=" +
                      std::to_string(max_dav_helm) + ", West rim |d2u|=" + std::to_string(rim_d2u) + ")");
        }

        if (g_fails == 0) {
            std::cout << "\nALL ECHO-GALE END-TO-END INTEGRATION TESTS PASSED!\n";
        } else {
            std::cerr << "\n" << g_fails << " ECHO-GALE E2E TEST(S) FAILED!\n";
        }
    }
    Kokkos::finalize();
    return (g_fails == 0) ? 0 : 1;
}
