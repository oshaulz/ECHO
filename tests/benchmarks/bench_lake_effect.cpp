#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/snapshot_writer.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Phase 2 Benchmark A: Idealized Great Lakes Lake-Effect Snow Band (2 km resolution)
// Tests full coupled physics stack:
//   - Revised MOST surface layer + warm open Great Lake (SST = +6 C) vs cold snow-covered land (-11 C)
//   - Scale-aware 1.5-order TKE PBL with nonlocal convective mixing
//   - Custom 2-stream SW/LW radiation (winter Great Lakes latitude 44.5 N)
//   - Custom P3 mixed-phase microphysics (ice/rime growth + snowfall sedimentation)
//   - Davies lateral inflow/outflow relaxation
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        echo::GridConfig cfg;
        cfg.nx = 120;          // 240 km west-to-east cross-lake transect at dx = 2 km
        cfg.ny = 1;
        cfg.nz = 40;           // 10 km stretched vertical grid (fine ~70 m lowest layer)
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 10000.0;
        cfg.dz_stretch = 1.6;
        cfg.bc_x = echo::BoundaryType::Davies;
        cfg.bc_y = echo::BoundaryType::Periodic;
        cfg.ref_lat = 44.5;
        cfg.ref_lon = -81.0;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);

        // Cold arctic airmass: T_sfc = 262 K (-11 C), weak stability below 2.5 km capping inversion
        ref.init_from_profile(
            grid,
            [](double z) {
                if (z < 2200.0) return 262.0 + 0.0018 * z;
                return 262.0 + 0.0018 * 2200.0 + 0.0085 * (z - 2200.0);
            },
            [](double z) {
                return 0.0014 * std::exp(-z / 2000.0);
            });

        echo::ModelConfig mcfg;
        mcfg.dt = 8.0;
        mcfg.n_acoustic = 6;
        mcfg.div_damp_alpha = 0.08;
        mcfg.rayleigh_depth = 2000.0;
        mcfg.rayleigh_tau = 180.0;
        mcfg.davies_width = 8;
        mcfg.davies_tau = 120.0;
        mcfg.enable_turbulence = true;
        mcfg.enable_surface = true;
        mcfg.enable_pbl_tke = true;
        mcfg.enable_radiation = true;
        mcfg.rad_dt = 300.0;
        mcfg.start_day_of_year = 335;        // Early December (prime Great Lakes LES season!)
        mcfg.start_utc_seconds = 12.0 * 3600.0;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;

        echo::State state(cfg);
        state.init_moisture_from_ref(ref);
        state.sfc.init_defaults(262.0f, 279.0f);  // Land = -11 C, Warm Lake = +6 C

        // Configure surface geography:
        //   i in [0, 25)   : Upwind cold snow-covered land (50 km)
        //   i in [25, 85)  : Warm open Lake Huron / Ontario (120 km fetch, SST = 279 K, 0% ice)
        //   i in [85, 120) : Downwind lee-shore land (70 km)
        auto h_land = Kokkos::create_mirror_view(state.sfc.land_mask);
        auto h_sst  = Kokkos::create_mirror_view(state.sfc.sst);
        auto h_swe  = Kokkos::create_mirror_view(state.sfc.snow_swe);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                int ii = i - cfg.ng;
                if (ii >= 25 && ii < 85) {
                    h_land(j, i) = 0.0f;
                    h_sst(j, i)  = 279.15f;
                    h_swe(0, j, i) = 0.0f;
                } else {
                    h_land(j, i) = 1.0f;
                    h_sst(j, i)  = 262.0f;
                    h_swe(0, j, i) = 40.0f;
                }
            }
        }
        Kokkos::deep_copy(state.sfc.land_mask, h_land);
        Kokkos::deep_copy(state.sfc.sst, h_sst);
        Kokkos::deep_copy(state.sfc.snow_swe, h_swe);

        // Steady westerly 12 m/s cross-lake flow (and set Davies LBC target to maintain inflow)
        Kokkos::deep_copy(state.u, 12.0f);
        state.lbc.active = true;
        state.lbc.u_tgt.set_constant(12.0f);
        state.lbc.qv_tgt.copy_from("lbc.qv", ref.qv_bar);

        echo::Dycore dycore(grid, ref, mcfg);
        // Integrate 3 simulated hours (1350 steps * 8 s = 10800 s) so air crosses full lake & snow falls
        dycore.advance(state, 1350, mcfg.dt);
        Kokkos::fence();

        echo::ensemble::EnsembleDiagnostics ediag(cfg);
        echo::ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
        Kokkos::fence();

        auto h_hfx  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.hfx);
        auto h_lhfx = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.lhfx);
        auto h_pblh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.pblh);
        auto h_pr_i = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.precip_ice);
        auto h_dbz  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.dbz_comp);
        auto h_slr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.slr);

        double lake_hfx_mean = 0.0, lake_lhfx_mean = 0.0, lake_pblh_max = 0.0;
        double upwind_hfx_mean = 0.0;
        double max_snow_mm = 0.0, max_dbz = -30.0, lee_slr = 0.0;
        int n_lake = 0, n_up = 0;

        for (int ii = 0; ii < cfg.nx; ++ii) {
            int i = cfg.ng + ii;
            int j = cfg.ng;
            if (ii >= 5 && ii < 22) {
                upwind_hfx_mean += h_hfx(0, j, i);
                ++n_up;
            }
            if (ii >= 30 && ii < 82) {
                lake_hfx_mean  += h_hfx(0, j, i);
                lake_lhfx_mean += h_lhfx(0, j, i);
                lake_pblh_max = std::max(lake_pblh_max, static_cast<double>(h_pblh(0, j, i)));
                ++n_lake;
            }
            if (ii >= 55 && ii < 112) {
                if (h_pr_i(0, j, i) > max_snow_mm) {
                    max_snow_mm = h_pr_i(0, j, i);
                    lee_slr = h_slr(0, j, i);
                }
                max_dbz = std::max(max_dbz, static_cast<double>(h_dbz(0, j, i)));
            }
        }
        lake_hfx_mean /= std::max(1, n_lake);
        lake_lhfx_mean /= std::max(1, n_lake);
        upwind_hfx_mean /= std::max(1, n_up);

        auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);

        std::cout << "=== Phase 2 Benchmark A: Idealized Great Lakes Lake-Effect Snow (t=3h) ===\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Upwind land HFX   : " << upwind_hfx_mean << " W/m^2\n"
                  << "  Warm lake HFX     : " << lake_hfx_mean << " W/m^2\n"
                  << "  Warm lake LHFX    : " << lake_lhfx_mean << " W/m^2\n"
                  << "  Peak lake PBLH    : " << lake_pblh_max << " m\n"
                  << "  Peak cloud/ice    : qc=" << diag.max_qc * 1000.0
                  << " g/kg, qi=" << diag.max_qi * 1000.0 << " g/kg, max|w|=" << diag.max_abs_w << " m/s\n"
                  << "  Lee-shore max dBZ : " << max_dbz << " dBZ\n"
                  << "  Lee-shore snow SWE: " << max_snow_mm << " mm (P3 SLR=" << lee_slr << ":1)\n";

        bool flux_ok  = (lake_hfx_mean > 80.0 && lake_lhfx_mean > 80.0 && lake_hfx_mean > upwind_hfx_mean + 50.0);
        bool pbl_ok   = (lake_pblh_max > 500.0);
        bool cloud_ok = (diag.max_qi > 5.0e-5 && max_dbz > 5.0);
        bool snow_ok  = (max_snow_mm > 0.05 && lee_slr >= 6.0 && lee_slr <= 25.0);

        if (flux_ok && pbl_ok && cloud_ok && snow_ok && std::isfinite(diag.max_abs_w)) {
            std::cout << "[PASS] Coupled MOST + Lake + TKE PBL + Radiation + P3 lake-effect snow verified!\n";
        } else {
            std::cerr << "[FAIL] Lake-effect snow benchmark missed one or more physics gates!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
