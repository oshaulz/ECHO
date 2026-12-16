#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/gale/gale_3d.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

// Benchmark 4: Batched Ensemble Throughput & Scaling Benchmark
// Measures grid-cell updates per second (MCUPS) for n_ens = 1, 4, and 16 with full
// non-hydrostatic RK3 + WENO5-Z + HEVI + Smagorinsky + P3 microphysics active.
int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== Benchmark 4: ECHO Batched Ensemble Throughput ===\n";
        std::cout << "Execution Space: " << echo::ExecSpace::name()
                  << " (concurrency=" << echo::ExecSpace().concurrency() << ")\n";

        const int ens_sizes[] = {1, 4, 16};
        for (int n_ens : ens_sizes) {
            echo::GridConfig cfg;
            cfg.nx = 64;
            cfg.ny = 64;
            cfg.nz = 48;
            cfg.n_ens = n_ens;
            cfg.dx = 2000.0;
            cfg.dy = 2000.0;
            cfg.z_top = 18000.0;

            echo::Grid grid(cfg);
            echo::ReferenceState ref(grid);
            ref.init_constant_N(grid, 300.0, 0.01);

            echo::ModelConfig mcfg;
            mcfg.dt = 10.0;
            mcfg.n_acoustic = 6;
            mcfg.enable_turbulence = true;
            mcfg.enable_microphysics = true;
            mcfg.enable_p3_ice = true;

            echo::State state(cfg);
            state.init_moisture_from_ref(ref);
            echo::Dycore dycore(grid, ref, mcfg);

            // Warmup step
            dycore.step(state, mcfg.dt);
            Kokkos::fence();

            const int n_steps = (n_ens <= 4) ? 10 : 5;
            auto t0 = std::chrono::steady_clock::now();
            dycore.advance(state, n_steps, mcfg.dt);
            Kokkos::fence();
            auto t1 = std::chrono::steady_clock::now();

            double secs = std::chrono::duration<double>(t1 - t0).count();
            double total_cell_steps = static_cast<double>(n_ens) * cfg.nx * cfg.ny * cfg.nz * n_steps;
            double mcups = (total_cell_steps / secs) * 1.0e-6;
            double ms_per_step = (secs / n_steps) * 1000.0;
            double sim_speed = (n_steps * mcfg.dt * n_ens) / secs;  // Aggregate simulated s / wall s

            std::cout << "  [RK3-HEVI dt=10s] n_ens=" << std::setw(2) << n_ens
                      << " | state=" << std::fixed << std::setprecision(1) << std::setw(6) << state.memory_mb() << " MB"
                      << " | " << std::setprecision(1) << std::setw(7) << ms_per_step << " ms/step"
                      << " | " << std::setprecision(2) << std::setw(6) << mcups << " MCUPS"
                      << " | agg_speed=" << std::setprecision(1) << sim_speed << "x real-time\n";
        }

        std::cout << "\n--- ECHO-GALE (Semi-Implicit FFSL + Fused Chebyshev, dt=60 s, 0 acoustic substeps) ---\n";
        for (int n_ens : ens_sizes) {
            echo::GridConfig cfg;
            cfg.nx = 64;
            cfg.ny = 64;
            cfg.nz = 48;
            cfg.n_ens = n_ens;
            cfg.dx = 2000.0;
            cfg.dy = 2000.0;
            cfg.z_top = 18000.0;

            echo::Grid grid(cfg);
            echo::ReferenceState ref(grid);
            ref.init_constant_N(grid, 300.0, 0.01);

            echo::ModelConfig mcfg;
            mcfg.dycore = echo::DycoreType::GALE;
            mcfg.dt = 60.0;
            mcfg.enable_turbulence = true;
            mcfg.enable_microphysics = true;
            mcfg.enable_p3_ice = true;

            echo::State state(cfg);
            state.init_moisture_from_ref(ref);
            echo::gale::Gale3DDycore dycore(grid, ref, mcfg, mcfg.gale);
            dycore.set_diag_interval(100);

            // Warmup step
            dycore.step(state, mcfg.dt);
            Kokkos::fence();

            const int n_steps = (n_ens <= 4) ? 10 : 5;
            auto t0 = std::chrono::steady_clock::now();
            dycore.advance(state, n_steps, mcfg.dt);
            Kokkos::fence();
            auto t1 = std::chrono::steady_clock::now();

            double secs = std::chrono::duration<double>(t1 - t0).count();
            double total_cell_steps = static_cast<double>(n_ens) * cfg.nx * cfg.ny * cfg.nz * n_steps;
            double mcups = (total_cell_steps / secs) * 1.0e-6;
            double ms_per_step = (secs / n_steps) * 1000.0;
            double sim_speed = (n_steps * mcfg.dt * n_ens) / secs;

            std::cout << "  [ECHO-GALE dt=60s] n_ens=" << std::setw(2) << n_ens
                      << " | state=" << std::fixed << std::setprecision(1) << std::setw(6) << state.memory_mb() << " MB"
                      << " | " << std::setprecision(1) << std::setw(7) << ms_per_step << " ms/step"
                      << " | " << std::setprecision(2) << std::setw(6) << mcups << " MCUPS"
                      << " | agg_speed=" << std::setprecision(1) << sim_speed << "x real-time\n";
        }
    }
    Kokkos::finalize();
    return 0;
}
