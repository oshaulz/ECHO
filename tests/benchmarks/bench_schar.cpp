#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "io/snapshot_writer.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Benchmark 1: Schär Resting Atmosphere over Steep Mountain (Schär et al. 2002)
// Tests exact discrete hydrostatic cancellation + SLEVE terrain-following metric accuracy.
// Pass Gate: max|w| < 1e-4 m/s and max|u| < 1e-4 m/s after 1 hour over a 2500 m steep mountain!
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        echo::GridConfig cfg;
        cfg.nx = 80;
        cfg.ny = 1;
        cfg.nz = 50;
        cfg.dx = 1000.0;
        cfg.dy = 1000.0;
        cfg.z_top = 20000.0;
        cfg.sleve_s1 = 12000.0;
        cfg.sleve_s2 = 3500.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);

        // Steep Schär mountain: h(x) = 2500 * exp(-(x/5000)^2) * cos^2(pi * x / 4000)
        auto h_topo = Kokkos::create_mirror_view(grid.h_topo);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                double x = (i - cfg.ng - 0.5 * cfg.nx + 0.5) * cfg.dx;
                double env = std::exp(-(x / 5000.0) * (x / 5000.0));
                double wave = std::cos(echo::phys::pi_num * x / 4000.0);
                h_topo(j, i) = static_cast<echo::Real>(2500.0 * env * wave * wave);
            }
        }
        grid.set_terrain(h_topo);

        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 300.0, 0.01);

        echo::ModelConfig mcfg;
        mcfg.dt = 10.0;
        mcfg.n_acoustic = 6;
        mcfg.enable_turbulence = true;
        mcfg.enable_microphysics = false;

        echo::State state(cfg);
        echo::Dycore dycore(grid, ref, mcfg);

        // Integrate 1 full simulated hour (360 steps * 10 s = 3600 s)
        dycore.advance(state, 360, mcfg.dt);
        Kokkos::fence();

        auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
        std::cout << "=== Benchmark 1: Schar Resting Steep Mountain (h0=2500m, t=3600s) ===\n";
        std::cout << std::scientific << std::setprecision(4)
                  << "  max|w| = " << diag.max_abs_w << " m/s\n"
                  << "  max|u| = " << diag.max_abs_u << " m/s\n"
                  << "  theta' = [" << diag.min_theta_p << ", " << diag.max_theta_p << "] K\n";

        if (diag.max_abs_w < 1.0e-4 && diag.max_abs_u < 1.0e-4) {
            std::cout << "[PASS] Schar resting mountain hydrostatic balance verified!\n";
        } else {
            std::cerr << "[FAIL] Spurious motion exceeded 1e-4 m/s!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
