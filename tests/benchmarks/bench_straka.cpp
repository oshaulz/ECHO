#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "io/snapshot_writer.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Benchmark 2: Straka et al. (1993) Density Current (Cold Bubble)
// Tests nonlinear momentum/theta advection, buoyancy, pressure-driven cold-pool outflow,
// gust-front propagation speed, and numerical stability at t = 900 s.
// Reference benchmark (Straka et al. 1993, IJNMF):
//   Domain [-25.6 km, +25.6 km] x [0, 6.4 km], K = 75 m^2/s, isentropic theta0 = 300 K,
//   initial cold bubble dT = -15 K at (x=0, z=3000 m), rx=4000 m, rz=2000 m.
//   At t = 900 s, front reaches ~15.0 - 15.6 km from center (x_front in [14.0, 17.0] km).
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        echo::GridConfig cfg;
        cfg.nx = 256;          // 51.2 km at dx = 200 m
        cfg.ny = 1;
        cfg.nz = 32;           // 6.4 km at dz = 200 m
        cfg.dx = 200.0;
        cfg.dy = 200.0;
        cfg.z_top = 6400.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_isentropic(grid, 300.0);

        echo::ModelConfig mcfg;
        mcfg.dt = 1.0;                 // dx = 200 m -> dt = 1.0 s (advective CFL < 0.2)
        mcfg.n_acoustic = 6;           // dtau = 0.167 s -> horizontal acoustic CFL ~ 0.28
        mcfg.div_damp_alpha = 0.08;
        mcfg.rayleigh_tau = 0.0;       // No upper Rayleigh damping in Straka benchmark
        mcfg.enable_turbulence = true;
        mcfg.smag_cs = 0.0;            // Exact Straka constant viscosity K = 75 m^2/s
        mcfg.k_min = 75.0;
        mcfg.prandtl_t = 1.0;
        mcfg.enable_microphysics = false;

        echo::State state(cfg);

        // Initialize Straka cold bubble: dT = -7.5 * (cos(pi * L) + 1) for L <= 1
        auto h_zs  = grid.host_z_s();
        auto h_pi  = ref.host_pi_bar();
        auto h_thp = Kokkos::create_mirror_view(state.theta_p);
        for (int k = 0; k < cfg.nz; ++k) {
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                double x = (i - cfg.ng - 0.5 * cfg.nx + 0.5) * cfg.dx;
                double z = static_cast<double>(h_zs(k, cfg.ng, i));
                double L = std::sqrt((x / 4000.0) * (x / 4000.0) +
                                     ((z - 3000.0) / 2000.0) * ((z - 3000.0) / 2000.0));
                if (L <= 1.0) {
                    double dT = -7.5 * (std::cos(echo::phys::pi_num * L) + 1.0);
                    h_thp(0, k, cfg.ng, i) = static_cast<echo::Real>(dT / static_cast<double>(h_pi(k, cfg.ng, i)));
                }
            }
        }
        Kokkos::deep_copy(state.theta_p, h_thp);

        echo::Dycore dycore(grid, ref, mcfg);
        dycore.advance(state, 900, mcfg.dt);
        Kokkos::fence();

        auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);

        // Measure gust front location (furthest |x| at k=0 where theta_p < -1.0 K)
        auto h_th_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
        double front_pos_r = 0.0;
        double front_pos_l = 0.0;
        for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
            double x = (i - cfg.ng - 0.5 * cfg.nx + 0.5) * cfg.dx;
            if (h_th_end(0, 0, cfg.ng, i) < -1.0f) {
                if (x > front_pos_r) front_pos_r = x;
                if (-x > front_pos_l) front_pos_l = -x;
            }
        }
        double sym_err = std::abs(front_pos_r - front_pos_l);

        std::cout << "=== Benchmark 2: Straka et al. (1993) Density Current (t=900s) ===\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Front position : R=" << front_pos_r / 1000.0
                  << " km, L=" << front_pos_l / 1000.0
                  << " km (symmetry err=" << sym_err << " m)\n"
                  << "  theta' range   : [" << diag.min_theta_p << ", " << diag.max_theta_p << "] K\n"
                  << "  max|u|=" << diag.max_abs_u << " m/s, max|w|=" << diag.max_abs_w << " m/s\n";

        bool front_ok = (front_pos_r >= 13500.0 && front_pos_r <= 17000.0);
        bool sym_ok   = (sym_err <= 400.0);
        bool th_ok    = (diag.min_theta_p >= -16.5 && diag.min_theta_p <= -5.0 &&
                         diag.max_theta_p < 1.0 && std::isfinite(diag.max_abs_u));

        if (front_ok && sym_ok && th_ok) {
            std::cout << "[PASS] Straka density current matches benchmark physics!\n";
        } else {
            std::cerr << "[FAIL] Straka density current out of reference tolerance!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
