#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Benchmark 3: Moist Convective Thermal with Custom P3 Mixed-Phase Microphysics
// Verifies explicit moist convective updraft dynamics, latent heat release, cloud formation,
// warm-rain autoconversion/accretion, P3 mixed-phase ice/rime generation aloft, and
// global water mass conservation.
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        echo::GridConfig cfg;
        cfg.nx = 80;           // 40 km at dx = 500 m
        cfg.ny = 1;
        cfg.nz = 48;           // 14.4 km at dz = 300 m
        cfg.dx = 500.0;
        cfg.dy = 500.0;
        cfg.z_top = 14400.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);

        // Conditionally unstable tropical/summer convective profile:
        //   T_sfc ~ 298 K, RH ~ 85% in lower troposphere, tropopause at 12 km
        ref.init_from_profile(
            grid,
            [](double z) {
                if (z < 12000.0) {
                    return 298.0 + 0.0032 * z;
                }
                return 298.0 + 0.0032 * 12000.0 + 0.015 * (z - 12000.0);
            },
            [](double z) {
                return 0.0145 * std::exp(-z / 2800.0);
            });

        echo::ModelConfig mcfg;
        mcfg.dt = 2.0;
        mcfg.n_acoustic = 6;
        mcfg.div_damp_alpha = 0.08;
        mcfg.rayleigh_depth = 2500.0;
        mcfg.rayleigh_tau = 180.0;
        mcfg.enable_turbulence = true;
        mcfg.smag_cs = 0.21;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;

        echo::State state(cfg);
        state.init_moisture_from_ref(ref);

        // Warm moist thermal bubble at (x=0, z=2000 m), rx=4000 m, rz=1500 m, dtheta=+3.0 K
        auto h_zs  = grid.host_z_s();
        auto h_th  = ref.host_theta_bar();
        auto h_pi  = ref.host_pi_bar();
        auto h_thp = Kokkos::create_mirror_view(state.theta_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);

        for (int k = 0; k < cfg.nz; ++k) {
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                double x = (i - cfg.ng - 0.5 * cfg.nx + 0.5) * cfg.dx;
                double z = static_cast<double>(h_zs(k, cfg.ng, i));
                double r = std::sqrt((x / 4000.0) * (x / 4000.0) +
                                     ((z - 2000.0) / 1500.0) * ((z - 2000.0) / 1500.0));
                if (r < 1.0) {
                    double fac = std::cos(0.5 * echo::phys::pi_num * r);
                    double dth = 3.0 * fac * fac;
                    h_thp(0, k, cfg.ng, i) = static_cast<echo::Real>(dth);

                    // Boost bubble core moisture toward ~95% RH so deep moist convection initiates rapidly
                    echo::Real T_k = static_cast<echo::Real>((h_th(k, cfg.ng, i) + dth) * h_pi(k, cfg.ng, i));
                    echo::Real p_k = static_cast<echo::Real>(echo::phys::p0 *
                                     std::pow(h_pi(k, cfg.ng, i), echo::phys::cp / echo::phys::Rd));
                    echo::Real qs = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(T_k), p_k);
                    echo::Real qv_new = std::max(h_qv(0, k, cfg.ng, i), static_cast<echo::Real>(0.96 * qs));
                    h_qv(0, k, cfg.ng, i) = h_qv(0, k, cfg.ng, i) +
                                            static_cast<echo::Real>(fac * fac) * (qv_new - h_qv(0, k, cfg.ng, i));
                }
            }
        }
        Kokkos::deep_copy(state.theta_p, h_thp);
        Kokkos::deep_copy(state.qv, h_qv);

        auto diag0 = echo::io::compute_diagnostics(grid, ref, state, 0);
        double water0 = diag0.total_water_mass + diag0.total_precip_mass;

        echo::Dycore dycore(grid, ref, mcfg);
        // Integrate 15 simulated minutes (450 steps * 2 s = 900 s)
        double peak_w = 0.0;
        double peak_qc = 0.0;
        double peak_qr = 0.0;
        double peak_qi = 0.0;
        for (int s = 0; s < 450; ++s) {
            dycore.step(state, mcfg.dt);
            if ((s + 1) % 30 == 0) {
                auto d = echo::io::compute_diagnostics(grid, ref, state, 0);
                peak_w  = std::max(peak_w, d.max_abs_w);
                peak_qc = std::max(peak_qc, d.max_qc);
                peak_qr = std::max(peak_qr, d.max_qr);
                peak_qi = std::max(peak_qi, d.max_qi);
            }
        }
        Kokkos::fence();

        auto diag1 = echo::io::compute_diagnostics(grid, ref, state, 0);
        double water1 = diag1.total_water_mass + diag1.total_precip_mass;
        double water_rel_err = std::abs(water1 - water0) / std::max(1.0, water0);

        std::cout << "=== Benchmark 3: Moist Convective Thermal + P3 Microphysics (t=900s) ===\n";
        std::cout << std::fixed << std::setprecision(3)
                  << "  Peak updraft max|w| : " << peak_w << " m/s\n"
                  << "  Peak qc / qr / qi   : " << peak_qc * 1000.0 << " / "
                  << peak_qr * 1000.0 << " / " << peak_qi * 1000.0 << " g/kg\n"
                  << "  Surface precip mass : " << diag1.total_precip_mass << " kg\n"
                  << "  Total water drift   : " << std::scientific << water_rel_err * 100.0 << " %\n";

        bool conv_ok = (peak_w > 4.0 && peak_w < 50.0 && std::isfinite(peak_w));
        bool cloud_ok = (peak_qc > 5.0e-4 && peak_qr > 1.0e-5);
        bool ice_ok = (peak_qi > 1.0e-6);
        bool cons_ok = (water_rel_err < 0.02);

        if (conv_ok && cloud_ok && ice_ok && cons_ok) {
            std::cout << "[PASS] Explicit moist convection + P3 mixed-phase microphysics verified!\n";
        } else {
            std::cerr << "[FAIL] Moist bubble benchmark did not meet physics/conservation gates!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
