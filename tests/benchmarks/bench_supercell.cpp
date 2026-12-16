#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Phase 2 Benchmark B: 3D Weisman-Klemp Idealized Supercell at 2 km Resolution
// Tests 3D explicit deep convection, directional wind-shear tilting into rotating mesocyclones
// (2-5 km Updraft Helicity), P3 mixed-phase rain/graupel/ice production, and on-GPU composite dBZ.
int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        echo::GridConfig cfg;
        cfg.nx = 48;           // 96 km x 96 km at dx = dy = 2 km
        cfg.ny = 48;
        cfg.nz = 36;           // 18 km lid at dz = 500 m
        cfg.dx = 2000.0;
        cfg.dy = 2000.0;
        cfg.z_top = 18000.0;
        cfg.bc_x = echo::BoundaryType::Periodic;
        cfg.bc_y = echo::BoundaryType::Periodic;

        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);

        // Exact Weisman & Klemp (1982, MWR Eq. 1-2) analytic supercell sounding:
        //   Well-mixed moist boundary layer (qv capped at 14 g/kg) + RH(z) = 1 - 0.75*(z/12km)^1.25
        auto wk_theta = [](double z) {
            constexpr double z_tr = 12000.0;
            constexpr double th0  = 300.0;
            constexpr double th_tr = 343.0;
            if (z <= z_tr) {
                return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.25);
            }
            return th_tr * std::exp((echo::phys::g / (echo::phys::cp * 213.0)) * (z - z_tr));
        };
        auto wk_qv = [&](double z) {
            constexpr double z_tr = 12000.0;
            if (z >= z_tr) return 0.00005;
            double rh = 1.0 - 0.75 * std::pow(z / z_tr, 1.25);
            // Approximate hydrostatic pressure/temperature for exact WK82 RH -> qv profile
            double th = wk_theta(z);
            double pi_est = std::max(0.2, 1.0 - (echo::phys::g / (echo::phys::cp * 310.0)) * z);
            double T_est = th * pi_est;
            double p_est = echo::phys::p0 * std::pow(pi_est, echo::phys::cp / echo::phys::Rd);
            double qs = echo::microphysics::qsat_from_es(
                echo::microphysics::esat_liquid(static_cast<echo::Real>(T_est)),
                static_cast<echo::Real>(p_est));
            return std::min(0.014, rh * qs);
        };
        ref.init_from_profile(grid, wk_theta, wk_qv);

        echo::ModelConfig mcfg;
        mcfg.dt = 6.0;
        mcfg.n_acoustic = 6;
        mcfg.div_damp_alpha = 0.08;
        mcfg.rayleigh_depth = 4000.0;
        mcfg.rayleigh_tau = 180.0;
        mcfg.enable_turbulence = true;
        mcfg.smag_cs = 0.21;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;

        echo::State state(cfg);
        state.init_moisture_from_ref(ref);

        // Quarter-circle turning supercell hodograph (strong directional low-to-mid-level shear)
        auto h_zs  = grid.host_z_s();
        auto h_u   = Kokkos::create_mirror_view(state.u);
        auto h_v   = Kokkos::create_mirror_view(state.v);
        auto h_thp = Kokkos::create_mirror_view(state.theta_p);

        for (int k = 0; k < cfg.nz; ++k) {
            double z = static_cast<double>(h_zs(k, cfg.ng, cfg.ng));
            double u_z = 0.0;
            double v_z = 0.0;
            if (z < 2000.0) {
                double ang = 0.5 * echo::phys::pi_num * (z / 2000.0);
                u_z = -7.0 + 7.0 * std::sin(ang);
                v_z =  7.0 * (1.0 - std::cos(ang));
            } else if (z < 6000.0) {
                u_z = 22.0 * ((z - 2000.0) / 4000.0);
                v_z = 7.0;
            } else {
                u_z = 22.0;
                v_z = 7.0;
            }
            // Storm-motion subtraction to keep supercell centered in domain
            u_z -= 7.0;
            v_z -= 3.0;

            for (int j = 0; j < cfg.ny_tot(); ++j) {
                for (int i = 0; i < cfg.nx_tot() + 1; ++i) h_u(0, k, j, i) = static_cast<echo::Real>(u_z);
            }
            for (int j = 0; j < cfg.ny_tot() + 1; ++j) {
                for (int i = 0; i < cfg.nx_tot(); ++i) h_v(0, k, j, i) = static_cast<echo::Real>(v_z);
            }

            // Warm ellipsoidal trigger bubble at domain center (z_c = 1500 m, r_h = 10 km, r_z = 1500 m)
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                double y = (j - cfg.ng - 0.5 * cfg.ny + 0.5) * cfg.dy;
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    double x = (i - cfg.ng - 0.5 * cfg.nx + 0.5) * cfg.dx;
                    double r = std::sqrt((x / 10000.0) * (x / 10000.0) +
                                         (y / 10000.0) * (y / 10000.0) +
                                         ((z - 1500.0) / 1500.0) * ((z - 1500.0) / 1500.0));
                    if (r < 1.0) {
                        double fac = std::cos(0.5 * echo::phys::pi_num * r);
                        h_thp(0, k, j, i) = static_cast<echo::Real>(3.0 * fac * fac);
                    }
                }
            }
        }
        Kokkos::deep_copy(state.u, h_u);
        Kokkos::deep_copy(state.v, h_v);
        Kokkos::deep_copy(state.theta_p, h_thp);

        echo::ensemble::EnsembleDiagnostics ediag(cfg);
        echo::ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
        auto h_cape0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.cape);
        double init_cape = h_cape0(0, cfg.ng + cfg.ny / 2, cfg.ng + cfg.nx / 2);

        echo::Dycore dycore(grid, ref, mcfg);
        double peak_w = 0.0, peak_dbz = -30.0, peak_uh = 0.0, peak_qi = 0.0;

        // Integrate 30 simulated minutes (300 steps * 6 s = 1800 s)
        for (int s = 0; s < 300; ++s) {
            dycore.step(state, mcfg.dt);
            if ((s + 1) % 30 == 0) {
                auto d = echo::io::compute_diagnostics(grid, ref, state, 0);
                echo::ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
                Kokkos::fence();
                auto h_dbz = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.dbz_comp);
                auto h_uh  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.uh_2_5);
                for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                    for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                        peak_dbz = std::max(peak_dbz, static_cast<double>(h_dbz(0, j, i)));
                        peak_uh  = std::max(peak_uh, std::abs(static_cast<double>(h_uh(0, j, i))));
                    }
                }
                peak_w  = std::max(peak_w, d.max_abs_w);
                peak_qi = std::max(peak_qi, d.max_qi);
            }
        }
        Kokkos::fence();

        auto diag_end = echo::io::compute_diagnostics(grid, ref, state, 0);

        std::cout << "=== Phase 2 Benchmark B: 3D Weisman-Klemp Supercell (2km, t=30min) ===\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Initial SBCAPE       : " << init_cape << " J/kg\n"
                  << "  Peak 3D updraft |w|  : " << peak_w << " m/s\n"
                  << "  Peak composite dBZ   : " << peak_dbz << " dBZ\n"
                  << "  Peak |UH 2-5 km|     : " << peak_uh << " m^2/s^2\n"
                  << "  Peak P3 ice/graupel  : " << peak_qi * 1000.0 << " g/kg\n"
                  << "  Surface precip mass  : " << diag_end.total_precip_mass << " kg\n";

        bool cape_ok = (init_cape > 1200.0);
        bool w_ok    = (peak_w > 12.0 && peak_w < 75.0 && std::isfinite(peak_w));
        bool dbz_ok  = (peak_dbz > 40.0);
        bool uh_ok   = (peak_uh > 20.0);
        bool ice_ok  = (peak_qi > 1.0e-3);

        if (cape_ok && w_ok && dbz_ok && uh_ok && ice_ok) {
            std::cout << "[PASS] 3D rotating supercell with P3 microphysics & UH/dBZ verified!\n";
        } else {
            std::cerr << "[FAIL] Supercell benchmark missed one or more storm-physics gates!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
