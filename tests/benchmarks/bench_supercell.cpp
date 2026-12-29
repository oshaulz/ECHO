#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

// Phase 2 Benchmark B: 3D Weisman-Klemp Idealized Supercell at 2 km Resolution
// Tests 3D explicit deep convection, directional wind-shear tilting into rotating mesocyclones
// (2-5 km Updraft Helicity), P3 mixed-phase rain/graupel/ice production (2M vs W3.3A 3M),
// and on-GPU composite dBZ & hail-size diagnosis.
namespace {

struct SupercellMetrics {
    double init_cape = 0.0;
    double peak_w = 0.0;
    double peak_dbz = -30.0;
    double peak_dbz_3m = -30.0;
    double peak_uh = 0.0;
    double peak_qi = 0.0;
    double peak_hail_2m_mm = 0.0;
    double peak_hail_3m_mm = 0.0;
    double min_mu_hail = 12.0;
    double max_mu_hail = 0.0;
    double precip_mass = 0.0;
};

SupercellMetrics run_supercell(const echo::Grid& grid, const echo::ReferenceState& ref,
                               bool enable_3mom) {
    const auto& cfg = grid.cfg;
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
    mcfg.enable_p3_3mom_ice = enable_3mom;

    echo::State state(cfg, mcfg);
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

    SupercellMetrics out;
    out.init_cape = h_cape0(0, cfg.ng + cfg.ny / 2, cfg.ng + cfg.nx / 2);

    echo::Dycore dycore(grid, ref, mcfg);
    auto h_rho = ref.host_rho_bar();
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();

    // Integrate 30 simulated minutes (300 steps * 6 s = 1800 s)
    for (int s = 0; s < 300; ++s) {
        dycore.step(state, mcfg.dt);
        if ((s + 1) % 30 == 0) {
            auto d = echo::io::compute_diagnostics(grid, ref, state, 0);
            echo::ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
            Kokkos::fence();
            auto h_dbz  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.dbz_comp);
            auto h_uh   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.uh_2_5);
            auto h_hail = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.hail_diam_mm);
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    out.peak_dbz        = std::max(out.peak_dbz, static_cast<double>(h_dbz(0, j, i)));
                    out.peak_uh         = std::max(out.peak_uh, std::abs(static_cast<double>(h_uh(0, j, i))));
                    out.peak_hail_2m_mm = std::max(out.peak_hail_2m_mm, static_cast<double>(h_hail(0, j, i)));
                }
            }
            if (enable_3mom && state.has_p3_3mom()) {
                auto h_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qc);
                auto h_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qr);
                auto h_nr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.nr);
                auto h_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qi);
                auto h_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qir);
                auto h_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.bir);
                auto h_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.ni);
                auto h_zi1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.zi1);
                auto h_tp  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
                auto h_pp  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
                for (int k = 0; k < cfg.nz; ++k) {
                    for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                        for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                            const echo::Real qik  = static_cast<echo::Real>(h_qi(0, k, j, i));
                            if (qik <= echo::Real(1.0e-5)) continue;
                            const echo::Real qck  = std::max(echo::Real(0.0), static_cast<echo::Real>(h_qc(0, k, j, i)));
                            const echo::Real qrk  = std::max(echo::Real(0.0), static_cast<echo::Real>(h_qr(0, k, j, i)));
                            const echo::Real qirk = static_cast<echo::Real>(h_qir(0, k, j, i));
                            const echo::Real birk = static_cast<echo::Real>(h_bir(0, k, j, i));
                            const echo::Real nik  = static_cast<echo::Real>(h_ni(0, k, j, i));
                            const echo::Real zik  = static_cast<echo::Real>(h_zi1(0, k, j, i));
                            const echo::Real rhok = h_rho(k, j, i);
                            const echo::Real pik  = std::max(echo::Real(0.05), h_pib(k, j, i) + h_pp(0, k, j, i));
                            const echo::Real Tk   = (h_thb(k, j, i) + h_tp(0, k, j, i)) * pik;
                            const double ze_tot =
                                echo::ensemble::compute_p3_rain_ze_mm6_m3(
                                    rhok, qrk, static_cast<echo::Real>(h_nr(0, k, j, i))) +
                                echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                                    rhok, qik, qirk, birk, nik, zik, Tk, qck + qrk);
                            if (ze_tot > 1.0e-3) {
                                out.peak_dbz_3m = std::max(out.peak_dbz_3m, 10.0 * std::log10(ze_tot));
                            }
                            if (qirk > echo::Real(1.0e-4)) {
                                auto ip3 = echo::microphysics::compute_p3_ice_props_3m(qik, qirk, birk, nik, zik, rhok);
                                if (ip3.base.rho_r > echo::Real(400.0)) {
                                    out.min_mu_hail = std::min(out.min_mu_hail, static_cast<double>(ip3.mu_i));
                                    out.max_mu_hail = std::max(out.max_mu_hail, static_cast<double>(ip3.mu_i));
                                    const double dh3 = static_cast<double>(
                                        echo::microphysics::compute_p3_hail_diam_3mom_mm(rhok, qik, qirk, birk, nik, zik));
                                    out.peak_hail_3m_mm = std::max(out.peak_hail_3m_mm, dh3);
                                }
                            }
                        }
                    }
                }
            }
            out.peak_w  = std::max(out.peak_w, d.max_abs_w);
            out.peak_qi = std::max(out.peak_qi, d.max_qi);
        }
    }
    Kokkos::fence();

    auto diag_end = echo::io::compute_diagnostics(grid, ref, state, 0);
    out.precip_mass = diag_end.total_precip_mass;
    return out;
}

}  // namespace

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

        const auto m2 = run_supercell(grid, ref, false);
        const auto m3 = run_supercell(grid, ref, true);

        std::cout << "=== Phase 2 Benchmark B: 3D Weisman-Klemp Supercell (2km, t=30min, 2M vs W3.3A 3M) ===\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "  Initial SBCAPE            : " << m2.init_cape << " J/kg\n"
                  << "  [2M] Peak 3D updraft |w|  : " << m2.peak_w << " m/s\n"
                  << "  [2M] Peak composite dBZ   : " << m2.peak_dbz << " dBZ\n"
                  << "  [2M] Peak |UH 2-5 km|     : " << m2.peak_uh << " m^2/s^2\n"
                  << "  [2M] Peak P3 ice/graupel  : " << m2.peak_qi * 1000.0 << " g/kg\n"
                  << "  [2M] Peak hail diam (2M)  : " << m2.peak_hail_2m_mm << " mm\n"
                  << "  [2M] Surface precip mass  : " << m2.precip_mass << " kg\n"
                  << "  [3M] Peak 3D updraft |w|  : " << m3.peak_w << " m/s\n"
                  << "  [3M] Peak composite dBZ   : " << m3.peak_dbz_3m << " dBZ (GPU diag: " << m3.peak_dbz << " dBZ)\n"
                  << "  [3M] Peak |UH 2-5 km|     : " << m3.peak_uh << " m^2/s^2\n"
                  << "  [3M] Peak P3 ice/graupel  : " << m3.peak_qi * 1000.0 << " g/kg\n"
                  << "  [3M] Peak hail diam (3M)  : " << m3.peak_hail_3m_mm << " mm (GPU sfc diag: " << m3.peak_hail_2m_mm << " mm)\n"
                  << "  [3M] Dynamic mu_i range   : [" << m3.min_mu_hail << ", " << m3.max_mu_hail << "]\n"
                  << "  [3M] Surface precip mass  : " << m3.precip_mass << " kg\n";

        const bool cape_ok = (m2.init_cape > 1200.0);
        const bool w_ok    = (m2.peak_w > 12.0 && m2.peak_w < 75.0 && std::isfinite(m2.peak_w) &&
                              m3.peak_w > 12.0 && m3.peak_w < 75.0 && std::isfinite(m3.peak_w));
        const bool dbz_ok  = (m2.peak_dbz > 40.0 && m3.peak_dbz_3m > 55.0 && std::isfinite(m3.peak_dbz_3m));
        const bool uh_ok   = (m2.peak_uh > 20.0 && m3.peak_uh > 20.0);
        const bool ice_ok  = (m2.peak_qi > 1.0e-3 && m3.peak_qi > 1.0e-3);
        // v5.4.3 (#367): Exact P3 rain breakup onset (0.80 mm -> Dv_eq=1.101 mm) trims 30-min WK
        // 3M peak hail slightly (~18.2 -> ~17.92-17.98 mm); keep >= 17.0 mm / <= 120.0 mm physical gate.
        const bool m3_ok   = (m3.max_mu_hail > m3.min_mu_hail + 0.5 &&
                              m3.peak_hail_3m_mm >= 17.0 && m3.peak_hail_3m_mm <= 120.0 &&
                              std::isfinite(m3.peak_hail_3m_mm));

        if (cape_ok && w_ok && dbz_ok && uh_ok && ice_ok && m3_ok) {
            std::cout << "[PASS] 3D rotating supercell with 2M & W3.3A 3M P3 microphysics verified!\n";
        } else {
            std::cerr << "[FAIL] Supercell benchmark missed one or more storm-physics gates!\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
