#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/gale/gale_3d.hpp"
#include "dynamics/gale/gale_da.hpp"
#include "dynamics/gale/gale_hazards.hpp"
#include "dynamics/gale/gale_helmholtz_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace echo;
using namespace echo::gale;

// Exact Weisman & Klemp (1982) supercell sounding profiles
double wk_theta_prof(double z) {
    constexpr double z_tr  = 12000.0;
    constexpr double th0   = 300.0;
    constexpr double th_tr = 343.0;
    if (z <= z_tr) return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.25);
    return th_tr * std::exp((phys::g / (phys::cp * 213.0)) * (z - z_tr));
}

double wk_qv_prof(double z) {
    constexpr double z_tr = 12000.0;
    if (z >= z_tr) return 0.00005;
    const double rh     = 1.0 - 0.75 * std::pow(z / z_tr, 1.25);
    const double th     = wk_theta_prof(z);
    const double pi_est = std::max(0.2, 1.0 - (phys::g / (phys::cp * 310.0)) * z);
    const double T_est  = th * pi_est;
    const double p_est  = phys::p0 * std::pow(pi_est, phys::cp / phys::Rd);
    const double qs     = microphysics::qsat_from_es(
        microphysics::esat_liquid(static_cast<Real>(T_est)),
        static_cast<Real>(p_est));
    return std::min(0.014, rh * qs);
}

// =============================================================================
// Gate 2A: 3D P3 Hail Trajectories (Eq. 13) & Sparse 500 m Size Sorting
// =============================================================================
bool run_gate_2a() {
    std::cout << "\n=== Gate 2A: 3D P3 Hail Trajectories (Eq. 13) & Sparse 500 m Size Sorting ===\n";

    // -------------------------------------------------------------------------
    // 1. Exact analytic verification of Rasmussen-Heymsfield Eq. (13) melting
    //    at T = 288 K, D = 20 mm (including ventilation f_h, f_v & Q_acc)
    // -------------------------------------------------------------------------
    const double D_test   = 0.020;     // 20 mm hailstone [m]
    const double T_test   = 288.0;     // 14.85 C [K]
    const double p_test   = 92000.0;   // 920 hPa [Pa]
    const double qv_test  = 0.009;     // 9 g/kg
    const double qr_test  = 0.0015;    // 1.5 g/kg warm rain
    const double rho_test = p_test / (phys::Rd * T_test * (1.0 + phys::rv_rd_m1 * qv_test));

    double Re_test = 0.0;
    const double vt_test = hail_phys::hail_terminal_velocity(D_test, rho_test, T_test, Re_test);
    const double fh_an   = 0.78 + 0.308 * std::cbrt(0.71) * std::sqrt(Re_test);
    const double fv_an   = 0.78 + 0.308 * std::cbrt(0.60) * std::sqrt(Re_test);
    const double ka_an   = 0.0243 + 7.5e-5 * (T_test - phys::T0);
    const double Dv_an   = 2.11e-5 * std::pow(T_test / phys::T0, 1.94) * (101325.0 / p_test);
    const double rv_an   = rho_test * qv_test;
    const double rvs0_an = 611.2 / (phys::Rv * phys::T0);
    const double vt_r_an = std::min(8.5, 5.0 * std::sqrt(1.225 / rho_test));
    const double dm_acc  = 0.25 * phys::pi_num * D_test * D_test * rho_test * qr_test * std::max(0.0, vt_test - vt_r_an);
    const double Q_acc   = 4186.0 * (T_test - phys::T0) * dm_acc;
    const double dD_dt_analytic =
        -4.0 * std::max(fh_an * ka_an * (T_test - phys::T0) +
                            fv_an * phys::Lv * Dv_an * (rv_an - rvs0_an) +
                            Q_acc / (2.0 * phys::pi_num * D_test),
                        0.0) /
        (900.0 * phys::Lf * D_test);

    const double dD_dt_code =
        hail_phys::rasmussen_heymsfield_melting_dD_dt(D_test, T_test, p_test, rho_test, qv_test, qr_test);
    const double melt_rel_err = std::abs(dD_dt_code - dD_dt_analytic) /
                                std::max(1.0e-12, std::abs(dD_dt_analytic));

    // Verify wet-growth Schumann-Ludlam shedding cap activates at high supercooled LWC
    bool is_wet_high = false;
    const double dD_rim_high = hail_phys::kumjian_lombardo_riming_dD_dt(
        0.020, 266.15, 60000.0, 0.78, 0.0025, 0.006, 0.003, 0.0005, is_wet_high);
    bool is_wet_low = false;
    const double dD_rim_low = hail_phys::kumjian_lombardo_riming_dD_dt(
        0.010, 253.15, 50000.0, 0.68, 0.001, 0.0015, 0.0005, 0.0, is_wet_low);

    // -------------------------------------------------------------------------
    // 2. Live 3D Weisman-Klemp Supercell in Gale3DDycore + One-Way P3 Hail
    //    Tracker + Sparse 500 m Canvas (48x48x24 = 96x96 km = 3x3 = 9 tiles)
    // -------------------------------------------------------------------------
    GridConfig gcfg;
    gcfg.nx = 48;
    gcfg.ny = 48;
    gcfg.nz = 24;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 18000.0;
    gcfg.bc_x = BoundaryType::Periodic;
    gcfg.bc_y = BoundaryType::Periodic;

    Grid grid(gcfg);
    ReferenceState ref(grid);
    // Classic Great Plains EML severe-hail supercell sounding (steep mid-level lapse rate,
    // high CAPE, freezing level ~3.4 km AGL, rich supercooled liquid hail-growth zone)
    auto hail_theta_prof = [](double z) {
        constexpr double z_tr  = 11500.0;
        constexpr double th0   = 296.0;
        constexpr double th_tr = 333.0;
        if (z <= z_tr) return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.25);
        return th_tr * std::exp((phys::g / (phys::cp * 213.0)) * (z - z_tr));
    };
    auto hail_qv_prof = [&](double z) {
        constexpr double z_tr = 11500.0;
        if (z >= z_tr) return 0.00005;
        const double rh     = 1.0 - 0.70 * std::pow(z / z_tr, 1.25);
        const double th     = hail_theta_prof(z);
        const double pi_est = std::max(0.2, 1.0 - (phys::g / (phys::cp * 305.0)) * z);
        const double T_est  = th * pi_est;
        const double p_est  = phys::p0 * std::pow(pi_est, phys::cp / phys::Rd);
        const double qs     = microphysics::qsat_from_es(
            microphysics::esat_liquid(static_cast<Real>(T_est)),
            static_cast<Real>(p_est));
        return std::min(0.0150, rh * qs);
    };
    ref.init_from_profile(grid, hail_theta_prof, hail_qv_prof);

    State state(gcfg);
    state.init_moisture_from_ref(ref);
    state.sfc.init_defaults(296.0f, 296.0f);

    // Classic Weisman-Klemp quarter-circle turning supercell hodograph + warm trigger bubble
    const double xc = 36000.0;
    const double yc = 48000.0;
    auto h_zs  = grid.host_z_s();
    auto h_u   = Kokkos::create_mirror_view(state.u);
    auto h_v   = Kokkos::create_mirror_view(state.v);
    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);

    for (int k = 0; k < gcfg.nz; ++k) {
        const double z = static_cast<double>(h_zs(k, gcfg.ng, gcfg.ng));
        double u0 = 0.0, v0 = 0.0;
        if (z < 2000.0) {
            const double ang = 0.5 * phys::pi_num * (z / 2000.0);
            u0 = -7.0 + 7.0 * std::sin(ang);
            v0 =  7.0 * (1.0 - std::cos(ang));
        } else if (z < 7000.0) {
            u0 = 26.0 * ((z - 2000.0) / 5000.0);
            v0 = 7.0;
        } else {
            u0 = 26.0;
            v0 = 7.0;
        }
        // Storm-motion subtraction keeps storm centered inside the 3x3 tile grid
        u0 -= 7.0;
        v0 -= 3.0;

        for (int j = 0; j < gcfg.ny_tot(); ++j)
            for (int i = 0; i < gcfg.nx_tot() + 1; ++i)
                h_u(0, k, j, i) = static_cast<Real>(u0);
        for (int j = 0; j < gcfg.ny_tot() + 1; ++j)
            for (int i = 0; i < gcfg.nx_tot(); ++i)
                h_v(0, k, j, i) = static_cast<Real>(v0);

        for (int j = 0; j < gcfg.ny; ++j) {
            const double y = (j + 0.5) * gcfg.dy;
            const int gj = gcfg.ng + j;
            for (int i = 0; i < gcfg.nx; ++i) {
                const double x = (i + 0.5) * gcfg.dx;
                const int gi = gcfg.ng + i;
                const double r = std::sqrt(std::pow((x - xc) / 10000.0, 2) +
                                           std::pow((y - yc) / 10000.0, 2) +
                                           std::pow((z - 1500.0) / 1500.0, 2));
                if (r < 1.0) {
                    const double fac = std::cos(0.5 * phys::pi_num * r);
                    h_thp(0, k, gj, gi) = static_cast<Real>(3.2 * fac * fac);
                }
            }
        }
    }
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);
    Kokkos::deep_copy(state.theta_p, h_thp);
    bc::fill_dynamics_halos(state, gcfg);
    bc::fill_moisture_halos(state, gcfg);

    ModelConfig mcfg;
    mcfg.dt = 25.0;
    mcfg.rayleigh_depth = 4000.0;
    mcfg.rayleigh_tau = 180.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 2.5e8;

    GaleSettings gs;
    gs.cheb_outer_iters = 6;
    gs.n_fast_modes = 10;

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_tucker_audit_interval(120);
    dycore.reset_mass_baselines(state);

    SparseHazardCanvas500m canvas(gcfg.nx, gcfg.ny, gcfg.dx, gcfg.dy, true, true);
    HailTrackerConfig hcfg;
    hcfg.seed_w_min_ms    = 4.0;
    hcfg.embryo_d_min_mm  = 5.0;
    hcfg.embryo_d_max_mm  = 8.0;
    hcfg.embryos_per_cell = 4;
    hcfg.max_sub_dt_s     = 5.0;
    GaleHailTracker tracker(hcfg);

    // Evolve live 3D GALE supercell for 42 simulated minutes (100 steps x 25 s = 2500 s),
    // seeding embryos during growth/maturity and tracking full fallout onto 500 m canvas!
    // Record instantaneous mid-level updraft core (up_x, up_y) when each stone lands for
    // exact storm-relative hail size sorting verification!
    const double lx = gcfg.nx * gcfg.dx;
    const double ly = gcfg.ny * gcfg.dy;
    auto periodic_dist = [&](double x1, double y1, double x2, double y2) {
        double dx_p = x1 - x2;
        double dy_p = y1 - y2;
        if (dx_p > 0.5 * lx) dx_p -= lx;
        if (dx_p < -0.5 * lx) dx_p += lx;
        if (dy_p > 0.5 * ly) dy_p -= ly;
        if (dy_p < -0.5 * ly) dy_p += ly;
        return std::hypot(dx_p, dy_p);
    };

    double sum_dist_large = 0.0, sum_dist_small = 0.0;
    size_t cnt_large = 0, cnt_small = 0;
    double mean_melt_loss_mm = 0.0;
    size_t cnt_melted_partial = 0;
    double cur_up_x = xc, cur_up_y = yc;

    for (int step = 0; step < 100; ++step) {
        dycore.step(state, mcfg.dt);
        if (step >= 12 && step <= 52 && (step % 4 == 0)) {
            tracker.seed_embryos(grid, ref, state, 0);
        }
        if (step >= 12) {
            // Find instantaneous mid-level (3-9 km) updraft core position
            auto hw_cur = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
            double w_best = -1.0;
            for (int k = 4; k < gcfg.nz - 5; ++k) {
                for (int j = 0; j < gcfg.ny; ++j) {
                    for (int i = 0; i < gcfg.nx; ++i) {
                        const double wv = static_cast<double>(hw_cur(0, k, gcfg.ng + j, gcfg.ng + i));
                        if (wv > w_best) {
                            w_best = wv;
                            cur_up_x = (i + 0.5) * gcfg.dx;
                            cur_up_y = (j + 0.5) * gcfg.dy;
                        }
                    }
                }
            }

            const size_t prev_n = tracker.fallen().size();
            tracker.step(grid, ref, state, mcfg.dt, canvas, 0);
            for (size_t fi = prev_n; fi < tracker.fallen().size(); ++fi) {
                const auto& fh = tracker.fallen()[fi];
                const double d_up = periodic_dist(fh.x_m, fh.y_m, cur_up_x, cur_up_y);
                if (fh.diam_mm >= 14.0) {
                    sum_dist_large += d_up;
                    ++cnt_large;
                } else if (fh.diam_mm < 10.0) {
                    sum_dist_small += d_up;
                    ++cnt_small;
                }
                const double loss = fh.max_diam_mm - fh.diam_mm;
                if (loss > 0.05) {
                    mean_melt_loss_mm += loss;
                    ++cnt_melted_partial;
                }
            }
        }
        if (step >= 16 && (step % 5 == 0)) {
            canvas.update_convective_swaths(grid, ref, state, 0, 25.0f, 10.0f);
        }
    }
    const double mean_dist_large_km = (cnt_large > 0) ? (sum_dist_large / (1000.0 * cnt_large)) : 999.0;
    const double mean_dist_small_km = (cnt_small > 0) ? (sum_dist_small / (1000.0 * cnt_small)) : 0.0;
    if (cnt_melted_partial > 0) mean_melt_loss_mm /= static_cast<double>(cnt_melted_partial);

    const auto mem_rep = canvas.memory_report();

    std::cout << std::scientific << std::setprecision(3)
              << "  Eq. (13) melting (288K, 20mm): dD/dt=" << dD_dt_code << " m/s (rel err=" << melt_rel_err << ")\n"
              << std::fixed << std::setprecision(2)
              << "  Wet-growth SL cap check      : high-LWC wet=" << (is_wet_high ? "YES" : "NO")
              << " (" << 1.0e3 * 60.0 * dD_rim_high << " mm/min), low-LWC wet=" << (is_wet_low ? "YES" : "NO")
              << " (" << 1.0e3 * 60.0 * dD_rim_low << " mm/min)\n"
              << "  Hailstones seeded / fallen   : " << tracker.total_seeded() << " / " << tracker.total_fallen()
              << " (melted out=" << tracker.total_melted() << ")\n"
              << "  Max aloft / surface D_sfc    : " << tracker.max_aloft_diam_mm() << " / "
              << tracker.max_surface_diam_mm() << " mm (mean melt loss=" << mean_melt_loss_mm << " mm)\n"
              << "  Size sorting dist to updraft : large(>=14mm)=" << mean_dist_large_km
              << " km (n=" << cnt_large << ") < small(<10mm)=" << mean_dist_small_km
              << " km (n=" << cnt_small << ")\n"
              << "  500 m canvas peaks           : D_sfc=" << canvas.max_hail_diam_mm()
              << " mm, E_k=" << canvas.max_hail_ke() << " J, UH=" << canvas.max_uh_2_5()
              << " m^2/s^2, Outflow=" << canvas.max_outflow_flux() << " Pa\n"
              << "  Sparse 500 m tile memory     : " << mem_rep.active_tiles << "/" << mem_rep.total_tiles
              << " tiles (" << 100.0 * mem_rep.active_fraction << "%, "
              << (mem_rep.allocated_bytes / 1024.0) << " KB vs "
              << (mem_rep.dense_equivalent_bytes / 1024.0) << " KB dense, "
              << mem_rep.memory_savings_ratio << "x savings)\n";

    const bool ok = (melt_rel_err < 1.0e-6) &&
                    (dD_dt_code < -1.0e-6) &&
                    is_wet_high && !is_wet_low &&
                    (tracker.max_aloft_diam_mm() > 20.0) &&
                    (tracker.max_surface_diam_mm() > 18.0) &&
                    (cnt_melted_partial > 0) &&
                    (cnt_large >= 5) && (cnt_small >= 5) &&
                    (mean_dist_large_km < mean_dist_small_km) &&
                    (canvas.max_hail_diam_mm() > 18.0f) &&
                    (canvas.max_hail_ke() > 0.5f) &&
                    (canvas.max_uh_2_5() > 25.0f) &&
                    (canvas.max_outflow_flux() > 10.0f) &&
                    (mem_rep.active_tiles > 0u) &&
                    (mem_rep.active_tiles < mem_rep.total_tiles);

    std::cout << (ok ? "  [PASS] Gate 2A verified!\n" : "  [FAIL] Gate 2A failed!\n");
    return ok;
}

// =============================================================================
// Gate 2B: Okubo-Weiss lambda_ci & Flux-Form Resolved Vorticity Budgets (Eq. 14)
// =============================================================================
bool run_gate_2b() {
    std::cout << "\n=== Gate 2B: Okubo-Weiss lambda_ci & Flux-Form Resolved Vorticity Budgets (Eq. 14) ===\n";

    // -------------------------------------------------------------------------
    // 1. Exact analytical Okubo-Weiss swirling strength unit tests (< 1e-12)
    // -------------------------------------------------------------------------
    const double S_shear = 0.015;
    // Pure shear: u = S*y, v = 0 => du/dx=0, du/dy=S, dv/dx=0, dv/dy=0
    const double lci_pure_shear = compute_okubo_weiss_lambda_ci(0.0, S_shear, 0.0, 0.0);

    // Solid-body rotation: u = -Omega*y, v = Omega*x => du/dx=0, du/dy=-Omega, dv/dx=Omega, dv/dy=0
    const double Omega_pos = 0.0085;
    const double lci_rot_pos = compute_okubo_weiss_lambda_ci(0.0, -Omega_pos, Omega_pos, 0.0);
    const double lci_rot_neg = compute_okubo_weiss_lambda_ci(0.0,  Omega_pos, -Omega_pos, 0.0);
    const double err_shear   = std::abs(lci_pure_shear);
    const double err_rot_pos = std::abs(lci_rot_pos - Omega_pos);
    const double err_rot_neg = std::abs(lci_rot_neg + Omega_pos);

    // -------------------------------------------------------------------------
    // 2. Forward-flank supercell Lagrangian vorticity budget integration
    // -------------------------------------------------------------------------
    GridConfig gcfg;
    gcfg.nx = 32;
    gcfg.ny = 32;
    gcfg.nz = 20;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 14000.0;
    gcfg.bc_x = BoundaryType::Periodic;
    gcfg.bc_y = BoundaryType::Periodic;

    Grid grid(gcfg);
    ReferenceState ref(grid);
    ref.init_from_profile(grid, wk_theta_prof, wk_qv_prof);

    State state(gcfg);
    state.init_moisture_from_ref(ref);
    state.sfc.init_defaults(299.0f, 299.0f);

    const double xc = 32000.0;
    const double yc = 32000.0;
    auto h_zs  = grid.host_z_s();
    auto h_u   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.u);
    auto h_v   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
    auto h_w   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
    auto h_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    auto h_tke = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.tke);

    for (int k = 0; k < gcfg.nz; ++k) {
        for (int j = 0; j < gcfg.ny; ++j) {
            const int gj = gcfg.ng + j;
            const double y = (j + 0.5) * gcfg.dy;
            for (int i = 0; i < gcfg.nx; ++i) {
                const int gi = gcfg.ng + i;
                const double x = (i + 0.5) * gcfg.dx;
                const double z = static_cast<double>(h_zs(k, gj, gi));

                // Low-level clockwise-veering hodograph (strong 0-1 km streamwise vorticity!)
                const double z1 = std::min(1.0, z / 1500.0);
                const double u_env = -10.0 + 18.0 * z1 + 10.0 * std::max(0.0, (z - 1500.0) / 8000.0);
                const double v_env =  12.0 * std::sin(0.5 * phys::pi_num * z1) + 4.0 * (1.0 - z1);

                const double dx_c = x - xc;
                const double dy_c = y - yc;
                const double r2   = dx_c * dx_c + dy_c * dy_c;

                // Rotating supercell updraft + converging low-level inflow
                const double z_up = std::sin(phys::pi_num * std::min(1.0, z / 12000.0));
                const double g_up = std::exp(-r2 / (6500.0 * 6500.0));
                const double v_rot = 12.0 * std::exp(-std::pow((z - 3000.0) / 2500.0, 2)) *
                                     std::exp(-r2 / (5500.0 * 5500.0));
                const double u_rot = -v_rot * (dy_c / 5500.0);
                const double v_rt  =  v_rot * (dx_c / 5500.0);

                // Low-level inflow convergence toward updraft core
                const double z_in = std::exp(-z / 2000.0);
                const double u_in = -5.0 * z_in * (dx_c / 8000.0) * std::exp(-r2 / (12000.0 * 12000.0));
                const double v_in = -5.0 * z_in * (dy_c / 8000.0) * std::exp(-r2 / (12000.0 * 12000.0));

                h_u(0, k, gj, gi)     = static_cast<Real>(u_env + u_rot + u_in);
                h_u(0, k, gj, gi + 1) = static_cast<Real>(u_env + u_rot + u_in);
                h_v(0, k, gj, gi)     = static_cast<Real>(v_env + v_rt  + v_in);
                h_v(0, k, gj + 1, gi) = static_cast<Real>(v_env + v_rt  + v_in);
                h_w(0, k + 1, gj, gi) = static_cast<Real>(20.0 * g_up * std::max(0.0, z_up));

                // Sharp forward-flank cold pool (north/east of updraft -> strong baroclinic gradient!)
                // Cold air to the north (y > yc + 2 km) creates d(rho)/dy > 0 => baroclinic omega_x < 0
                // aligned streamwise with easterly storm-relative forward-flank inflow (u_sr < 0)!
                const double ffgf_y = 0.5 * (1.0 + std::tanh((y - (yc + 2500.0)) / 3000.0));
                const double ffgf_x = std::exp(-std::pow((x - (xc + 5000.0)) / 14000.0, 2));
                const double th_cp  = -6.5 * ffgf_y * ffgf_x * std::exp(-z / 1800.0);
                const double th_up  =  3.0 * g_up * std::exp(-std::pow((z - 4000.0) / 3000.0, 2));

                h_thp(0, k, gj, gi) = static_cast<Real>(th_cp + th_up);
                h_tke(0, k, gj, gi) = static_cast<Real>(0.5 + 2.0 * std::exp(-z / 1500.0));
            }
        }
    }
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);
    Kokkos::deep_copy(state.w, h_w);
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.tke, h_tke);
    hydrostatic_terrain_rebalance(grid, ref, state, false);
    bc::fill_dynamics_halos(state, gcfg);

    ModelConfig mcfg;
    mcfg.dt = 15.0;
    mcfg.rayleigh_depth = 3000.0;
    mcfg.rayleigh_tau = 180.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = false;

    GaleSettings gs;
    gs.cheb_outer_iters = 6;

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.import_from_state(state);

    // Storm motion vector (right-moving supercell)
    const double u_storm = 6.0;
    const double v_storm = 2.0;

    // 0-1 km streamwise vorticity ingestion diagnostic
    std::vector<double> srh_0_1, oms_0_1;
    compute_streamwise_ingestion_0_1km(grid, ref, state, 0, u_storm, v_storm, srh_0_1, oms_0_1);
    const double max_srh_0_1 = *std::max_element(srh_0_1.begin(), srh_0_1.end());
    const double max_oms_0_1 = *std::max_element(oms_0_1.begin(), oms_0_1.end());

    // Seed forward-flank inflow parcels traversing the cold-pool baroclinic zone into the updraft
    GaleVorticityBudget vbud;
    vbud.seed_box(grid, ref, state,
                  xc - 4000.0, xc + 14000.0,
                  yc - 4000.0, yc + 8000.0,
                  250.0, 1400.0,
                  5, 5, 3,
                  u_storm, v_storm, 0);

    for (int s = 0; s < 10; ++s) {
        dycore.step(state, 15.0);
        vbud.step(grid, ref, mcfg, state, 15.0, u_storm, v_storm, 0);
    }

    // Aggregate diagnostics across all parcels
    bool   all_finite         = true;
    double max_abs_total      = 0.0;
    double max_streamwise_bar = -1.0e9;
    double max_z_tilt         = -1.0e9;
    double rms_pbl_sq         = 0.0;
    double rms_smag_sq        = 0.0;
    double rms_diff_sq        = 0.0;
    double max_parcel_lci     = 0.0;

    for (const auto& vp : vbud.parcels()) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(vp.domega_total[c]) || !std::isfinite(vp.domega_baroclinic[c]) ||
                !std::isfinite(vp.domega_pbl[c]) || !std::isfinite(vp.domega_smag[c])) {
                all_finite = false;
            }
            max_abs_total = std::max(max_abs_total, std::abs(vp.domega_total[c]));
            rms_pbl_sq   += vp.domega_pbl[c] * vp.domega_pbl[c];
            rms_smag_sq  += vp.domega_smag[c] * vp.domega_smag[c];
            const double d = vp.domega_pbl[c] - vp.domega_smag[c];
            rms_diff_sq  += d * d;
        }
        max_streamwise_bar = std::max(max_streamwise_bar, vp.streamwise_baro_accum);
        max_z_tilt         = std::max(max_z_tilt, vp.domega_z_tilting);
        max_parcel_lci     = std::max(max_parcel_lci, vp.max_abs_lambda_ci);
    }

    const double inv_n3 = 1.0 / static_cast<double>(3u * std::max<size_t>(1u, vbud.parcel_count()));
    const double rms_pbl  = std::sqrt(rms_pbl_sq * inv_n3);
    const double rms_smag = std::sqrt(rms_smag_sq * inv_n3);
    const double rms_sep  = std::sqrt(rms_diff_sq * inv_n3) / std::max(1.0e-18, rms_pbl + rms_smag);

    std::cout << std::scientific << std::setprecision(3)
              << "  Okubo-Weiss pure shear err   : " << err_shear << " (exact 0.0)\n"
              << "  Okubo-Weiss solid-body err   : +" << err_rot_pos << " / -" << err_rot_neg << "\n"
              << std::fixed << std::setprecision(2)
              << "  0-1 km streamwise ingestion  : max SRH_0-1=" << max_srh_0_1
              << " m^2/s^2, max <omega_s>=" << std::scientific << max_oms_0_1 << " s^-1\n"
              << "  Parcel budget bound (150s)   : max|d_omega_tot|=" << max_abs_total
              << " s^-1 (finite=" << (all_finite ? "YES" : "NO") << ", max|lambda_ci|=" << max_parcel_lci << " s^-1)\n"
              << "  Streamwise baroclinic / tilt : max baro_s=+" << max_streamwise_bar
              << " s^-1, max tilt_z=+" << max_z_tilt << " s^-1\n"
              << "  PBL curl vs Smag curl (RMS)  : PBL=" << rms_pbl << ", Smag=" << rms_smag
              << " s^-1 (separation=" << std::fixed << std::setprecision(3) << rms_sep << ")\n";

    const bool ok = (err_shear < 1.0e-12) &&
                    (err_rot_pos < 1.0e-12) &&
                    (err_rot_neg < 1.0e-12) &&
                    all_finite &&
                    (max_abs_total > 1.0e-4 && max_abs_total < 0.25) &&
                    (max_streamwise_bar > 1.0e-4) &&
                    (max_z_tilt > 1.0e-4) &&
                    (rms_pbl > 1.0e-7) &&
                    (rms_smag > 1.0e-7) &&
                    (rms_sep > 0.10) &&
                    (max_srh_0_1 > 40.0);

    std::cout << (ok ? "  [PASS] Gate 2B verified!\n" : "  [FAIL] Gate 2B failed!\n");
    return ok;
}

// =============================================================================
// Gate 2C: Horizontal-SO(2) Polar Rotation & Hydrostatic-Rebalanced 4D-MM-LETKF
// =============================================================================
bool run_gate_2c() {
    std::cout << "\n=== Gate 2C: Horizontal-SO(2) Polar Rotation & 4D-MM-LETKF Twin Experiment ===\n";

    // -------------------------------------------------------------------------
    // Part 1: Exact SO(2) orthogonality, |u_h| preservation, and ZERO spurious
    //         vertical velocity under a 50 m/s vertically sheared horizontal jet!
    // -------------------------------------------------------------------------
    {
        GridConfig jcfg;
        jcfg.nx = 24;
        jcfg.ny = 24;
        jcfg.nz = 20;
        jcfg.dx = 2000.0;
        jcfg.dy = 2000.0;
        jcfg.z_top = 15000.0;
        jcfg.bc_x = BoundaryType::Periodic;
        jcfg.bc_y = BoundaryType::Periodic;

        Grid jgrid(jcfg);
        ReferenceState jref(jgrid);
        jref.init_constant_N(jgrid, 300.0, 0.01);

        State jsrc(jcfg), jdst(jcfg);
        auto h_zs = jgrid.host_z_s();
        auto h_u  = Kokkos::create_mirror_view(jsrc.u);
        auto h_v  = Kokkos::create_mirror_view(jsrc.v);

        // 50 m/s vertically sheared horizontal jet, strictly w = 0.0
        for (int k = 0; k < jcfg.nz; ++k) {
            const double z = static_cast<double>(h_zs(k, jcfg.ng, jcfg.ng));
            const double fz = z / jcfg.z_top;
            const double u_jet = 10.0 + 40.0 * fz;                 // 10 -> 50 m/s vertical shear!
            const double v_jet = 15.0 * std::sin(phys::pi_num * fz);
            for (int j = 0; j < jcfg.ny_tot(); ++j) {
                for (int i = 0; i <= jcfg.nx_tot(); ++i) h_u(0, k, j, i) = static_cast<Real>(u_jet);
            }
            for (int j = 0; j <= jcfg.ny_tot(); ++j) {
                for (int i = 0; i < jcfg.nx_tot(); ++i) h_v(0, k, j, i) = static_cast<Real>(v_jet);
            }
        }
        Kokkos::deep_copy(jsrc.u, h_u);
        Kokkos::deep_copy(jsrc.v, h_v);
        Kokkos::deep_copy(jsrc.w, Real(0.0));

        // Strongly curved & vertically sheared 3D horizontal diffeomorphism phi_h(x, y, z)
        HorizontalMorphField morph(jcfg);
        const double lx = jcfg.nx * jcfg.dx;
        const double ly = jcfg.ny * jcfg.dy;
        for (int k = 0; k < jcfg.nz; ++k) {
            const double fz = static_cast<double>(k) / static_cast<double>(jcfg.nz - 1);
            for (int j = 0; j < jcfg.ny; ++j) {
                const double y = (j + 0.5) * jcfg.dy;
                for (int i = 0; i < jcfg.nx; ++i) {
                    const double x = (i + 0.5) * jcfg.dx;
                    // Large vertical shear in horizontal displacement + curl/rotation
                    morph.dx_at(k, j, i) = 3200.0 * (0.4 + 0.6 * fz) * std::sin(2.0 * phys::pi_num * y / ly);
                    morph.dy_at(k, j, i) = 2800.0 * (1.0 - 0.5 * fz) * std::cos(2.0 * phys::pi_num * x / lx);
                }
            }
        }
        const double min_det = morph.enforce_diffeomorphism(0.25);
        const double ortho_err = morph.max_so2_ortho_error();

        // Pointwise FP64 speed-preservation & zero-w check across all grid points
        double max_spd_err_fp64 = 0.0;
        double max_w_pt_fp64    = 0.0;
        for (int k = 0; k < jcfg.nz; ++k) {
            const double z = static_cast<double>(h_zs(k, jcfg.ng, jcfg.ng));
            const double fz = z / jcfg.z_top;
            const double u_jet = 10.0 + 40.0 * fz;
            const double v_jet = 15.0 * std::sin(phys::pi_num * fz);
            const double spd0  = std::hypot(u_jet, v_jet);
            for (int j = 0; j < jcfg.ny; ++j) {
                for (int i = 0; i < jcfg.nx; ++i) {
                    double f00, f01, f10, f11, c_th, s_th;
                    morph.jacobian_at(k, j, i, f00, f01, f10, f11);
                    polar_decompose_so2(f00, f01, f10, f11, c_th, s_th);
                    double uo = 0.0, vo = 0.0, wo = 0.0;
                    morph_velocity_so2(c_th, s_th, u_jet, v_jet, 0.0, uo, vo, wo);
                    max_spd_err_fp64 = std::max(max_spd_err_fp64, std::abs(std::hypot(uo, vo) - spd0));
                    max_w_pt_fp64    = std::max(max_w_pt_fp64, std::abs(wo));
                }
            }
        }

        // Full 3D State morph of the 50 m/s vertically sheared jet
        morph.apply_to_member(jgrid, jref, jsrc, 0, jdst, 0);
        auto h_wd = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, jdst.w);
        double max_spurious_w = 0.0;
        for (int k = 0; k <= jcfg.nz; ++k)
            for (int j = 0; j < jcfg.ny_tot(); ++j)
                for (int i = 0; i < jcfg.nx_tot(); ++i)
                    max_spurious_w = std::max(max_spurious_w, std::abs(static_cast<double>(h_wd(0, k, j, i))));

        std::cout << std::scientific << std::setprecision(4)
                  << "  SO(2) ||R^T R - I||_F max    : " << ortho_err << " (min det=" << std::fixed << std::setprecision(3) << min_det << ")\n"
                  << std::scientific << std::setprecision(4)
                  << "  50 m/s jet |u_h| err (FP64)  : " << max_spd_err_fp64 << " m/s\n"
                  << "  50 m/s jet spurious max|w|   : " << max_spurious_w << " m/s (pointwise=" << max_w_pt_fp64 << ")\n";

        if (!(ortho_err < 1.0e-13 && min_det > 0.25 && max_spd_err_fp64 < 1.0e-12 &&
              max_spurious_w == 0.0 && max_w_pt_fp64 == 0.0)) {
            std::cerr << "  [FAIL] Gate 2C Part 1 (Horizontal-SO(2) polar rotation) failed!\n";
            return false;
        }
    }

    // -------------------------------------------------------------------------
    // Part 2: 8-Member 3D Position-Displaced Storm Twin Experiment over Sloped
    //         SLEVE Terrain (4D-MM-LETKF vs Standard Eulerian LETKF + dt=60s!)
    // -------------------------------------------------------------------------
    GridConfig cfg;
    cfg.nx = 32;
    cfg.ny = 32;
    cfg.nz = 20;
    cfg.n_ens = 8;
    cfg.dx = 2000.0;
    cfg.dy = 2000.0;
    cfg.z_top = 14000.0;
    cfg.dz_stretch = 1.4;
    cfg.sleve_s1 = 9000.0;
    cfg.sleve_s2 = 3000.0;
    cfg.bc_x = BoundaryType::Periodic;
    cfg.bc_y = BoundaryType::Periodic;

    Grid grid(cfg);
    // Sloped 3D SLEVE mountain ridge (h_max = 1200 m) across the storm track
    {
        auto h_topo = Kokkos::create_mirror_view(grid.h_topo);
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            const double y = (j - cfg.ng + 0.5) * cfg.dy;
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                const double x = (i - cfg.ng + 0.5) * cfg.dx;
                const double dx_m = x - 34000.0;
                const double dy_m = y - 34000.0;
                const double h_val = 1200.0 * std::exp(-(dx_m * dx_m / (14000.0 * 14000.0) +
                                                         dy_m * dy_m / (18000.0 * 18000.0)));
                h_topo(j, i) = static_cast<Real>(h_val);
            }
        }
        grid.set_terrain(h_topo);
    }

    ReferenceState ref(grid);
    ref.init_from_profile(grid, wk_theta_prof, wk_qv_prof);

    // Build synthetic 3D storm builder (populates member e centered at (cx, cy) with amplitude amp)
    auto h_zs = grid.host_z_s();
    auto h_zw = grid.host_z_w();
    auto h_qvb = ref.host_qv_bar();
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();

    auto populate_storm = [&](State& st, int e, double cx, double cy, double amp, double env_th_bias) {
        const double lx = cfg.nx * cfg.dx;
        const double ly = cfg.ny * cfg.dy;
        auto hu   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.u);
        auto hv   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.v);
        auto hw   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.w);
        auto hthp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.theta_p);
        auto hqv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qv);
        auto hqc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qc);
        auto hqr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qr);
        auto hnr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.nr);
        auto hqi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qi);
        auto hqir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qir);
        auto hbir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.bir);
        auto hni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.ni);
        auto ht2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.sfc.t2m);
        auto hq2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.sfc.q2m);
        auto hu10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.sfc.u10m);
        auto hv10 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.sfc.v10m);

        for (int j = 0; j < cfg.ny; ++j) {
            const int gj = cfg.ng + j;
            const double y = (j + 0.5) * cfg.dy;
            double dy_p = y - cy;
            if (dy_p > 0.5 * ly) dy_p -= ly;
            if (dy_p < -0.5 * ly) dy_p += ly;

            for (int i = 0; i < cfg.nx; ++i) {
                const int gi = cfg.ng + i;
                const double x = (i + 0.5) * cfg.dx;
                double dx_p = x - cx;
                if (dx_p > 0.5 * lx) dx_p -= lx;
                if (dx_p < -0.5 * lx) dx_p += lx;

                const double r2 = dx_p * dx_p + dy_p * dy_p;
                const double g_core = std::exp(-r2 / (5500.0 * 5500.0));
                const double g_wide = std::exp(-r2 / (7500.0 * 7500.0));
                const double z0 = static_cast<double>(h_zw(0, gj, gi));

                for (int k = 0; k < cfg.nz; ++k) {
                    const double zagl = static_cast<double>(h_zs(k, gj, gi)) - z0;
                    const double u_bg = 6.0 + 10.0 * std::min(1.0, zagl / 8000.0);
                    const double v_bg = 3.0;

                    // Rotating mesocyclone
                    const double z_vort = std::exp(-std::pow((zagl - 3000.0) / 2600.0, 2));
                    const double v_rot  = amp * 8.0 * z_vort * g_core;
                    const double u_val  = u_bg - v_rot * (dy_p / 5500.0);
                    const double v_val  = v_bg + v_rot * (dx_p / 5500.0);

                    hu(e, k, gj, gi)     = static_cast<Real>(u_val);
                    hu(e, k, gj, gi + 1) = static_cast<Real>(u_val);
                    hv(e, k, gj, gi)     = static_cast<Real>(v_val);
                    hv(e, k, gj + 1, gi) = static_cast<Real>(v_val);

                    const double z_up = std::sin(phys::pi_num * std::min(1.0, zagl / 11000.0));
                    hw(e, k + 1, gj, gi) = static_cast<Real>(amp * 10.0 * g_core * std::max(0.0, z_up));

                    // Cold pool near surface + mid-level warm core
                    const double th_cp = -amp * 4.5 * g_wide * std::exp(-zagl / 1600.0);
                    const double th_wc =  amp * 3.5 * g_core * std::exp(-std::pow((zagl - 4800.0) / 2600.0, 2));
                    hthp(e, k, gj, gi) = static_cast<Real>(env_th_bias + th_cp + th_wc);

                    // Moisture plume + P3 rain/ice reflectivity core
                    const double qv_plume = amp * 0.0025 * g_wide * std::exp(-zagl / 4000.0);
                    hqv(e, k, gj, gi) = static_cast<Real>(std::max(0.0, static_cast<double>(h_qvb(k, gj, gi)) + qv_plume));

                    const double qr_v = amp * 0.0040 * g_core * std::exp(-std::pow((zagl - 2500.0) / 2400.0, 2));
                    const double qi_v = amp * 0.0030 * g_core * std::exp(-std::pow((zagl - 6200.0) / 2400.0, 2));
                    hqc(e, k, gj, gi)  = static_cast<Real>(amp * 0.0020 * g_core * std::exp(-std::pow((zagl - 4200.0) / 2200.0, 2)));
                    hqr(e, k, gj, gi)  = static_cast<Real>(qr_v);
                    hnr(e, k, gj, gi)  = (qr_v > 1.0e-7) ? Real(3.0e3) : Real(0.0);
                    hqi(e, k, gj, gi)  = static_cast<Real>(qi_v);
                    hqir(e, k, gj, gi) = static_cast<Real>(0.85 * qi_v);
                    hbir(e, k, gj, gi) = static_cast<Real>((0.85 * qi_v) / 600.0);
                    hni(e, k, gj, gi)  = (qi_v > 1.0e-7) ? Real(2.0e3) : Real(0.0);
                }

                // Consistent 2m/10m surface fields reflecting the cold pool & outflow
                const double t0 = static_cast<double>(h_thb(0, gj, gi) + hthp(e, 0, gj, gi)) *
                                  static_cast<double>(h_pib(0, gj, gi));
                ht2(e, gj, gi)  = static_cast<Real>(t0);
                hq2(e, gj, gi)  = hqv(e, 0, gj, gi);
                hu10(e, gj, gi) = hu(e, 0, gj, gi);
                hv10(e, gj, gi) = hv(e, 0, gj, gi);
            }
        }

        Kokkos::deep_copy(st.u, hu);
        Kokkos::deep_copy(st.v, hv);
        Kokkos::deep_copy(st.w, hw);
        Kokkos::deep_copy(st.theta_p, hthp);
        Kokkos::deep_copy(st.qv, hqv);
        Kokkos::deep_copy(st.qc, hqc);
        Kokkos::deep_copy(st.qr, hqr);
        Kokkos::deep_copy(st.nr, hnr);
        Kokkos::deep_copy(st.qi, hqi);
        Kokkos::deep_copy(st.qir, hqir);
        Kokkos::deep_copy(st.bir, hbir);
        Kokkos::deep_copy(st.ni, hni);
        Kokkos::deep_copy(st.sfc.t2m, ht2);
        Kokkos::deep_copy(st.sfc.q2m, hq2);
        Kokkos::deep_copy(st.sfc.u10m, hu10);
        Kokkos::deep_copy(st.sfc.v10m, hv10);
    };

    // Build Gale3DDycore & Helmholtz operator for dt = 60 s over the sloped SLEVE ridge
    ModelConfig mcfg;
    mcfg.dt = 60.0;
    mcfg.rayleigh_depth = 3500.0;
    mcfg.rayleigh_tau = 200.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = false;  // Keep dry+moist-vapor dynamics clean for shock audit at dt=60s

    GaleSettings gs;
    gs.cheb_outer_iters = 8;

    Gale3DDycore dycore(grid, ref, mcfg, gs);

    // 1. Truth ("Nature Run"): storm at (40 km, 38 km), amp = 1.0
    GridConfig truth_cfg = cfg;
    truth_cfg.n_ens = 1;
    Grid truth_grid(truth_cfg);
    {
        auto h_t = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.h_topo);
        truth_grid.set_terrain(h_t);
    }
    ReferenceState truth_ref(truth_grid);
    truth_ref.init_from_profile(truth_grid, wk_theta_prof, wk_qv_prof);
    State truth(truth_cfg);
    truth.init_moisture_from_ref(truth_ref);
    truth.sfc.init_defaults(299.0f, 299.0f);

    const double true_x = 40000.0;
    const double true_y = 38000.0;
    populate_storm(truth, 0, true_x, true_y, 1.0, 0.0);
    hydrostatic_terrain_rebalance(truth_grid, truth_ref, truth, true);
    bc::fill_dynamics_halos(truth, truth_cfg);
    bc::fill_moisture_halos(truth, truth_cfg);

    // 2. 8-member prior ensemble: displaced by ~10.8 km (mean at (31 km, 32 km)) + position & amplitude spread!
    State prior_morph(cfg);
    prior_morph.init_moisture_from_ref(ref);
    prior_morph.sfc.init_defaults(299.0f, 299.0f);

    std::mt19937_64 rng(20261215ULL);
    std::normal_distribution<double> n01(0.0, 1.0);

    const double bg_mean_x = 30500.0;  // 9.5 km west of truth
    const double bg_mean_y = 32000.0;  // 6.0 km south of truth => ~11.2 km total displacement!
    for (int e = 0; e < cfg.n_ens; ++e) {
        const double ex  = bg_mean_x + 2200.0 * n01(rng);
        const double ey  = bg_mean_y + 2200.0 * n01(rng);
        const double amp = std::max(0.60, std::min(1.35, 0.85 + 0.16 * n01(rng)));
        const double tb  = 0.25 * n01(rng);
        populate_storm(prior_morph, e, ex, ey, amp, tb);
    }
    hydrostatic_terrain_rebalance(grid, ref, prior_morph, true);
    bc::fill_dynamics_halos(prior_morph, cfg);
    bc::fill_moisture_halos(prior_morph, cfg);

    // Clone identical prior ensemble for standard Eulerian LETKF baseline
    State prior_euler(cfg);
    prior_euler.init_moisture_from_ref(ref);
    prior_euler.sfc.init_defaults(299.0f, 299.0f);
    Kokkos::deep_copy(prior_euler.u, prior_morph.u);
    Kokkos::deep_copy(prior_euler.v, prior_morph.v);
    Kokkos::deep_copy(prior_euler.w, prior_morph.w);
    Kokkos::deep_copy(prior_euler.theta_p, prior_morph.theta_p);
    Kokkos::deep_copy(prior_euler.pi_p, prior_morph.pi_p);
    Kokkos::deep_copy(prior_euler.qv, prior_morph.qv);
    Kokkos::deep_copy(prior_euler.qc, prior_morph.qc);
    Kokkos::deep_copy(prior_euler.qr, prior_morph.qr);
    Kokkos::deep_copy(prior_euler.nr, prior_morph.nr);
    Kokkos::deep_copy(prior_euler.qi, prior_morph.qi);
    Kokkos::deep_copy(prior_euler.qir, prior_morph.qir);
    Kokkos::deep_copy(prior_euler.bir, prior_morph.bir);
    Kokkos::deep_copy(prior_euler.ni, prior_morph.ni);
    Kokkos::deep_copy(prior_euler.sfc.t2m, prior_morph.sfc.t2m);
    Kokkos::deep_copy(prior_euler.sfc.q2m, prior_morph.sfc.q2m);
    Kokkos::deep_copy(prior_euler.sfc.u10m, prior_morph.sfc.u10m);
    Kokkos::deep_copy(prior_euler.sfc.v10m, prior_morph.sfc.v10m);

    // 3. Generate synthetic radar (dBZ, W3D, U3D, V3D) + surface (T2m) observations from Truth
    std::vector<da::Observation> obs;
    {
        auto ht_rhob = truth_ref.host_rho_bar();
        auto ht_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.qr);
        auto ht_nr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.nr);
        auto ht_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.qi);
        auto ht_qir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.qir);
        auto ht_bir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.bir);
        auto ht_ni   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.ni);
        auto ht_u    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.u);
        auto ht_v    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.v);
        auto ht_w    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.w);
        auto ht_t2m  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.sfc.t2m);

        // Radar & wind network covering storm neighborhood + surrounding clear air
        for (int j = 8; j <= 26; j += 3) {
            const int gj = cfg.ng + j;
            for (int i = 8; i <= 26; i += 3) {
                const int gi = cfg.ng + i;
                const Real xm = static_cast<Real>((i + 0.5) * cfg.dx);
                const Real ym = static_cast<Real>((j + 0.5) * cfg.dy);
                const double z0 = static_cast<double>(h_zw(0, gj, gi));

                // Surface T2m station (captures cold pool placement!)
                {
                    da::Observation o;
                    o.x_m = xm;
                    o.y_m = ym;
                    o.z_m = 2.0f;
                    o.value = ht_t2m(0, gj, gi) + static_cast<Real>(0.25 * n01(rng));
                    o.error_std = 0.5f;
                    o.land_mask = 1.0f;
                    o.type = static_cast<int>(da::ObsType::T2m);
                    obs.push_back(o);
                }

                // 3D Radar reflectivity + Doppler u/v/w at ~2.5 km AGL (k = 5)
                const int k_obs = 5;
                const Real z_agl = static_cast<Real>(static_cast<double>(h_zs(k_obs, gj, gi)) - z0);
                {
                    const Real dbz = ensemble::compute_p3_reflectivity_dbz(
                        ht_rhob(k_obs, gj, gi), ht_qr(0, k_obs, gj, gi), ht_nr(0, k_obs, gj, gi),
                        ht_qi(0, k_obs, gj, gi), ht_qir(0, k_obs, gj, gi),
                        ht_bir(0, k_obs, gj, gi), ht_ni(0, k_obs, gj, gi));
                    da::Observation o;
                    o.x_m = xm;
                    o.y_m = ym;
                    o.z_m = z_agl;
                    o.value = dbz + static_cast<Real>(1.0 * n01(rng));
                    o.error_std = 3.0f;
                    o.type = static_cast<int>(da::ObsType::RadarDBZ);
                    obs.push_back(o);
                }
                if ((i + j) % 2 == 0) {
                    const Real u_val = Real(0.5) * (ht_u(0, k_obs, gj, gi) + ht_u(0, k_obs, gj, gi + 1));
                    const Real v_val = Real(0.5) * (ht_v(0, k_obs, gj, gi) + ht_v(0, k_obs, gj + 1, gi));
                    const Real w_val = Real(0.5) * (ht_w(0, k_obs, gj, gi) + ht_w(0, k_obs + 1, gj, gi));

                    da::Observation ou{xm, ym, z_agl, u_val + static_cast<Real>(0.4 * n01(rng)), 1.0f, 1.0f,
                                       static_cast<int>(da::ObsType::U3D), 0.0f};
                    da::Observation ov{xm, ym, z_agl, v_val + static_cast<Real>(0.4 * n01(rng)), 1.0f, 1.0f,
                                       static_cast<int>(da::ObsType::V3D), 0.0f};
                    da::Observation ow{xm, ym, z_agl, w_val + static_cast<Real>(0.4 * n01(rng)), 1.0f, 1.0f,
                                       static_cast<int>(da::ObsType::W3D), 0.0f};
                    obs.push_back(ou);
                    obs.push_back(ov);
                    obs.push_back(ow);
                }
            }
        }
    }

    // Helper: compute ensemble-mean storm centroid (qr-weighted) and 3D state RMSE + spread vs Truth
    struct EvalMetrics {
        double placement_err_km = 0.0;
        double rmse_thp_k       = 0.0;
        double rmse_qr_gkg      = 0.0;
        double rmse_w_ms        = 0.0;
        double spread_thp_k     = 0.0;
    };

    auto eval_against_truth = [&](const State& ens) -> EvalMetrics {
        EvalMetrics m{};
        auto ht_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.theta_p);
        auto ht_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.qr);
        auto ht_w   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, truth.w);

        auto he_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens.theta_p);
        auto he_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens.qr);
        auto he_w   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ens.w);

        double sum_wx = 0.0, sum_wy = 0.0, sum_wt = 0.0;
        double sq_thp = 0.0, sq_qr = 0.0, sq_w = 0.0, sum_sp = 0.0;
        size_t cnt = 0;

        for (int k = 0; k < 12; ++k) {
            for (int j = 6; j < 28; ++j) {
                const int gj = cfg.ng + j;
                const double y = (j + 0.5) * cfg.dy;
                for (int i = 6; i < 28; ++i) {
                    const int gi = cfg.ng + i;
                    const double x = (i + 0.5) * cfg.dx;

                    double m_thp = 0.0, m_qr = 0.0, m_w = 0.0;
                    for (int e = 0; e < cfg.n_ens; ++e) {
                        m_thp += he_thp(e, k, gj, gi);
                        m_qr  += he_qr(e, k, gj, gi);
                        m_w   += 0.5 * (he_w(e, k, gj, gi) + he_w(e, k + 1, gj, gi));
                    }
                    m_thp /= cfg.n_ens;
                    m_qr  /= cfg.n_ens;
                    m_w   /= cfg.n_ens;

                    double var_thp = 0.0;
                    for (int e = 0; e < cfg.n_ens; ++e) {
                        const double d = he_thp(e, k, gj, gi) - m_thp;
                        var_thp += d * d;
                    }
                    sum_sp += std::sqrt(var_thp / static_cast<double>(cfg.n_ens - 1));

                    const double t_thp = ht_thp(0, k, gj, gi);
                    const double t_qr  = ht_qr(0, k, gj, gi);
                    const double t_w   = 0.5 * (ht_w(0, k, gj, gi) + ht_w(0, k + 1, gj, gi));
                    sq_thp += (m_thp - t_thp) * (m_thp - t_thp);
                    sq_qr  += (m_qr - t_qr) * (m_qr - t_qr);
                    sq_w   += (m_w - t_w) * (m_w - t_w);
                    ++cnt;

                    if (m_qr > 1.0e-4) {
                        const double wt = m_qr * m_qr;
                        sum_wx += wt * x;
                        sum_wy += wt * y;
                        sum_wt += wt;
                    }
                }
            }
        }
        const double cx_est = (sum_wt > 0.0) ? (sum_wx / sum_wt) : 0.0;
        const double cy_est = (sum_wt > 0.0) ? (sum_wy / sum_wt) : 0.0;
        m.placement_err_km = std::hypot(cx_est - true_x, cy_est - true_y) / 1000.0;
        m.rmse_thp_k       = std::sqrt(sq_thp / static_cast<double>(cnt));
        m.rmse_qr_gkg      = 1000.0 * std::sqrt(sq_qr / static_cast<double>(cnt));
        m.rmse_w_ms        = std::sqrt(sq_w / static_cast<double>(cnt));
        m.spread_thp_k     = sum_sp / static_cast<double>(cnt);
        return m;
    };

    const auto met_prior = eval_against_truth(prior_morph);

    // 4. Configure LETKF (identical inner config for both Eulerian LETKF and 4D-MM-LETKF)
    da::LETKFConfig lcfg;
    lcfg.horiz_loc_m          = 16000.0;
    lcfg.vert_loc_m           = 4000.0;
    lcfg.mult_inflation       = 1.08;
    lcfg.adaptive_inflation   = true;
    lcfg.rtps_alpha           = 0.70;
    lcfg.qc_sigma             = 6.0;
    lcfg.mask_aware_surface   = false;
    lcfg.hydrostatic_rebalance = true;
    lcfg.assimilate_hydrometeors = true;
    lcfg.assimilate_w         = true;
    lcfg.weight_stride_xy     = 2;
    lcfg.weight_stride_z      = 2;

    // 4A. Standard Eulerian LETKF baseline
    const auto euler_stats = da::assimilate_letkf(grid, ref, lcfg, obs, prior_euler);
    const auto met_euler   = eval_against_truth(prior_euler);

    // 4B. GALE Horizontal-SO(2) Hydrostatic-Rebalanced 4D-MM-LETKF (multi-time 4D trajectory!)
    //     Save prior for 2-slot asynchronous 4D-MM-LETKF (t = 0 s and t = 60 s) calling
    //     echo::da::record_obs_slot + echo::da::assimilate_4d_letkf in morphed space!
    MorphLETKFConfig mda_cfg;
    mda_cfg.letkf_cfg           = lcfg;
    mda_cfg.max_shift_m         = 18000.0;
    mda_cfg.coarse_step_m       = 2000.0;
    mda_cfg.control_nx          = 4;
    mda_cfg.control_ny          = 4;
    mda_cfg.smooth_lambda       = 0.12;
    mda_cfg.min_jacobian_det    = 0.25;
    mda_cfg.refine_iters        = 10;
    mda_cfg.pos_kalman_gain     = 0.96;
    mda_cfg.pos_spread_retain   = 0.30;
    mda_cfg.projection_dt_s     = 60.0;

    // Assign half of observations to t = 0 s and half to t = 60 s for genuine 4D-MM-LETKF
    std::vector<da::Observation> obs_4d = obs;
    for (size_t oi = 0; oi < obs_4d.size(); ++oi) {
        obs_4d[oi].time_s = (oi % 2 == 0) ? Real(0.0) : Real(60.0);
    }
    std::vector<State> slot_states;
    slot_states.emplace_back(cfg);
    slot_states.emplace_back(cfg);
    auto clone_state = [](const State& src, State& dst) {
        Kokkos::deep_copy(dst.u, src.u);
        Kokkos::deep_copy(dst.v, src.v);
        Kokkos::deep_copy(dst.w, src.w);
        Kokkos::deep_copy(dst.theta_p, src.theta_p);
        Kokkos::deep_copy(dst.pi_p, src.pi_p);
        Kokkos::deep_copy(dst.qv, src.qv);
        Kokkos::deep_copy(dst.qc, src.qc);
        Kokkos::deep_copy(dst.qr, src.qr);
        Kokkos::deep_copy(dst.nr, src.nr);
        Kokkos::deep_copy(dst.qi, src.qi);
        Kokkos::deep_copy(dst.qir, src.qir);
        Kokkos::deep_copy(dst.bir, src.bir);
        Kokkos::deep_copy(dst.ni, src.ni);
        Kokkos::deep_copy(dst.sfc.t2m, src.sfc.t2m);
        Kokkos::deep_copy(dst.sfc.q2m, src.sfc.q2m);
        Kokkos::deep_copy(dst.sfc.u10m, src.sfc.u10m);
        Kokkos::deep_copy(dst.sfc.v10m, src.sfc.v10m);
    };
    clone_state(prior_morph, slot_states[0]);
    clone_state(prior_morph, slot_states[1]);
    const std::vector<double> slot_times = {0.0, 60.0};

    const auto morph_stats = GaleMorphingLETKF::assimilate_4d(
        grid, ref, dycore.helmholtz(), mda_cfg, obs_4d, slot_states, slot_times, prior_morph);
    const auto met_morph = eval_against_truth(prior_morph);

    // 5. Launch post-DA ensemble forecast at dt = 60 s in Gale3DDycore over sloped SLEVE terrain!
    //    Verify zero acoustic shock & exact conservation.
    dycore.import_from_state(prior_morph);
    double max_post_w = 0.0;
    double max_post_res = 0.0;
    bool   post_finite = true;
    for (int s = 0; s < 5; ++s) {
        dycore.step(prior_morph, 60.0);
        const auto& st = dycore.last_stats();
        max_post_res = std::max(max_post_res, st.helm_rel_res);
        auto d0 = echo::io::compute_diagnostics(grid, ref, prior_morph, 0);
        if (!std::isfinite(d0.max_abs_w) || !std::isfinite(d0.max_abs_u)) post_finite = false;
        max_post_w = std::max(max_post_w, static_cast<double>(d0.max_abs_w));
    }
    const double post_mass_drift = dycore.last_stats().dry_mass_rel_drift;

    std::cout << std::fixed << std::setprecision(2)
              << "  Prior storm displacement     : " << met_prior.placement_err_km << " km\n"
              << "  Eulerian LETKF placement err : " << met_euler.placement_err_km << " km\n"
              << "  4D-MM-LETKF placement err    : " << met_morph.placement_err_km
              << " km (mean aligned shift=" << (morph_stats.mean_shift_mag_m / 1000.0) << " km)\n"
              << std::setprecision(3)
              << "  Obs-space RMSE (Pri/Eul/MM)  : " << morph_stats.prior_obs_rmse
              << " / " << euler_stats.posterior_rmse << " / " << morph_stats.posterior_obs_rmse << "\n"
              << "  3D theta' RMSE (Pri/Eul/MM)  : " << met_prior.rmse_thp_k
              << " / " << met_euler.rmse_thp_k << " / " << met_morph.rmse_thp_k << " K (unobserved!)\n"
              << "  3D qr RMSE g/kg (Pri/Eul/MM) : " << met_prior.rmse_qr_gkg
              << " / " << met_euler.rmse_qr_gkg << " / " << met_morph.rmse_qr_gkg << " g/kg\n"
              << "  3D w RMSE m/s   (Pri/Eul/MM) : " << met_prior.rmse_w_ms
              << " / " << met_euler.rmse_w_ms << " / " << met_morph.rmse_w_ms << " m/s\n"
              << "  theta' spread   (Pri -> MM)  : " << met_prior.spread_thp_k
              << " -> " << met_morph.spread_thp_k << " K\n"
              << std::scientific << std::setprecision(3)
              << "  Morph min det / SO(2) err    : " << std::fixed << std::setprecision(3)
              << morph_stats.min_jacobian_det << " / " << std::scientific << morph_stats.max_so2_ortho_err << "\n"
              << "  SL continuity div (bef->aft) : " << morph_stats.proj_stats.div_norm_before
              << " -> " << morph_stats.proj_stats.div_norm_after
              << " (slip err=" << morph_stats.proj_stats.max_slip_err << " m/s)\n"
              << std::fixed << std::setprecision(2)
              << "  Post-DA 5x60s Gale3D forecast: max|w|=" << max_post_w
              << " m/s, max helm res=" << std::scientific << std::setprecision(2) << max_post_res
              << ", mass drift=" << post_mass_drift << "\n";

    const bool ok = (met_morph.placement_err_km < 2.5) &&
                    (met_morph.placement_err_km < 0.45 * met_euler.placement_err_km) &&
                    (morph_stats.posterior_obs_rmse < 0.70 * euler_stats.posterior_rmse) &&
                    (met_morph.rmse_thp_k < 0.75 * met_euler.rmse_thp_k) &&
                    (met_morph.rmse_qr_gkg < 0.75 * met_euler.rmse_qr_gkg) &&
                    (met_morph.rmse_w_ms < 0.80 * met_euler.rmse_w_ms) &&
                    (met_morph.spread_thp_k > 0.25 * met_prior.spread_thp_k) &&
                    (morph_stats.min_jacobian_det > 0.25) &&
                    (morph_stats.max_so2_ortho_err < 1.0e-13) &&
                    (morph_stats.proj_stats.div_norm_after < 0.30 * morph_stats.proj_stats.div_norm_before) &&
                    (morph_stats.proj_stats.max_slip_err < 1.0e-5) &&
                    post_finite &&
                    (max_post_w < 15.0) &&
                    (max_post_res < 1.0e-3) &&
                    (post_mass_drift < 1.0e-12);

    std::cout << (ok ? "  [PASS] Gate 2C verified!\n" : "  [FAIL] Gate 2C failed!\n");
    return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        const auto t0 = std::chrono::steady_clock::now();
        std::cout << "=======================================================================\n";
        std::cout << "  ECHO-GALE Gate 2 Crucible: P3 Hail, Vorticity Budgets & 4D-MM-LETKF\n";
        std::cout << "=======================================================================\n";

        const bool ok_2a = run_gate_2a();
        const bool ok_2b = run_gate_2b();
        const bool ok_2c = run_gate_2c();

        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "\n-----------------------------------------------------------------------\n";
        std::cout << "Gate 2 Summary: 2A=" << (ok_2a ? "PASS" : "FAIL")
                  << "  2B=" << (ok_2b ? "PASS" : "FAIL")
                  << "  2C=" << (ok_2c ? "PASS" : "FAIL")
                  << "  (elapsed " << std::fixed << std::setprecision(2) << elapsed_s << " s)\n";
        std::cout << "-----------------------------------------------------------------------\n";

        if (!(ok_2a && ok_2b && ok_2c)) ret = 1;
    }
    Kokkos::finalize();
    return ret;
}
