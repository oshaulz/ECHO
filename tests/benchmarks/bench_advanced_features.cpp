#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/letkf.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/radiation/radiation.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace echo;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::cout << "  [PASS] " << msg << "\n";
        ++g_pass;
    } else {
        std::cout << "  [FAIL] " << msg << "\n";
        ++g_fail;
    }
}

// ============================================================================
// 1. Prognostic 2-Moment Cloud Droplets (nc) + Twomey Activation & Albedo
// ============================================================================
void test_prognostic_nc_twomey() {
    std::cout << "\n[Test 1] Prognostic 2-Moment Cloud Droplets (nc) & Twomey Effects\n";

    GridConfig cfg;
    cfg.nx = 8;
    cfg.ny = 4;
    cfg.nz = 20;
    cfg.ng = 3;
    cfg.n_ens = 1;
    cfg.dx = 2000.0;
    cfg.dy = 2000.0;
    cfg.z_top = 12000.0;
    cfg.ref_lat = 43.65;
    cfg.ref_lon = -79.38;

    Grid grid(cfg);
    ReferenceState ref(grid);
    ref.init_constant_N(grid, 295.0, 0.01);

    State state(cfg);
    ModelConfig mcfg;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = false;  // Isolate pure warm-rain & Twomey aerosol indirect effects
    mcfg.enable_radiation = true;
    mcfg.start_day_of_year = 172;
    mcfg.start_utc_seconds = 17.3 * 3600.0;  // Solar noon over Toronto
    mcfg.p3_nc0 = 2.5e8;

    // Set left half (i < ng + 4) to clean Great Lakes water (land_mask=0),
    // right half (i >= ng + 4) to continental/urban land (land_mask=1)
    auto h_lm = Kokkos::create_mirror_view(state.sfc.land_mask);
    for (int j = 0; j < cfg.ny_tot(); ++j) {
        for (int i = 0; i < cfg.nx_tot(); ++i) {
            h_lm(j, i) = (i < cfg.ng + cfg.nx / 2) ? Real(0.0) : Real(1.0);
        }
    }
    Kokkos::deep_copy(state.sfc.land_mask, h_lm);

    // Seed identical supersaturated updraft (w = 4.0 m/s) at levels k = 2..4 (approx 1.2-2.7 km)
    auto h_qv = Kokkos::create_mirror_view(state.qv);
    auto h_qc = Kokkos::create_mirror_view(state.qc);
    auto h_nc = Kokkos::create_mirror_view(state.nc);
    auto h_w  = Kokkos::create_mirror_view(state.w);
    auto h_th = ref.host_theta_bar();
    auto h_pi = ref.host_pi_bar();

    for (int k = 0; k < cfg.nz; ++k) {
        for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                h_qc(0, k, j, i) = Real(0.0);
                h_nc(0, k, j, i) = Real(0.0);
                if (k >= 2 && k <= 4) {
                    double T = static_cast<double>(h_th(k, j, i) * h_pi(k, j, i));
                    double p = phys::p0 * std::pow(static_cast<double>(h_pi(k, j, i)), phys::cp / phys::Rd);
                    double es = 611.2 * std::exp(17.67 * (T - 273.15) / (T - 29.65));
                    double qs = phys::eps_v * es / std::max(100.0, p - es);
                    h_qv(0, k, j, i) = static_cast<Real>(qs + 2.2e-3);  // 2.2 g/kg supersaturation
                    h_w(0, k, j, i)  = Real(4.0);
                    h_w(0, k + 1, j, i) = Real(4.0);
                } else {
                    h_qv(0, k, j, i) = Real(0.002);
                }
            }
        }
    }
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.nc, h_nc);
    Kokkos::deep_copy(state.w, h_w);

    // Step 1: Twomey updraft activation on condensation
    microphysics::step_p3(grid, ref, mcfg, state, 10.0);

    auto h_nc1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
    auto h_qc1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    const int j0 = cfg.ng + 1;
    const int i_wat = cfg.ng + 1;
    const int i_lnd = cfg.ng + cfg.nx - 2;

    double nc_wat = static_cast<double>(h_nc1(0, 3, j0, i_wat));
    double nc_lnd = static_cast<double>(h_nc1(0, 3, j0, i_lnd));
    double qc_wat = static_cast<double>(h_qc1(0, 3, j0, i_wat));
    double qc_lnd = static_cast<double>(h_qc1(0, 3, j0, i_lnd));

    std::cout << std::fixed << std::setprecision(2)
              << "  Twomey activated Nc: lake=" << (nc_wat * 1e-6)
              << "e6 kg^-1, land=" << (nc_lnd * 1e-6)
              << "e6 kg^-1 (ratio=" << (nc_lnd / std::max(1.0, nc_wat)) << "x)\n";

    check(qc_wat > 1.0e-4 && qc_lnd > 1.0e-4, "Supersaturated updraft condenses cloud water qc");
    check(nc_lnd > 2.5 * nc_wat && nc_wat > 1.0e7,
          "Continental land activates >2.5x more cloud droplets than clean lake (Twomey CCN)");

    // Step 2: Twomey First Indirect Radiative Effect (equal stratocumulus LWP ~ 60 g/m^2,
    // higher nc -> smaller r_eff -> higher SW optical depth -> lower surface SW_down!)
    auto h_qc_eq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    for (int k = 0; k < cfg.nz; ++k) {
        h_qc_eq(0, k, j0, i_wat) = (k == 3) ? Real(0.00010) : Real(0.0);
        h_qc_eq(0, k, j0, i_lnd) = (k == 3) ? Real(0.00010) : Real(0.0);
    }
    Kokkos::deep_copy(state.qc, h_qc_eq);

    radiation::compute_radiation(grid, ref, mcfg, state, 0.0);

    auto h_sw = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sw_down);
    double sw_wat = static_cast<double>(h_sw(0, j0, i_wat));
    double sw_lnd = static_cast<double>(h_sw(0, j0, i_lnd));
    std::cout << "  Twomey SW_down (equal LWP): lake=" << sw_wat
              << " W/m^2, land=" << sw_lnd << " W/m^2 (delta=" << (sw_wat - sw_lnd) << " W/m^2)\n";
    check(sw_lnd < sw_wat - 15.0,
          "Twomey first indirect effect: higher nc reduces r_eff and lowers surface SW_down (>15 W/m^2)");

    // Step 3: Albrecht Warm-Rain Suppression (higher nc -> slower KK autoconversion -> less qr!)
    for (int k = 2; k <= 4; ++k) {
        h_qc_eq(0, k, j0, i_wat) = Real(0.0018);
        h_qc_eq(0, k, j0, i_lnd) = Real(0.0018);
    }
    Kokkos::deep_copy(state.qc, h_qc_eq);
    Kokkos::deep_copy(state.qr, StorageReal(0.0f));
    Kokkos::deep_copy(state.nr, StorageReal(0.0f));

    for (int s = 0; s < 5; ++s) {
        microphysics::step_p3(grid, ref, mcfg, state, 10.0);
    }
    auto h_qr = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    double qr_wat_sum = 0.0, qr_lnd_sum = 0.0;
    for (int k = 0; k < cfg.nz; ++k) {
        qr_wat_sum += static_cast<double>(h_qr(0, k, j0, i_wat));
        qr_lnd_sum += static_cast<double>(h_qr(0, k, j0, i_lnd));
    }
    std::cout << std::scientific << std::setprecision(3)
              << "  Albrecht warm rain sum(qr): lake=" << qr_wat_sum
              << ", land=" << qr_lnd_sum << std::fixed << "\n";
    check(qr_wat_sum > 1.0e-5 && qr_lnd_sum < 0.35 * qr_wat_sum,
          "Albrecht warm-rain suppression: polluted continental nc strongly suppresses autoconversion");
}

// ============================================================================
// 2. GEM/HRDPS Variable-Resolution Stretched Horizontal Grid
// ============================================================================
void test_stretched_horizontal_grid() {
    std::cout << "\n[Test 2] GEM/HRDPS Variable-Resolution Stretched Horizontal Grid\n";

    GridConfig cfg;
    cfg.nx = 40;
    cfg.ny = 24;
    cfg.nz = 24;
    cfg.ng = 3;
    cfg.n_ens = 1;
    cfg.dx = 2000.0;
    cfg.dy = 2000.0;
    cfg.z_top = 15000.0;
    cfg.dz_stretch = 1.4;
    cfg.enable_horiz_stretch = true;
    cfg.core_frac_x = 0.50;
    cfg.core_frac_y = 0.50;
    cfg.outer_stretch_ratio = 3.0;  // 2.0 km core -> 6.0 km outer wings
    cfg.bc_x = BoundaryType::Open;
    cfg.bc_y = BoundaryType::Open;

    Grid grid(cfg);

    auto h_dxs = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.dx_s);
    double dx_core = static_cast<double>(h_dxs(cfg.ng + cfg.nx / 2));
    double dx_edge = static_cast<double>(h_dxs(cfg.ng));
    double max_adj_ratio = 1.0;
    for (int i = cfg.ng; i < cfg.ng + cfg.nx - 1; ++i) {
        double r = static_cast<double>(h_dxs(i + 1)) / static_cast<double>(h_dxs(i));
        max_adj_ratio = std::max(max_adj_ratio, std::max(r, 1.0 / r));
    }

    std::cout << std::fixed << std::setprecision(1)
              << "  dx_core=" << dx_core << " m, dx_outer=" << dx_edge
              << " m, domain_lx=" << (grid.domain_lx * 1e-3) << " km (uniform="
              << (cfg.nx * cfg.dx * 1e-3) << " km), max_adj_ratio="
              << std::setprecision(4) << max_adj_ratio << "\n";

    check(std::abs(dx_core - 2000.0) < 1.0e-3, "Uniform 2.0 km core spacing preserved exactly");
    check(dx_edge > 5500.0 && dx_edge <= 6001.0, "Outer wing stretches smoothly to ~6.0 km");
    check(grid.domain_lx > 1.35 * cfg.nx * cfg.dx, "Stretched grid covers >1.35x wider physical domain");
    check(max_adj_ratio < 1.25, "C^2 quintic stretch keeps adjacent cell ratio smooth (<1.25)");

    // 2A. Steep 1000 m SLEVE mountain hydrostatic rest balance on stretched grid
    auto h_topo = HostView2D<Real>("h_topo", cfg.ny_tot(), cfg.nx_tot());
    auto h_xs = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.x_s);
    auto h_ys = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.y_s);
    for (int j = 0; j < cfg.ny_tot(); ++j) {
        for (int i = 0; i < cfg.nx_tot(); ++i) {
            double r2 = (static_cast<double>(h_xs(i)) / 12000.0) * (static_cast<double>(h_xs(i)) / 12000.0) +
                        (static_cast<double>(h_ys(j)) / 12000.0) * (static_cast<double>(h_ys(j)) / 12000.0);
            h_topo(j, i) = static_cast<Real>(1000.0 * std::exp(-r2));
        }
    }
    grid.set_terrain(h_topo);

    ReferenceState ref(grid);
    ref.init_constant_N(grid, 288.0, 0.01);

    State state(cfg);
    ModelConfig mcfg;
    mcfg.dt = 6.0;
    mcfg.n_acoustic = 4;
    mcfg.enable_turbulence = false;
    mcfg.enable_microphysics = false;

    Dycore dycore(grid, ref, mcfg);
    for (int s = 0; s < 10; ++s) {
        dycore.step(state, mcfg.dt);
    }

    auto h_w = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.w);
    double max_w_rest = 0.0;
    for (int k = 0; k <= cfg.nz; ++k)
        for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j)
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i)
                max_w_rest = std::max(max_w_rest, std::abs(static_cast<double>(h_w(0, k, j, i))));

    std::cout << std::scientific << std::setprecision(4)
              << "  Hydrostatic rest over 1000 m mountain on stretched grid: max|w| = "
              << max_w_rest << " m/s\n" << std::fixed;
    check(max_w_rest < 1.0e-5, "Exact hydrostatic rest balance over 1000 m mountain on stretched grid");

    // 2B. Smooth advection of a +3 K warm bubble across the fine-to-coarse stretch transition!
    auto h_flat = HostView2D<Real>("h_flat", cfg.ny_tot(), cfg.nx_tot());
    Kokkos::deep_copy(h_flat, Real(0.0));
    grid.set_terrain(h_flat);
    ref.init_constant_N(grid, 300.0, 0.005);

    State state2(cfg);
    Kokkos::deep_copy(state2.u, Real(15.0));
    auto h_thp = Kokkos::create_mirror_view(state2.theta_p);
    auto h_zs  = grid.host_z_s();
    // Place bubble right near the right edge of the fine core (x ~ +15 km) moving into coarse wing!
    for (int k = 0; k < cfg.nz; ++k) {
        for (int j = 0; j < cfg.ny_tot(); ++j) {
            for (int i = 0; i < cfg.nx_tot(); ++i) {
                double dx_b = (static_cast<double>(h_xs(i)) - 15000.0) / 8000.0;
                double dy_b = static_cast<double>(h_ys(j)) / 8000.0;
                double dz_b = (static_cast<double>(h_zs(k, j, i)) - 3000.0) / 2000.0;
                double r2 = dx_b * dx_b + dy_b * dy_b + dz_b * dz_b;
                h_thp(0, k, j, i) = (r2 < 1.0) ? static_cast<Real>(3.0 * std::cos(0.5 * phys::pi_num * std::sqrt(r2))) : Real(0.0);
            }
        }
    }
    Kokkos::deep_copy(state2.theta_p, h_thp);

    ModelConfig mcfg2 = mcfg;
    mcfg2.enable_turbulence = true;
    mcfg2.smag_cs = 0.2;
    Dycore dycore2(grid, ref, mcfg2);
    for (int s = 0; s < 30; ++s) {
        dycore2.step(state2, mcfg2.dt);
    }

    auto h_th_end = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state2.theta_p);
    bool all_finite = true;
    double th_min = 1e9, th_max = -1e9;
    for (int k = 0; k < cfg.nz; ++k) {
        for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                double val = static_cast<double>(h_th_end(0, k, j, i));
                if (!std::isfinite(val)) all_finite = false;
                th_min = std::min(th_min, val);
                th_max = std::max(th_max, val);
            }
        }
    }
    std::cout << std::setprecision(3)
              << "  Thermal across stretch transition (180 s): theta_p in [" << th_min
              << ", " << th_max << "] K\n";
    check(all_finite && th_min > -2.5 && th_max < 4.5 && th_max > 0.5,
          "Thermal advects smoothly across 2 km -> 6 km stretch transition without blowup");
}

// ============================================================================
// 3. 4D-LETKF Asynchronous Assimilation + Desroziers Online Adaptive Inflation
// ============================================================================
void test_4d_letkf_and_desroziers() {
    std::cout << "\n[Test 3] 4D-LETKF Asynchronous DA + Desroziers Adaptive Inflation\n";

    GridConfig cfg;
    cfg.nx = 20;
    cfg.ny = 16;
    cfg.nz = 12;
    cfg.ng = 3;
    cfg.n_ens = 16;
    cfg.dx = 2000.0;
    cfg.dy = 2000.0;
    cfg.z_top = 12000.0;
    cfg.bc_x = BoundaryType::Periodic;
    cfg.bc_y = BoundaryType::Periodic;

    Grid grid(cfg);
    ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    // Construct an under-dispersive 16-member ensemble (true bias = +2.2 K, prior spread ~ 0.6 K)
    // that also drifts slowly over t = 0, 60, 120 s (simulating evolving convective warm core)
    State state(cfg);
    auto h_thp = Kokkos::create_mirror_view(state.theta_p);
    auto h_u   = Kokkos::create_mirror_view(state.u);

    auto populate_time = [&](double t_s) {
        double drift = 0.005 * t_s;  // +0.6 K over 120 s
        for (int e = 0; e < cfg.n_ens; ++e) {
            // Deterministic centered spread around background bias
            double z_e = (static_cast<double>(e) - 0.5 * (cfg.n_ens - 1)) / (0.5 * cfg.n_ens);
            double pert_th = 0.95 * z_e;
            double pert_u  = 1.20 * z_e;
            for (int k = 0; k < cfg.nz; ++k) {
                for (int j = 0; j < cfg.ny_tot(); ++j) {
                    for (int i = 0; i < cfg.nx_tot(); ++i) {
                        h_thp(e, k, j, i) = static_cast<Real>(-2.0 + drift + pert_th);
                    }
                    for (int i = 0; i <= cfg.nx_tot(); ++i) {
                        h_u(e, k, j, i) = static_cast<Real>(8.0 + pert_u);
                    }
                }
            }
        }
        Kokkos::deep_copy(state.theta_p, h_thp);
        Kokkos::deep_copy(state.u, h_u);
        state.sim_time_s = t_s;
    };

    // Build asynchronous observations at 3 distinct timestamps: t = 0 s, 60 s, 120 s!
    auto h_thb = ref.host_theta_bar();
    auto h_zs  = grid.host_z_s();
    const int k_obs = 3;
    const double z_obs = static_cast<double>(h_zs(k_obs, cfg.ng, cfg.ng));
    const double th_base = static_cast<double>(h_thb(k_obs, cfg.ng, cfg.ng));

    std::vector<da::Observation> async_obs;
    const double slot_times[3] = {0.0, 60.0, 120.0};
    for (int s = 0; s < 3; ++s) {
        double t_m = slot_times[s];
        double true_th = th_base + 0.005 * t_m;  // Truth has theta_p = +0.005 * t_m (+2.0 K warmer than prior!)
        for (int oy = 0; oy < 3; ++oy) {
            for (int ox = 0; ox < 4; ++ox) {
                double xm = (3.5 + ox * 4.0) * cfg.dx;
                double ym = (3.5 + oy * 4.0) * cfg.dy;
                da::Observation ob;
                ob.x_m = static_cast<Real>(xm);
                ob.y_m = static_cast<Real>(ym);
                ob.z_m = static_cast<Real>(z_obs);
                ob.value = static_cast<Real>(true_th);
                ob.error_std = Real(0.45);
                ob.land_mask = Real(1.0);
                ob.type = static_cast<int>(da::ObsType::Theta3D);
                ob.time_s = static_cast<Real>(t_m);
                async_obs.push_back(ob);
            }
        }
    }

    da::EnsembleObsTrajectory traj(async_obs, cfg.n_ens);
    int rec_total = 0;
    for (int s = 0; s < 3; ++s) {
        populate_time(slot_times[s]);
        rec_total += da::record_obs_slot(grid, ref, state, slot_times[s], 10.0, traj);
    }

    std::cout << "  4D-LETKF recorded obs slots: " << rec_total << " / " << async_obs.size() << "\n";
    check(rec_total == static_cast<int>(async_obs.size()) && traj.count_recorded() == rec_total,
          "4D-LETKF records all asynchronous observations across t = 0, 60, 120 s slots");

    // Run 4D-LETKF at t = 120 s with Desroziers online adaptive inflation enabled
    da::LETKFConfig lcfg;
    lcfg.horiz_loc_m = 25000.0;
    lcfg.vert_loc_m = 4000.0;
    lcfg.mult_inflation = 1.05;
    lcfg.adaptive_inflation = true;
    lcfg.max_adaptive_inflation = 1.60;
    lcfg.rtps_alpha = 0.70;
    lcfg.qc_sigma = 8.0;
    lcfg.hydrostatic_rebalance = true;

    da::LETKFStats st = da::assimilate_4d_letkf(grid, ref, lcfg, traj, state);

    // Measure posterior truth error at analysis time t = 120 s (true theta_p = +0.60 K)
    auto h_post = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
    double mean_post_thp = 0.0;
    for (int e = 0; e < cfg.n_ens; ++e) {
        mean_post_thp += static_cast<double>(h_post(e, k_obs, cfg.ng + cfg.ny / 2, cfg.ng + cfg.nx / 2));
    }
    mean_post_thp /= static_cast<double>(cfg.n_ens);
    double err_prior = 2.0;  // Prior theta_p = -1.4 K vs true +0.6 K -> 2.0 K error
    double err_post  = std::abs(mean_post_thp - 0.60);

    std::cout << std::fixed << std::setprecision(3)
              << "  Desroziers applied_inflation = " << st.applied_inflation
              << " (baseline 1.050)\n"
              << "  4D-LETKF assimilated=" << st.assimilated_obs << "/" << st.total_obs
              << ", prior_err=" << err_prior << " K -> post_err=" << err_post
              << " K (" << (100.0 * (1.0 - err_post / err_prior)) << "% reduction)\n";

    check(st.assimilated_obs == static_cast<int>(async_obs.size()),
          "All 36 asynchronous 4D-LETKF observations passed QC and assimilated");
    check(st.applied_inflation > 1.25 && st.applied_inflation <= lcfg.max_adaptive_inflation + 1e-6,
          "Desroziers online inflation automatically boosted rho > 1.25 for under-dispersive prior");
    check(err_post < 0.35 * err_prior,
          "4D-LETKF asynchronous analysis reduced state error by >65% at t = 120 s");
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "============================================================\n";
        std::cout << "  ECHO Gate #11: Advanced Physics, Stretched Grid & 4D-LETKF\n";
        std::cout << "============================================================\n";
        test_prognostic_nc_twomey();
        test_stretched_horizontal_grid();
        test_4d_letkf_and_desroziers();
        std::cout << "\n============================================================\n";
        std::cout << "  Summary: " << g_pass << " PASSED, " << g_fail << " FAILED\n";
        std::cout << "============================================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
