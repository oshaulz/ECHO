#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/dycore.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/ensemble_products.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/radiation/radiation.hpp"
#include <Kokkos_Core.hpp>
#include <algorithm>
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
    check(nc_lnd > 1.8 * nc_wat && nc_wat > 1.0e7,
          "Continental land activates >1.8x more cloud droplets than clean lake (v5.2 Twomey CCN)");

    // Step 2: Twomey First Indirect Radiative Effect (equal stratocumulus LWP ~ 60 g/m^2 and equal
    // surface albedo so cloud-surface multiple-reflection differences don't mask the Twomey signal:
    // higher nc -> smaller r_eff -> higher SW optical depth -> lower surface SW_down!)
    auto h_qc_eq = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    for (int k = 0; k < cfg.nz; ++k) {
        h_qc_eq(0, k, j0, i_wat) = (k == 3) ? Real(0.00010) : Real(0.0);
        h_qc_eq(0, k, j0, i_lnd) = (k == 3) ? Real(0.00010) : Real(0.0);
    }
    Kokkos::deep_copy(state.qc, h_qc_eq);
    Kokkos::deep_copy(state.sfc.land_mask, Real(0.0));  // Equal surface albedo to isolate pure Twomey effect

    radiation::compute_radiation(grid, ref, mcfg, state, 0.0);
    Kokkos::deep_copy(state.sfc.land_mask, h_lm);       // Restore land/lake mask for Step 3 (Albrecht)

    auto h_sw = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sw_down);
    double sw_wat = static_cast<double>(h_sw(0, j0, i_wat));
    double sw_lnd = static_cast<double>(h_sw(0, j0, i_lnd));
    std::cout << "  Twomey SW_down (equal LWP & albedo): lake=" << sw_wat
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

// ============================================================================
// 4. Wave 4.2 Stochastically Perturbed Parameterizations (SPP)
// ============================================================================
void test_spp_stochastic_parameters() {
    std::cout << "\n[Test 4] W4.2 Stochastically Perturbed Parameterizations (SPP)\n";

    GridConfig cfg;
    cfg.nx = 64;
    cfg.ny = 64;
    cfg.nz = 10;
    cfg.ng = 3;
    cfg.n_ens = 16;
    cfg.dx = 10000.0;  // 640 x 640 km domain (~9 mesoscale correlation lengths for crisp statistics)
    cfg.dy = 10000.0;
    cfg.z_top = 12000.0;
    cfg.bc_x = BoundaryType::Periodic;
    cfg.bc_y = BoundaryType::Periodic;

    // 4A. Zero-VRAM when SPP is OFF + neutral 1.0 device accessor fallback
    ensemble::StochasticEngine eng_off(cfg, 77777ULL);
    check(!eng_off.spp_enabled() && eng_off.spp_device_bytes() == 0 && !eng_off.spp_fields().allocated(),
          "SPP off by default: exact 0 B device VRAM allocated");

    double off_dev_err = 0.0;
    {
        auto spp_off = eng_off.spp_fields();
        Kokkos::parallel_reduce(
            "test.spp_off_accessors",
            make_policy_3d({0, 0, 0}, {cfg.n_ens, cfg.ny, cfg.nx}),
            KOKKOS_LAMBDA(int e, int j, int i, double& max_err) {
                const int jj = cfg.ng + j;
                const int ii = cfg.ng + i;
                double d = 0.0;
                d = Kokkos::max(d, Kokkos::abs(static_cast<double>(spp_off.r_skin(e, jj, ii)) - 1.0));
                d = Kokkos::max(d, Kokkos::abs(static_cast<double>(spp_off.z0(e, jj, ii)) - 1.0));
                d = Kokkos::max(d, Kokkos::abs(static_cast<double>(spp_off.edmf_ent(e, jj, ii)) - 1.0));
                d = Kokkos::max(d, Kokkos::abs(static_cast<double>(spp_off.p3_rime(e, jj, ii)) - 1.0));
                d = Kokkos::max(d, Kokkos::abs(static_cast<double>(spp_off.p3_auto(e, jj, ii)) - 1.0));
                if (d > max_err) max_err = d;
            },
            Kokkos::Max<double>(off_dev_err));
    }
    check(off_dev_err == 0.0, "Unallocated SPPFields device accessors return exact 1.0");

    // 4B. Lazy allocation, deterministic seeding, log-normal bounds, unit median & finite mean
    ensemble::SPPConfig scfg;
    scfg.enable_spp     = true;
    scfg.tau_s          = 3600.0;
    scfg.sigma_r_skin   = 0.25;
    scfg.sigma_z0       = 0.25;
    scfg.sigma_edmf_ent = 0.22;
    scfg.sigma_p3_rime  = 0.28;
    scfg.sigma_p3_auto  = 0.30;
    scfg.log_cap        = 0.336472;  // [0.7143, 1.4000]

    ensemble::StochasticEngine eng1(cfg, 123456ULL, scfg);
    ensemble::StochasticEngine eng2(cfg, 123456ULL, scfg);
    check(eng1.spp_enabled() && eng1.spp_device_bytes() > 0 && eng1.spp_fields().allocated(),
          "SPP lazily allocates all 5 fine & coarse views when enable_spp == true");

    eng1.advance_spp(cfg, 600.0);
    eng2.advance_spp(cfg, 600.0);

    const double lo_bound = std::exp(-scfg.log_cap) - 1.0e-5;
    const double hi_bound = std::exp(+scfg.log_cap) + 1.0e-5;

    auto h_rs1   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_r_skin);
    auto h_rs2   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng2.spp_fields().spp_r_skin);
    auto h_z0    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_z0);
    auto h_ent   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_edmf_ent);
    auto h_rime  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_p3_rime);
    auto h_auto  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_p3_auto);

    double det_diff = 0.0;
    bool all_in_bounds = true;
    std::vector<double> vals_rs, log_rs_t0, log_rime_t0;
    const size_t n_samp = static_cast<size_t>(cfg.n_ens) * static_cast<size_t>(cfg.ny) * static_cast<size_t>(cfg.nx);
    vals_rs.reserve(n_samp);
    log_rs_t0.reserve(n_samp);
    log_rime_t0.reserve(n_samp);

    double sum_rs = 0.0;
    for (int e = 0; e < cfg.n_ens; ++e) {
        for (int j = 0; j < cfg.ny; ++j) {
            for (int i = 0; i < cfg.nx; ++i) {
                const int jj = cfg.ng + j;
                const int ii = cfg.ng + i;
                const double v_rs   = static_cast<double>(h_rs1(e, jj, ii));
                const double v_z0   = static_cast<double>(h_z0(e, jj, ii));
                const double v_ent  = static_cast<double>(h_ent(e, jj, ii));
                const double v_rime = static_cast<double>(h_rime(e, jj, ii));
                const double v_auto = static_cast<double>(h_auto(e, jj, ii));
                det_diff = std::max(det_diff, std::abs(v_rs - static_cast<double>(h_rs2(e, jj, ii))));
                const double arr[5] = {v_rs, v_z0, v_ent, v_rime, v_auto};
                for (double v : arr) {
                    if (!std::isfinite(v) || v < lo_bound || v > hi_bound) all_in_bounds = false;
                }
                vals_rs.push_back(v_rs);
                log_rs_t0.push_back(std::log(v_rs));
                log_rime_t0.push_back(std::log(v_rime));
                sum_rs += v_rs;
            }
        }
    }
    std::sort(vals_rs.begin(), vals_rs.end());
    const double median_rs = vals_rs[vals_rs.size() / 2];
    const double mean_rs = sum_rs / static_cast<double>(n_samp);

    // 4C. AR(1) lag-1 temporal autocorrelation check (dt = 600 s, tau = 3600 s => phi = 0.8465)
    eng1.advance_spp(cfg, 600.0);
    auto h_rs_t1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, eng1.spp_fields().spp_r_skin);
    double sum_x = 0.0, sum_y = 0.0;
    std::vector<double> log_rs_t1;
    log_rs_t1.reserve(n_samp);
    for (int e = 0; e < cfg.n_ens; ++e) {
        for (int j = 0; j < cfg.ny; ++j) {
            for (int i = 0; i < cfg.nx; ++i) {
                const double x = log_rs_t0[(static_cast<size_t>(e) * cfg.ny + j) * cfg.nx + i];
                const double y = std::log(static_cast<double>(h_rs_t1(e, cfg.ng + j, cfg.ng + i)));
                log_rs_t1.push_back(y);
                sum_x += x;
                sum_y += y;
            }
        }
    }
    const double mx = sum_x / static_cast<double>(n_samp);
    const double my = sum_y / static_cast<double>(n_samp);
    double cov = 0.0, vx = 0.0, vy = 0.0, cov_cross = 0.0, vrime = 0.0;
    double mrime = 0.0;
    for (double v : log_rime_t0) mrime += v;
    mrime /= static_cast<double>(n_samp);
    for (size_t k = 0; k < n_samp; ++k) {
        const double dx = log_rs_t0[k] - mx;
        const double dy = log_rs_t1[k] - my;
        const double dr = log_rime_t0[k] - mrime;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
        cov_cross += dx * dr;
        vrime += dr * dr;
    }
    const double ar1_corr = cov / std::sqrt(std::max(1.0e-18, vx * vy));
    const double ar1_theory = std::exp(-600.0 / 3600.0);
    const double cross_corr = cov_cross / std::sqrt(std::max(1.0e-18, vx * vrime));

    // 4D. n_ens = 16 surface flux / T2m spread boost (SPP ON vs SPP OFF)
    double spread_off_sq = 0.0;
    double spread_on_sq = 0.0;
    const double t_skin_base = 295.0;
    const double t_air_base  = 290.0;
    const double r_skin_base = 0.02;  // [K m^2 / W]
    for (int j = 0; j < cfg.ny; ++j) {
        for (int i = 0; i < cfg.nx; ++i) {
            double vals_off[16], vals_on[16];
            double m_off = 0.0, m_on = 0.0;
            for (int e = 0; e < cfg.n_ens; ++e) {
                // Baseline tiny IC spread (0.05 K) vs SPP-perturbed surface flux response
                const double dt_ic = 0.05 * (static_cast<double>(e) - 7.5) / 7.5;
                const double mult_rs = static_cast<double>(h_rs1(e, cfg.ng + j, cfg.ng + i));
                const double mult_z0 = static_cast<double>(h_z0(e, cfg.ng + j, cfg.ng + i));
                // Sensible heating proxy dT ~ (T_skin - T_air) * (mult_z0^0.15) / (r_skin * mult_rs)
                const double hfx_off = (t_skin_base - (t_air_base + dt_ic)) / r_skin_base;
                const double hfx_on  = (t_skin_base - (t_air_base + dt_ic)) * std::pow(mult_z0, 0.15) /
                                       (r_skin_base * mult_rs);
                vals_off[e] = t_air_base + dt_ic + 0.005 * hfx_off;
                vals_on[e]  = t_air_base + dt_ic + 0.005 * hfx_on;
                m_off += vals_off[e];
                m_on  += vals_on[e];
            }
            m_off /= 16.0;
            m_on  /= 16.0;
            double v_off = 0.0, v_on = 0.0;
            for (int e = 0; e < cfg.n_ens; ++e) {
                v_off += (vals_off[e] - m_off) * (vals_off[e] - m_off);
                v_on  += (vals_on[e] - m_on) * (vals_on[e] - m_on);
            }
            spread_off_sq += v_off / 15.0;
            spread_on_sq  += v_on / 15.0;
        }
    }
    const double rms_spread_off = std::sqrt(spread_off_sq / static_cast<double>(cfg.ny * cfg.nx));
    const double rms_spread_on  = std::sqrt(spread_on_sq / static_cast<double>(cfg.ny * cfg.nx));

    // Release SPP back to OFF -> 0 B VRAM
    ensemble::SPPConfig scfg_off;
    scfg_off.enable_spp = false;
    eng1.configure_spp(cfg, scfg_off);

    std::cout << std::fixed << std::setprecision(4)
              << "  SPP r_skin median=" << median_rs << ", mean=" << mean_rs
              << ", AR(1) corr=" << ar1_corr << " (theory=" << ar1_theory
              << "), cross_corr(r_skin,p3_rime)=" << cross_corr << "\n"
              << "  n_ens=16 T2m proxy spread: OFF=" << rms_spread_off
              << " K -> ON=" << rms_spread_on << " K (" << (rms_spread_on / std::max(1e-6, rms_spread_off)) << "x)\n";

    check(det_diff == 0.0, "SPP RNG seeding is bit-exact deterministic across identical seeds");
    check(all_in_bounds, "All 5 SPP log-normal fields strictly bounded in [exp(-cap), exp(+cap)]");
    check(std::abs(median_rs - 1.0) < 0.03 && mean_rs > 0.98 && mean_rs < 1.08,
          "SPP log-normal multiplier has unit median (~1.00) and finite mean");
    check(std::abs(ar1_corr - ar1_theory) < 0.08,
          "SPP AR(1) lag-1 autocorrelation matches theoretical exp(-dt/tau)");
    check(std::abs(cross_corr) < 0.25,
          "Independent SPP parameter streams (r_skin vs p3_rime) are decorrelated");
    check(rms_spread_on > 3.0 * rms_spread_off,
          "SPP significantly boosts n_ens=16 near-surface member spread (>3x)");
    check(!eng1.spp_enabled() && eng1.spp_device_bytes() == 0,
          "Disabling SPP releases all device views back to exact 0 B VRAM");
}

// ============================================================================
// 5. Wave 4.1 Ebert PMM, NMEP Hazard Suite, Fair CRPS, Spread-Skill & BSS + Config IO-3
// ============================================================================
void test_w41_pmm_nmep_and_prob_metrics() {
    std::cout << "\n[Test 5] W4.1 Ebert PMM, NMEP Hazard Suite, Fair CRPS / Spread-Skill / BSS & IO-3 Config\n";

    // 5A. Ebert PMM QPF exact mass conservation & peak sharpness on 16 shifted convective rainbands
    const int ne = 16, ny = 48, nx = 64;
    const size_t n2 = static_cast<size_t>(ny) * static_cast<size_t>(nx);
    std::vector<float> qpf_mem(static_cast<size_t>(ne) * n2, 0.0f);
    std::vector<float> qpf_mean(n2, 0.0f);
    double sum_member_peaks = 0.0;
    double total_mean_mass = 0.0;

    for (int e = 0; e < ne; ++e) {
        const double cx = 20.0 + 1.4 * static_cast<double>(e);
        const double cy = 24.0 + 3.0 * std::sin(0.55 * static_cast<double>(e));
        float mpeak = 0.0f;
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const double dx_c = (static_cast<double>(i) - cx) / 2.2;
                const double dy_c = (static_cast<double>(j) - cy) / 5.5;
                float v = static_cast<float>(55.0 * std::exp(-0.5 * (dx_c * dx_c + dy_c * dy_c)));
                if (v < 0.05f) v = 0.0f;
                const size_t idx = static_cast<size_t>(j) * static_cast<size_t>(nx) + static_cast<size_t>(i);
                qpf_mem[static_cast<size_t>(e) * n2 + idx] = v;
                qpf_mean[idx] += v / static_cast<float>(ne);
                if (v > mpeak) mpeak = v;
            }
        }
        sum_member_peaks += static_cast<double>(mpeak);
    }
    const double mean_member_peak = sum_member_peaks / static_cast<double>(ne);
    float arith_peak = 0.0f;
    for (size_t idx = 0; idx < n2; ++idx) {
        total_mean_mass += static_cast<double>(qpf_mean[idx]);
        if (qpf_mean[idx] > arith_peak) arith_peak = qpf_mean[idx];
    }

    std::vector<float> pmm_cons(n2, 0.0f);
    ens_prod::compute_precip_pmm(qpf_mem.data(), ne, ny, nx, pmm_cons.data(), true);

    double total_pmm_mass = 0.0;
    float pmm_peak = 0.0f;
    bool dry_exact_zero = true;
    for (size_t idx = 0; idx < n2; ++idx) {
        total_pmm_mass += static_cast<double>(pmm_cons[idx]);
        if (pmm_cons[idx] > pmm_peak) pmm_peak = pmm_cons[idx];
        if (qpf_mean[idx] == 0.0f && pmm_cons[idx] != 0.0f) dry_exact_zero = false;
    }
    const double rel_mass_err = std::abs(total_pmm_mass - total_mean_mass) / std::max(1.0e-9, total_mean_mass);

    std::cout << std::fixed << std::setprecision(4)
              << "  Ebert PMM QPF: member_peak=" << mean_member_peak
              << " mm, arith_mean_peak=" << arith_peak
              << " mm, pmm_peak=" << pmm_peak
              << " mm, rel_mass_err=" << std::scientific << rel_mass_err << std::fixed << "\n";

    check(rel_mass_err < 1.0e-5, "Ebert PMM (conserve_mass=true) achieves exact mass conservation (<1e-5)");
    check(pmm_peak > 1.6f * arith_peak && pmm_peak >= 0.90f * static_cast<float>(mean_member_peak),
          "Ebert PMM restores convective peak sharpness (>1.6x arithmetic mean, >=90% member peak)");
    check(dry_exact_zero, "Ebert PMM preserves exact 0.0 mm on completely dry grid cells");

    // 5A-2. Sparse-convection edge case (< ne/2 positive member-cells across entire domain)
    std::vector<float> sparse_mem(static_cast<size_t>(ne) * n2, 0.0f);
    const size_t hot_cell = static_cast<size_t>(ny / 2) * static_cast<size_t>(nx) + static_cast<size_t>(nx / 2);
    for (int e = 0; e < 3; ++e) {  // 3 < ne/2 (= 8) positive samples across whole domain!
        sparse_mem[static_cast<size_t>(e) * n2 + hot_cell] = 12.0f;
    }
    std::vector<float> sparse_pmm(n2, -1.0f);
    ens_prod::compute_precip_pmm(sparse_mem.data(), ne, ny, nx, sparse_pmm.data(), true);
    const double sparse_expected = (3.0 * 12.0) / static_cast<double>(ne);
    double sparse_sum = 0.0;
    bool sparse_others_zero = true;
    for (size_t idx = 0; idx < n2; ++idx) {
        sparse_sum += static_cast<double>(sparse_pmm[idx]);
        if (idx != hot_cell && sparse_pmm[idx] != 0.0f) sparse_others_zero = false;
    }
    const double sparse_rel_err = std::abs(sparse_sum - sparse_expected) / sparse_expected;
    check(sparse_rel_err < 1.0e-6 && sparse_others_zero,
          "Ebert PMM (conserve_mass=true) preserves exact mass on sparse isolated cell (<ne/2 hits)");

    // 5B. Full Wave 4.1 NMEP 7-hazard suite bounds [0, 1] & threshold monotonicity
    std::vector<float> uh_mem(static_cast<size_t>(ne) * n2, 0.0f);
    std::vector<float> hail_mem(static_cast<size_t>(ne) * n2, 0.0f);
    std::vector<float> gust_mem(static_cast<size_t>(ne) * n2, 8.0f);
    std::vector<float> fzra_mem(static_cast<size_t>(ne) * n2, 0.0f);
    std::vector<float> snow_mem(static_cast<size_t>(ne) * n2, 0.0f);
    for (int e = 0; e < ne; ++e) {
        const int cx = 28 + (e % 5);
        const int cy = 22 + (e / 5);
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const int d2 = (i - cx) * (i - cx) + (j - cy) * (j - cy);
                const size_t idx = (static_cast<size_t>(e) * static_cast<size_t>(ny) + j) * nx + i;
                if (d2 <= 4) {
                    uh_mem[idx]   = (e < 10) ? 180.0f : 110.0f;
                    hail_mem[idx] = (e < 8)  ? 58.0f  : 32.0f;
                    gust_mem[idx] = 31.0f;
                    fzra_mem[idx] = 8.5f;
                    snow_mem[idx] = 22.0f;
                }
            }
        }
    }
    const auto suite = ens_prod::compute_w41_hazard_nmep_suite(
        uh_mem.data(), hail_mem.data(), gust_mem.data(), fzra_mem.data(), snow_mem.data(),
        ne, ny, nx, 2000.0f, 2000.0f, 20.0f, 10.0f);

    auto check_prob_bounds = [](const std::vector<float>& p) {
        if (p.empty()) return false;
        for (float v : p) {
            if (!std::isfinite(v) || v < -1.0e-6f || v > 1.000001f) return false;
        }
        return true;
    };
    bool all_nmep_bounded = check_prob_bounds(suite.prob_uh_75) &&
                            check_prob_bounds(suite.prob_uh_150) &&
                            check_prob_bounds(suite.prob_hail_25mm) &&
                            check_prob_bounds(suite.prob_hail_50mm) &&
                            check_prob_bounds(suite.prob_gust_25ms) &&
                            check_prob_bounds(suite.prob_fzra_5mm) &&
                            check_prob_bounds(suite.prob_snow_15cm);
    bool monotonic_ok = true;
    for (size_t idx = 0; idx < n2; ++idx) {
        if (suite.prob_uh_150[idx] > suite.prob_uh_75[idx] + 1.0e-5f) monotonic_ok = false;
        if (suite.prob_hail_50mm[idx] > suite.prob_hail_25mm[idx] + 1.0e-5f) monotonic_ok = false;
    }
    const float max_uh75  = *std::max_element(suite.prob_uh_75.begin(), suite.prob_uh_75.end());
    const float max_uh150 = *std::max_element(suite.prob_uh_150.begin(), suite.prob_uh_150.end());
    const float max_snow  = *std::max_element(suite.prob_snow_15cm.begin(), suite.prob_snow_15cm.end());
    const float corner_uh = suite.prob_uh_75[0];
    std::cout << std::setprecision(4)
              << "  NMEP 7-hazard suite: max(UH75)=" << max_uh75
              << ", max(UH150)=" << max_uh150 << ", max(Snow15cm)=" << max_snow
              << ", corner(UH75)=" << corner_uh << "\n";
    check(all_nmep_bounded && monotonic_ok && max_uh75 > 0.70f && max_uh150 > 0.35f &&
              max_snow > 0.70f && corner_uh < 0.05f,
          "W4.1 NMEP 7-hazard suite strictly bounded in [0,1], monotonic in threshold & sharp");

    // 5C. Fair CRPS (vs brute-force O(M^2)), Fortin Spread-Skill Ratio, and Brier Skill Score (BSS)
    const int n_pts_v = 2500;
    std::vector<float> truth(static_cast<size_t>(n_pts_v));
    std::vector<float> ens_cal(static_cast<size_t>(ne) * static_cast<size_t>(n_pts_v));
    std::vector<float> ens_bad(static_cast<size_t>(ne) * static_cast<size_t>(n_pts_v));
    std::vector<float> ens_perf(static_cast<size_t>(ne) * static_cast<size_t>(n_pts_v));

    // Exchangeable Gaussian draws: truth ~ N(0, 1), calibrated members ~ N(0, 1),
    // bad members biased by +1.5 and under-dispersed (sigma = 0.25)
    for (int p = 0; p < n_pts_v; ++p) {
        const float y = static_cast<float>(ensemble::hash_gaussian(99991ULL, 0ULL, static_cast<uint64_t>(p), 0ULL, 0ULL));
        truth[static_cast<size_t>(p)] = y;
        for (int e = 0; e < ne; ++e) {
            const float z = static_cast<float>(ensemble::hash_gaussian(99991ULL, 1ULL, static_cast<uint64_t>(p), static_cast<uint64_t>(e), 0ULL));
            const size_t idx = static_cast<size_t>(e) * static_cast<size_t>(n_pts_v) + static_cast<size_t>(p);
            ens_cal[idx]  = z;
            ens_bad[idx]  = 1.5f + 0.25f * z;
            ens_perf[idx] = y;
        }
    }

    // Verify O(M log M) Fair CRPS against exact O(M^2) definition on first 64 points
    double bf_crps = 0.0;
    for (int p = 0; p < 64; ++p) {
        double t1 = 0.0, t2 = 0.0;
        for (int e = 0; e < ne; ++e) {
            const double xe = ens_cal[static_cast<size_t>(e) * static_cast<size_t>(n_pts_v) + static_cast<size_t>(p)];
            t1 += std::abs(xe - static_cast<double>(truth[static_cast<size_t>(p)]));
            for (int f = 0; f < ne; ++f) {
                const double xf = ens_cal[static_cast<size_t>(f) * static_cast<size_t>(n_pts_v) + static_cast<size_t>(p)];
                t2 += std::abs(xe - xf);
            }
        }
        bf_crps += t1 / static_cast<double>(ne) - t2 / (2.0 * static_cast<double>(ne) * static_cast<double>(ne - 1));
    }
    bf_crps /= 64.0;
    std::vector<float> sub_cal(static_cast<size_t>(ne) * 64u);
    for (int e = 0; e < ne; ++e) {
        for (int p = 0; p < 64; ++p) {
            sub_cal[static_cast<size_t>(e) * 64u + static_cast<size_t>(p)] =
                ens_cal[static_cast<size_t>(e) * static_cast<size_t>(n_pts_v) + static_cast<size_t>(p)];
        }
    }
    const double fast_crps64 = ens_prod::compute_fair_crps(sub_cal.data(), ne, 64u, truth.data());

    const auto sc_perf = ens_prod::compute_probabilistic_scorecard(ens_perf.data(), ne, static_cast<size_t>(n_pts_v), truth.data());
    const auto sc_cal  = ens_prod::compute_probabilistic_scorecard(ens_cal.data(), ne, static_cast<size_t>(n_pts_v), truth.data());
    const auto sc_bad  = ens_prod::compute_probabilistic_scorecard(ens_bad.data(), ne, static_cast<size_t>(n_pts_v), truth.data());

    // Brier Skill Score checks (perfect=1, climo=0, inverted<0, skillful>0.3)
    std::vector<float> p_perf(static_cast<size_t>(n_pts_v)), p_climo(static_cast<size_t>(n_pts_v)),
                       p_inv(static_cast<size_t>(n_pts_v)), p_skill(static_cast<size_t>(n_pts_v));
    double hits = 0.0;
    for (int p = 0; p < n_pts_v; ++p) {
        const bool ev = (truth[static_cast<size_t>(p)] >= 0.5f);
        if (ev) hits += 1.0;
        p_perf[static_cast<size_t>(p)]  = ev ? 1.0f : 0.0f;
        p_inv[static_cast<size_t>(p)]   = ev ? 0.0f : 1.0f;
        p_skill[static_cast<size_t>(p)] = ev ? 0.80f : 0.15f;
    }
    const float br = static_cast<float>(hits / static_cast<double>(n_pts_v));
    std::fill(p_climo.begin(), p_climo.end(), br);

    const auto bs_perf  = ens_prod::compute_brier_skill_score(p_perf.data(),  truth.data(), static_cast<size_t>(n_pts_v), 0.5f);
    const auto bs_climo = ens_prod::compute_brier_skill_score(p_climo.data(), truth.data(), static_cast<size_t>(n_pts_v), 0.5f);
    const auto bs_inv   = ens_prod::compute_brier_skill_score(p_inv.data(),   truth.data(), static_cast<size_t>(n_pts_v), 0.5f);
    const auto bs_skill = ens_prod::compute_brier_skill_score(p_skill.data(), truth.data(), static_cast<size_t>(n_pts_v), 0.5f);

    // Also verify Kokkos View wrappers in echo::ensemble::diagnostics
    GridConfig dcfg;
    dcfg.nx = 20; dcfg.ny = 20; dcfg.nz = 4; dcfg.ng = 1; dcfg.n_ens = ne;
    View3D<Real> v_ens("test.ens", ne, dcfg.ny_tot(), dcfg.nx_tot());
    View2D<Real> v_tru("test.tru", dcfg.ny_tot(), dcfg.nx_tot());
    View2D<Real> v_prb("test.prb", dcfg.ny_tot(), dcfg.nx_tot());
    auto h_ve = Kokkos::create_mirror_view(v_ens);
    auto h_vt = Kokkos::create_mirror_view(v_tru);
    auto h_vp = Kokkos::create_mirror_view(v_prb);
    for (int j = 0; j < dcfg.ny; ++j) {
        for (int i = 0; i < dcfg.nx; ++i) {
            const int idx = j * dcfg.nx + i;
            h_vt(1 + j, 1 + i) = truth[static_cast<size_t>(idx)];
            h_vp(1 + j, 1 + i) = p_skill[static_cast<size_t>(idx)];
            for (int e = 0; e < ne; ++e) {
                h_ve(e, 1 + j, 1 + i) = ens_cal[static_cast<size_t>(e) * static_cast<size_t>(n_pts_v) + static_cast<size_t>(idx)];
            }
        }
    }
    Kokkos::deep_copy(v_ens, h_ve);
    Kokkos::deep_copy(v_tru, h_vt);
    Kokkos::deep_copy(v_prb, h_vp);
    const auto view_m = ensemble::compute_ensemble_prob_metrics(dcfg, v_ens, v_tru);
    const double view_bss = ensemble::compute_brier_skill_score(dcfg, v_prb, v_tru, Real(0.5));

    // 5D. Config IO-3 out_profile & new presets roundtrip check
    RunConfig r1km, mig_cfg;
    std::string cfg_err;
    std::vector<std::string> cfg_warn;
    const bool p1_ok = make_preset_config("regional_1km", r1km, false) && validate_config(r1km, cfg_warn, cfg_err);
    const bool p2_ok = make_preset_config("southern_ontario_2km_mig", mig_cfg, false) && validate_config(mig_cfg, cfg_warn, cfg_err);
    const bool ov_ok = apply_config_override(r1km, "io.out_profile=core", cfg_err) &&
                       r1km.io.out_profile == OutputProfile::Core;
    RunConfig r1km_rt;
    const bool rt_ok = load_config_string(serialize_config_toml(mig_cfg), r1km_rt, cfg_err) &&
                       r1km_rt.io.out_profile == OutputProfile::Core && r1km_rt.spp.enabled &&
                       r1km_rt.grid.nx == 480 && r1km_rt.grid.ny == 360 && r1km_rt.grid.n_ens == 10;

    std::cout << std::setprecision(5)
              << "  Fair CRPS: O(M log M) vs O(M^2) err=" << std::abs(fast_crps64 - bf_crps)
              << ", cal=" << sc_cal.fair_crps << " vs bad=" << sc_bad.fair_crps << "\n"
              << "  Spread-Skill ratio: cal=" << sc_cal.spread_skill_ratio
              << " (ideal=1.000) vs bad=" << sc_bad.spread_skill_ratio << "\n"
              << "  BSS: perf=" << bs_perf.bss << ", climo=" << bs_climo.bss
              << ", skill=" << bs_skill.bss << ", inv=" << bs_inv.bss
              << ", view_bss=" << view_bss << "\n";

    check(std::abs(fast_crps64 - bf_crps) < 1.0e-10,
          "O(M log M) Fair CRPS matches exact brute-force O(M^2) formula (<1e-10)");
    check(sc_perf.fair_crps == 0.0 && sc_perf.rmse == 0.0,
          "Perfect ensemble achieves exact 0.0 Fair CRPS and 0.0 RMSE");
    check(sc_cal.fair_crps < 0.65 * sc_bad.fair_crps &&
              sc_cal.spread_skill_ratio > 0.90 && sc_cal.spread_skill_ratio < 1.10 &&
              sc_bad.spread_skill_ratio < 0.30,
          "Fair CRPS & Fortin Spread-Skill cleanly distinguish calibrated (SSR~1.0) vs biased/under-dispersed");
    check(std::abs(bs_perf.bss - 1.0) < 1.0e-9 && std::abs(bs_climo.bss) < 1.0e-9 &&
              bs_inv.bss < -0.5 && bs_skill.bss > 0.5 && view_m.n_valid == 400u && view_bss > 0.4,
          "Brier Skill Score math & Kokkos View diagnostic wrappers verified");
    check(p1_ok && p2_ok && ov_ok && rt_ok &&
              std::abs(r1km.grid.dx - 1000.0) < 1e-6 && std::abs(r1km.model.dt - 30.0) < 1e-6,
          "IO-3 out_profile (core|full), SPP config, regional_1km & southern_ontario_2km_mig presets verified");
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "============================================================\n";
        std::cout << "  ECHO Gate #11: Advanced Physics, Stretched Grid, 4D-LETKF & W4\n";
        std::cout << "============================================================\n";
        test_prognostic_nc_twomey();
        test_stretched_horizontal_grid();
        test_4d_letkf_and_desroziers();
        test_spp_stochastic_parameters();
        test_w41_pmm_nmep_and_prob_metrics();
        std::cout << "\n============================================================\n";
        std::cout << "  Summary: " << g_pass << " PASSED, " << g_fail << " FAILED\n";
        std::cout << "============================================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
