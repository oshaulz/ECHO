#include "core/types.hpp"
#include "dynamics/gale/gale_2d.hpp"
#include "dynamics/gale/gale_duhamel.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "dynamics/gale/gale_vertical.hpp"
#include "physics/microphysics/p3.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace echo;
using namespace echo::gale;

// =============================================================================
// Gate 0A: Vertical Eigenspace & 22.4 deg 4,000 m SLEVE Fused Chebyshev
// =============================================================================
bool run_gate_0a() {
    std::cout << "\n=== Gate 0A: Sturm-Liouville Eigenspace & 22.4 deg 4,000 m |G|^2-SLEVE ===\n";

    constexpr int nx = 128;
    constexpr int nz = 60;
    constexpr double dx = 2000.0;
    constexpr double z_top = 32000.0;
    constexpr double dt = 60.0;
    constexpr double s1 = 10000.0;

    std::vector<double> x(nx);
    std::vector<double> h_topo(nx);
    for (int i = 0; i < nx; ++i) {
        x[static_cast<size_t>(i)] = (static_cast<double>(i) - 0.5 * static_cast<double>(nx)) * dx;
        const double r = x[static_cast<size_t>(i)] / 8083.0;
        h_topo[static_cast<size_t>(i)] = 4000.0 * std::exp(-r * r);
    }

    double max_slope_deg = 0.0;
    for (int i = 0; i < nx - 1; ++i) {
        const double sl = std::abs(h_topo[static_cast<size_t>(i + 1)] - h_topo[static_cast<size_t>(i)]) / dx;
        max_slope_deg = std::max(max_slope_deg, std::atan(sl) * 180.0 / phys::pi_num);
    }

    GaleSettings gs;
    gs.alpha_si = 0.55;
    gs.n_fast_modes = 15;
    gs.cheb_local_sweeps = 6;
    gs.cheb_outer_iters = 8;
    gs.cheb_lmin = 0.48;
    gs.cheb_lmax = 1.26;

    Gale2DHelmholtz helm;
    helm.init_isa_mountain(nx, nz, dx, z_top, dt, s1, h_topo, gs);

    const double orth_err = helm.eig.orthogonality_error();
    const double sym_err  = helm.symmetry_error();
    const double c0       = helm.eig.c_eff[0];
    const double c14      = helm.eig.c_eff[14];
    const double lam0_km  = helm.eig.lambda[0] * 1.0e-3;
    const double lam14_km = helm.eig.lambda[14] * 1.0e-3;
    const double lam15_km = helm.eig.lambda[15] * 1.0e-3;

    double max_cheb_bound_ge15 = 0.0;
    for (int m = 15; m < nz; ++m) {
        max_cheb_bound_ge15 = std::max(max_cheb_bound_ge15, helm.eig.cheb_local_bound(m, dx, 6, 2));
    }

    double lmin = 0.0, lmax = 0.0;
    helm.estimate_preconditioned_spectrum(lmin, lmax, 36, false);
    const double kappa = lmax / std::max(1.0e-12, lmin);

    // Steep-slope storm RHS right on the 22.4 deg flank + white-noise RHS
    std::vector<double> zeta(nz);
    for (int k = 0; k < nz; ++k) {
        const double s0 = static_cast<double>(k) / static_cast<double>(nz);
        const double s1k = static_cast<double>(k + 1) / static_cast<double>(nz);
        const double zh0 = z_top * (0.45 * s0 + 0.55 * s0 * s0);
        const double zh1 = z_top * (0.45 * s1k + 0.55 * s1k * s1k);
        zeta[static_cast<size_t>(k)] = 0.5 * (zh0 + zh1);
    }

    std::vector<double> b_storm(static_cast<size_t>(nx) * nz, 0.0);
    std::vector<double> b_noise(static_cast<size_t>(nx) * nz, 0.0);
    std::mt19937_64 rng(7ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (int i = 0; i < nx; ++i) {
        const double rx = (x[static_cast<size_t>(i)] - 8000.0) / 4000.0;
        for (int k = 0; k < nz; ++k) {
            const double rz = (zeta[static_cast<size_t>(k)] - 3000.0) / 2000.0;
            const size_t idx = static_cast<size_t>(i) * nz + k;
            b_storm[idx] = std::exp(-rx * rx) * std::exp(-rz * rz);
            b_noise[idx] = nd(rng);
        }
    }

    std::vector<double> x_pcg(b_storm.size(), 0.0);
    std::vector<double> x_cheb_storm(b_storm.size(), 0.0);
    std::vector<double> x_cheb_noise(b_noise.size(), 0.0);
    std::vector<double> hist_pcg, hist_storm, hist_noise;

    const double res_pcg_8   = helm.solve_pcg_fp64(b_storm.data(), x_pcg.data(), 8, 1.0e-15, false, &hist_pcg);
    const double res_storm_8 = helm.solve_fused_chebyshev(b_storm.data(), x_cheb_storm.data(), 8, true, true, &hist_storm);
    const double res_noise_8 = helm.solve_fused_chebyshev(b_noise.data(), x_cheb_noise.data(), 8, true, true, &hist_noise);

    // Solution agreement between 8-iter Fused Chebyshev and exact FP64 PCG
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t idx = 0; idx < x_pcg.size(); ++idx) {
        const double d = x_cheb_storm[idx] - x_pcg[idx];
        diff2 += d * d;
        ref2  += x_pcg[idx] * x_pcg[idx];
    }
    const double sol_rel_diff = std::sqrt(diff2 / std::max(1.0e-30, ref2));

    std::cout << std::scientific << std::setprecision(3)
              << "  Max terrain slope            : " << std::fixed << std::setprecision(2) << max_slope_deg << " deg\n"
              << "  Ez^T Dh Ez = I error         : " << std::scientific << std::setprecision(3) << orth_err << "\n"
              << "  H_SLEVE SPD symmetry error   : " << sym_err << "\n"
              << "  Modal speeds c0 / c14        : " << std::fixed << std::setprecision(2)
              << c0 << " / " << c14 << " m/s\n"
              << "  Screening lam0/lam14/lam15   : " << std::setprecision(3)
              << lam0_km << " / " << lam14_km << " / " << lam15_km << " km\n"
              << "  6-sw Cart Cheb bound (m>=15) : " << std::scientific << max_cheb_bound_ge15 << "\n"
              << "  |G|^2-SLEVE spectrum         : [" << std::fixed << std::setprecision(3)
              << lmin << ", " << lmax << "], kappa = " << kappa << "\n"
              << "  8-iter FP64 PCG (storm)      : " << std::scientific << res_pcg_8 << "\n"
              << "  8-iter Fused Cheb (storm)    : " << res_storm_8 << " (sol diff vs PCG: " << sol_rel_diff << ")\n"
              << "  8-iter Fused Cheb (noise)    : " << res_noise_8
              << " (6-iter: " << hist_noise[6] << ")\n";

    const bool ok = (orth_err < 1.0e-12) &&
                    (sym_err < 1.0e-12) &&
                    (c0 >= 305.0 && c0 <= 320.0) &&
                    (max_cheb_bound_ge15 < 1.0e-3) &&
                    (kappa < 2.5) &&
                    (res_storm_8 < 1.0e-4) &&
                    (res_noise_8 < 1.0e-4) &&
                    (sol_rel_diff < 1.0e-3);

    std::cout << (ok ? "  [PASS] Gate 0A verified!\n" : "  [FAIL] Gate 0A failed!\n");
    return ok;
}

// =============================================================================
// Gate 0B: Resting Schar Steep Mountain Hydrostatic Balance (30 steps @ dt=60s)
// =============================================================================
bool run_gate_0b() {
    std::cout << "\n=== Gate 0B: Resting Steep Schar SLEVE Mountain (30 steps, dt=60s) ===\n";

    Gale2DConfig cfg;
    cfg.nx = 96;
    cfg.nz = 60;
    cfg.dx = 1000.0;
    cfg.z_top = 32000.0;
    cfg.use_gale_stretch = true;
    cfg.sleve_s1 = 12000.0;
    cfg.sleve_s2 = 3500.0;
    cfg.dt = 60.0;
    cfg.rayleigh_depth = 8000.0;
    cfg.rayleigh_amp = 0.02;
    cfg.k_diff = 0.0;
    cfg.enable_microphysics = false;

    Gale2DDycore dycore(cfg);

    // Steep Schar mountain: h(x) = 2500 * exp(-(x/5000)^2) * cos^2(pi*x/4000)
    std::vector<double> h_topo(static_cast<size_t>(cfg.nx));
    for (int i = 0; i < cfg.nx; ++i) {
        const double x = (static_cast<double>(i) - 0.5 * static_cast<double>(cfg.nx) + 0.5) * cfg.dx;
        const double env = std::exp(-(x / 5000.0) * (x / 5000.0));
        const double wav = std::cos(phys::pi_num * x / 4000.0);
        h_topo[static_cast<size_t>(i)] = 2500.0 * env * wav * wav;
    }
    dycore.set_terrain(h_topo);
    dycore.init_reference_constant_N(300.0, 0.01);

    Gale2DState st;
    dycore.init_state_rest(st);
    const auto d0 = dycore.compute_diagnostics(st);

    dycore.advance(st, 30);
    const auto d1 = dycore.compute_diagnostics(st);
    const double mass_drift = std::abs(d1.total_dry_mass - d0.total_dry_mass) / d0.total_dry_mass;

    std::cout << std::scientific << std::setprecision(4)
              << "  max|w| (t=1800s) : " << d1.max_abs_w << " m/s\n"
              << "  max|u| (t=1800s) : " << d1.max_abs_u << " m/s\n"
              << "  Dry mass drift   : " << mass_drift << "\n";

    const bool ok = (d1.max_abs_w < 1.0e-12) && (d1.max_abs_u < 1.0e-12) && (mass_drift < 1.0e-14);
    std::cout << (ok ? "  [PASS] Gate 0B verified!\n" : "  [FAIL] Gate 0B failed!\n");
    return ok;
}

// =============================================================================
// Gate 0C: Moving Steep Mountain Wave (U0=10 m/s over steep SLEVE mountain)
// =============================================================================
bool run_gate_0c() {
    std::cout << "\n=== Gate 0C: Moving Steep Mountain Wave (U0=10 m/s, dt=30s) ===\n";

    Gale2DConfig cfg;
    cfg.nx = 128;
    cfg.nz = 60;
    cfg.dx = 2000.0;
    cfg.z_top = 32000.0;
    cfg.use_gale_stretch = true;
    cfg.sleve_s1 = 10000.0;
    cfg.sleve_s2 = 3500.0;
    cfg.dt = 30.0;
    cfg.rayleigh_depth = 8000.0;
    cfg.rayleigh_amp = 0.02;
    cfg.k_diff = 0.0;
    cfg.enable_microphysics = false;
    cfg.use_pcg_reference = false;
    cfg.fp16_local_modes = true;
    cfg.settings.cheb_outer_iters = 8;

    // Steep 22.4 deg 4,000 m mountain
    std::vector<double> h_topo(static_cast<size_t>(cfg.nx));
    for (int i = 0; i < cfg.nx; ++i) {
        const double x = (static_cast<double>(i) - 0.5 * static_cast<double>(cfg.nx) + 0.5) * cfg.dx;
        const double r = x / 8083.0;
        h_topo[static_cast<size_t>(i)] = 4000.0 * std::exp(-r * r);
    }

    // Run zero-Allreduce Fused Chebyshev dycore
    Gale2DDycore dycore_cheb(cfg);
    dycore_cheb.set_terrain(h_topo);
    dycore_cheb.init_reference_constant_N(300.0, 0.01);

    Gale2DState st_cheb;
    dycore_cheb.init_state_rest(st_cheb);

    // Initialize balanced terrain-following flow U0 = 10 m/s, w = U0 * G_{x,w}
    constexpr double U0 = 10.0;
    for (int i = 0; i < cfg.nx; ++i) {
        for (int k = 0; k < cfg.nz; ++k) {
            st_cheb.u[static_cast<size_t>(i) * cfg.nz + k] = U0;
        }
        for (int k = 0; k <= cfg.nz; ++k) {
            st_cheb.w[static_cast<size_t>(i) * (cfg.nz + 1) + k] =
                U0 * dycore_cheb.gx_w[static_cast<size_t>(i) * (cfg.nz + 1) + k];
        }
    }

    // Reference exact FP64 PCG dycore run for head-to-head accuracy verification
    Gale2DConfig cfg_pcg = cfg;
    cfg_pcg.use_pcg_reference = true;
    cfg_pcg.fp16_local_modes = false;
    Gale2DDycore dycore_pcg(cfg_pcg);
    dycore_pcg.set_terrain(h_topo);
    dycore_pcg.init_reference_constant_N(300.0, 0.01);
    Gale2DState st_pcg = st_cheb;

    const auto d0 = dycore_cheb.compute_diagnostics(st_cheb);
    const int n_steps = 40;  // 1200 s = 20 min
    dycore_cheb.advance(st_cheb, n_steps);
    dycore_pcg.advance(st_pcg, n_steps);

    const auto d1 = dycore_cheb.compute_diagnostics(st_cheb);
    const double dry_mass_err = std::abs(d1.total_dry_mass - d0.total_dry_mass) / d0.total_dry_mass;

    double w_diff2 = 0.0, w_ref2 = 0.0;
    for (size_t idx = 0; idx < st_cheb.w.size(); ++idx) {
        const double dw = st_cheb.w[idx] - st_pcg.w[idx];
        w_diff2 += dw * dw;
        w_ref2  += st_pcg.w[idx] * st_pcg.w[idx];
    }
    const double w_rel_err = std::sqrt(w_diff2 / std::max(1.0e-30, w_ref2));

    std::cout << std::fixed << std::setprecision(4)
              << "  Mountain wave max|w|         : " << d1.max_abs_w << " m/s (max|u|=" << d1.max_abs_u << " m/s)\n"
              << "  theta' perturbation range    : [" << d1.min_theta_p << ", " << d1.max_theta_p << "] K\n"
              << std::scientific << std::setprecision(3)
              << "  Max Fused Cheb rel res (8it) : " << d1.max_helm_rel_res << "\n"
              << "  Cheb vs FP64-PCG w L2 diff   : " << w_rel_err * 100.0 << " %\n"
              << "  Dry mass conservation err    : " << dry_mass_err << "\n";

    const bool ok = std::isfinite(d1.max_abs_w) &&
                    (d1.max_abs_w > 0.2 && d1.max_abs_w < 25.0) &&
                    (d1.max_helm_rel_res < 1.0e-4) &&
                    (w_rel_err < 5.0e-3) &&
                    (dry_mass_err < 1.0e-12);
    std::cout << (ok ? "  [PASS] Gate 0C verified!\n" : "  [FAIL] Gate 0C failed!\n");
    return ok;
}

// =============================================================================
// Gate 0D: 2D Forced Duhamel Frontogenesis + Straka Cold Density Current
// =============================================================================
bool run_gate_0d() {
    std::cout << "\n=== Gate 0D-1: 2D Forced Duhamel Frontogenesis (2-Map 4km vs Fine Cubic SL) ===\n";

    constexpr int N = 64;
    constexpr double L = 128.0;
    constexpr double dx = L / static_cast<double>(N);
    constexpr int nsteps = 36;
    constexpr double dt = 1.0;
    constexpr double T_tot = nsteps * dt;

    auto vel = [](double x, double y, double t, double& u, double& v) {
        const double mod = 0.75 + 0.35 * std::cos(phys::pi_num * t / T_tot);
        const double sx  = std::sin(phys::pi_num * x / L);
        const double sy  = std::sin(phys::pi_num * y / L);
        u = -2.2 * mod * (sx * sx) * std::sin(2.0 * phys::pi_num * y / L);
        v =  2.2 * mod * (sy * sy) * std::sin(2.0 * phys::pi_num * x / L);
    };

    auto q0_init = [](double x, double y) {
        const double r = std::hypot(x - 0.5 * L, y - 0.32 * L);
        return 0.5 * (1.0 - std::tanh((r - 20.0) / 1.8));
    };

    auto source_nl = [](double x, double y, double q_val) {
        const double rx = (x - 0.62 * L) / 10.0;
        const double ry = (y - 0.58 * L) / 6.0;
        return 0.018 * std::exp(-(rx * rx + ry * ry)) * std::max(0.0, 1.15 - 0.35 * q_val);
    };

    std::vector<double> q0(static_cast<size_t>(N) * N);
    for (int i = 0; i < N; ++i) {
        const double x = (static_cast<double>(i) + 0.5) * dx;
        for (int j = 0; j < N; ++j) {
            const double y = (static_cast<double>(j) + 0.5) * dx;
            q0[static_cast<size_t>(i) * N + j] = q0_init(x, y);
        }
    }

    // 1. Exact Lagrangian reference (4-substep RK2)
    constexpr int nsub = 4;
    constexpr int total_sub = nsteps * nsub;
    constexpr double dt_sub = dt / static_cast<double>(nsub);
    std::vector<double> q_exact(static_cast<size_t>(N) * N, 0.0);
    std::vector<double> tx(static_cast<size_t>(total_sub + 1));
    std::vector<double> ty(static_cast<size_t>(total_sub + 1));

    for (int i = 0; i < N; ++i) {
        const double x0 = (static_cast<double>(i) + 0.5) * dx;
        for (int j = 0; j < N; ++j) {
            const double y0 = (static_cast<double>(j) + 0.5) * dx;
            double xb = x0, yb = y0;
            tx[0] = xb;
            ty[0] = yb;
            for (int step = total_sub - 1; step >= 0; --step) {
                const double t_cur = static_cast<double>(step + 1) * dt_sub;
                double u1 = 0.0, v1 = 0.0, u2 = 0.0, v2 = 0.0;
                vel(xb, yb, t_cur, u1, v1);
                vel(xb - 0.5 * dt_sub * u1, yb - 0.5 * dt_sub * v1, t_cur - 0.5 * dt_sub, u2, v2);
                xb = wrap_coord(xb - dt_sub * u2, L);
                yb = wrap_coord(yb - dt_sub * v2, L);
                tx[static_cast<size_t>(total_sub - step)] = xb;
                ty[static_cast<size_t>(total_sub - step)] = yb;
            }
            double qv = q0_init(tx[static_cast<size_t>(total_sub)], ty[static_cast<size_t>(total_sub)]);
            for (int s = total_sub - 1; s >= 0; --s) {
                const double x_start = tx[static_cast<size_t>(s + 1)];
                const double y_start = ty[static_cast<size_t>(s + 1)];
                const double xm = 0.5 * (x_start + tx[static_cast<size_t>(s)]);
                const double ym = 0.5 * (y_start + ty[static_cast<size_t>(s)]);
                const double k1 = source_nl(x_start, y_start, qv);
                const double k2 = source_nl(xm, ym, qv + 0.5 * dt_sub * k1);
                qv += dt_sub * k2;
            }
            q_exact[static_cast<size_t>(i) * N + j] = qv;
        }
    }

    // 2. Standard 36-step fine cubic SL
    std::vector<double> q_sl = q0;
    for (int step = 0; step < nsteps; ++step) {
        step_cubic_sl_2d(q_sl, N, N, L, L, static_cast<double>(step) * dt, dt, vel, source_nl);
    }

    // 3. GALE 2-map 4km Duhamel + fine dq_S + donor-capped tile-local FV Priestley
    Duhamel2DConfig dcfg;
    dcfg.nx = N;
    dcfg.ny = N;
    dcfg.lx = L;
    dcfg.ly = L;
    dcfg.coarse_factor = 2;
    dcfg.tile_n = TILE_N;
    dcfg.window_steps = nsteps / 2;
    dcfg.max_maps = 2;
    dcfg.nonnegative = true;
    dcfg.use_bf16_snap = false;

    Duhamel2DTransport duh(dcfg);
    duh.init(q0);
    for (int step = 0; step < nsteps; ++step) {
        duh.step(static_cast<double>(step) * dt, dt, vel, source_nl);
    }
    const std::vector<double> q_gale = duh.reconstruct_and_restore();

    auto compute_max_grad = [&](const std::vector<double>& f) {
        double gmax = 0.0;
        for (int i = 0; i < N; ++i) {
            const int im = std::max(0, i - 1);
            const int ip = std::min(N - 1, i + 1);
            const double d_x = static_cast<double>(ip - im) * dx;
            for (int j = 0; j < N; ++j) {
                const int jm = std::max(0, j - 1);
                const int jp = std::min(N - 1, j + 1);
                const double d_y = static_cast<double>(jp - jm) * dx;
                const double gx = (f[static_cast<size_t>(ip) * N + j] - f[static_cast<size_t>(im) * N + j]) / d_x;
                const double gy = (f[static_cast<size_t>(i) * N + jp] - f[static_cast<size_t>(i) * N + jm]) / d_y;
                gmax = std::max(gmax, std::hypot(gx, gy));
            }
        }
        return gmax;
    };

    double mse_sl = 0.0, mse_gale = 0.0;
    double min_q_gale = q_gale[0];
    for (size_t idx = 0; idx < q_exact.size(); ++idx) {
        const double d_sl = q_sl[idx] - q_exact[idx];
        const double d_ga = q_gale[idx] - q_exact[idx];
        mse_sl   += d_sl * d_sl;
        mse_gale += d_ga * d_ga;
        min_q_gale = std::min(min_q_gale, q_gale[idx]);
    }
    const double rmse_sl   = std::sqrt(mse_sl / static_cast<double>(q_exact.size()));
    const double rmse_gale = std::sqrt(mse_gale / static_cast<double>(q_exact.size()));
    const double rmse_ratio = rmse_sl / std::max(1.0e-18, rmse_gale);

    const double grad_ex   = compute_max_grad(q_exact);
    const double grad_sl   = compute_max_grad(q_sl);
    const double grad_gale = compute_max_grad(q_gale);
    const double peak_grad_pct = 100.0 * grad_gale / grad_ex;
    const double max_tile_err  = duh.max_tile_conservation_error(q_gale);

    std::cout << std::fixed << std::setprecision(4)
              << "  RMSE (SL vs GALE)            : " << rmse_sl << " vs " << rmse_gale
              << " (" << std::setprecision(2) << rmse_ratio << "x lower!)\n"
              << "  Peak gradient (SL vs GALE)   : " << std::setprecision(1)
              << 100.0 * grad_sl / grad_ex << "% vs " << peak_grad_pct << "%\n"
              << std::scientific << std::setprecision(3)
              << "  min(q_gale)                  : " << min_q_gale << "\n"
              << "  Max tile-local FV residual   : " << max_tile_err << "\n";

    const bool duh_ok = (rmse_ratio >= 3.0) &&
                        (peak_grad_pct > 95.0) &&
                        (min_q_gale >= 0.0) &&
                        (max_tile_err < 1.0e-12);

    // -------------------------------------------------------------------------
    // Gate 0D-2: Straka et al. (1993) Cold Density Current in 2D GALE Dycore
    // -------------------------------------------------------------------------
    std::cout << "\n=== Gate 0D-2: Straka Density Current in 2D GALE Dycore (t=900s) ===\n";

    Gale2DConfig scfg;
    scfg.nx = 256;
    scfg.nz = 32;
    scfg.dx = 200.0;
    scfg.z_top = 6400.0;
    scfg.use_gale_stretch = false;
    scfg.dt = 3.0;          // 3x larger timestep than RK3-HEVI!
    scfg.rayleigh_depth = 0.0;
    scfg.k_diff = 75.0;     // Exact Straka constant viscosity K = 75 m^2/s
    scfg.enable_microphysics = false;
    scfg.use_pcg_reference = false;
    scfg.fp16_local_modes = false;
    scfg.settings.cheb_outer_iters = 6;

    Gale2DDycore straka(scfg);
    straka.init_reference_isentropic(300.0);

    Gale2DState sst;
    straka.init_state_rest(sst);

    // Initialize Straka -15 K cold bubble centered at (x=0, z=3000 m)
    for (int i = 0; i < scfg.nx; ++i) {
        const double x = (static_cast<double>(i) - 0.5 * static_cast<double>(scfg.nx) + 0.5) * scfg.dx;
        for (int k = 0; k < scfg.nz; ++k) {
            const size_t idx = static_cast<size_t>(i) * scfg.nz + k;
            const double z = straka.z_s[idx];
            const double L_val = std::hypot(x / 4000.0, (z - 3000.0) / 2000.0);
            if (L_val <= 1.0) {
                const double dT = -7.5 * (std::cos(phys::pi_num * L_val) + 1.0);
                sst.thp[idx] = dT / straka.pi_bar[idx];
            }
        }
    }

    const auto sd0 = straka.compute_diagnostics(sst);
    straka.advance(sst, 300);  // 300 * 3 s = 900 s
    const auto sd1 = straka.compute_diagnostics(sst);

    double front_r = 0.0, front_l = 0.0;
    double field_sym_err = 0.0;
    for (int i = 0; i < scfg.nx; ++i) {
        const int imir = scfg.nx - 1 - i;
        const double x = (static_cast<double>(i) - 0.5 * static_cast<double>(scfg.nx) + 0.5) * scfg.dx;
        if (sst.thp[static_cast<size_t>(i) * scfg.nz] < -1.0) {
            if (x > front_r) front_r = x;
            if (-x > front_l) front_l = -x;
        }
        for (int k = 0; k < scfg.nz; ++k) {
            const double diff = std::abs(sst.thp[static_cast<size_t>(i) * scfg.nz + k] -
                                         sst.thp[static_cast<size_t>(imir) * scfg.nz + k]);
            field_sym_err = std::max(field_sym_err, diff);
        }
    }
    const double straka_mass_err = std::abs(sd1.total_dry_mass - sd0.total_dry_mass) / sd0.total_dry_mass;

    std::cout << std::fixed << std::setprecision(2)
              << "  Front position (R / L)       : " << front_r / 1000.0 << " / " << front_l / 1000.0 << " km\n"
              << "  theta' range                 : [" << sd1.min_theta_p << ", " << sd1.max_theta_p << "] K\n"
              << "  max|u| / max|w|              : " << sd1.max_abs_u << " / " << sd1.max_abs_w << " m/s\n"
              << std::scientific << std::setprecision(3)
              << "  Left-right theta' sym error  : " << field_sym_err << " K\n"
              << "  Dry mass conservation err    : " << straka_mass_err << "\n";

    const bool straka_ok = (front_r >= 13000.0 && front_r <= 17500.0) &&
                           (std::abs(front_r - front_l) < 1.0e-9) &&
                           (field_sym_err < 1.0e-10) &&
                           (sd1.min_theta_p >= -16.5 && sd1.min_theta_p <= -5.0 && sd1.max_theta_p < 1.0) &&
                           (straka_mass_err < 1.0e-12);

    const bool ok = duh_ok && straka_ok;
    std::cout << (ok ? "  [PASS] Gate 0D verified!\n" : "  [FAIL] Gate 0D failed!\n");
    return ok;
}

// =============================================================================
// Gate 0E: Moist Bryan-Fritsch Thermal + Shared 2M P3 (step_p3_column)
// =============================================================================
bool run_gate_0e() {
    std::cout << "\n=== Gate 0E: Moist Convective Thermal + Shared 2M P3 (t=900s) ===\n";

    Gale2DConfig mcfg;
    mcfg.nx = 80;
    mcfg.nz = 48;
    mcfg.dx = 500.0;
    mcfg.z_top = 14400.0;
    mcfg.use_gale_stretch = false;
    mcfg.dt = 5.0;  // 2.5x larger timestep than RK3-HEVI
    mcfg.rayleigh_depth = 2500.0;
    mcfg.rayleigh_amp = 1.0 / 180.0;
    mcfg.k_diff = 5.0;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 1.0e8;
    mcfg.use_pcg_reference = false;
    mcfg.fp16_local_modes = true;
    mcfg.settings.cheb_outer_iters = 6;

    Gale2DDycore moist(mcfg);
    moist.init_reference_from_profile(
        [](double z) {
            if (z < 12000.0) return 298.0 + 0.0032 * z;
            return 298.0 + 0.0032 * 12000.0 + 0.015 * (z - 12000.0);
        },
        [](double z) {
            return 0.0145 * std::exp(-z / 2800.0);
        });

    Gale2DState mst;
    moist.init_state_rest(mst);

    // Warm moist thermal bubble matching bench_moist_bubble.cpp
    for (int i = 0; i < mcfg.nx; ++i) {
        const double x = (static_cast<double>(i) - 0.5 * static_cast<double>(mcfg.nx) + 0.5) * mcfg.dx;
        for (int k = 0; k < mcfg.nz; ++k) {
            const size_t idx = static_cast<size_t>(i) * mcfg.nz + k;
            const double z = moist.z_s[idx];
            const double r = std::hypot(x / 4000.0, (z - 2000.0) / 1500.0);
            if (r < 1.0) {
                const double fac = std::cos(0.5 * phys::pi_num * r);
                const double dth = 3.0 * fac * fac;
                mst.thp[idx] = dth;

                const Real T_k = static_cast<Real>((moist.theta_bar[idx] + dth) * moist.pi_bar[idx]);
                const Real p_k = static_cast<Real>(phys::p0 * std::pow(moist.pi_bar[idx], phys::cp / phys::Rd));
                const Real qs  = echo::microphysics::qsat_from_es(echo::microphysics::esat_liquid(T_k), p_k);
                const Real qv_new = std::max(mst.qv[idx], static_cast<Real>(0.96) * qs);
                mst.qv[idx] = mst.qv[idx] + static_cast<Real>(fac * fac) * (qv_new - mst.qv[idx]);
            }
        }
    }

    const auto d0 = moist.compute_diagnostics(mst);
    const double water0 = d0.total_water_mass + d0.total_precip_mass;

    double peak_w  = 0.0;
    double peak_qc = 0.0;
    double peak_qr = 0.0;
    double peak_qi = 0.0;
    double min_q_ever = d0.min_q_all;

    const int n_steps = 180;  // 180 * 5 s = 900 s
    for (int s = 0; s < n_steps; ++s) {
        moist.step(mst);
        if ((s + 1) % 15 == 0) {
            const auto d = moist.compute_diagnostics(mst);
            peak_w     = std::max(peak_w, d.max_w);
            peak_qc    = std::max(peak_qc, d.max_qc);
            peak_qr    = std::max(peak_qr, d.max_qr);
            peak_qi    = std::max(peak_qi, d.max_qi);
            min_q_ever = std::min(min_q_ever, d.min_q_all);
        }
    }

    const auto d1 = moist.compute_diagnostics(mst);
    const double water1 = d1.total_water_mass + d1.total_precip_mass;
    const double water_drift_pct = 100.0 * std::abs(water1 - water0) / std::max(1.0, water0);
    const double dry_mass_err = std::abs(d1.total_dry_mass - d0.total_dry_mass) / d0.total_dry_mass;

    std::cout << std::fixed << std::setprecision(3)
              << "  Peak updraft max(w)          : " << peak_w << " m/s\n"
              << "  Peak qc / qr / qi            : " << peak_qc * 1000.0 << " / "
              << peak_qr * 1000.0 << " / " << peak_qi * 1000.0 << " g/kg\n"
              << "  Surface precip mass          : " << d1.total_precip_mass << " kg/m\n"
              << std::scientific << std::setprecision(3)
              << "  min(q_x) across all species  : " << min_q_ever << "\n"
              << "  Total water mass drift       : " << water_drift_pct << " %\n"
              << "  Dry mass conservation err    : " << dry_mass_err << "\n";

    const bool ok = std::isfinite(peak_w) &&
                    (peak_w > 4.0 && peak_w < 50.0) &&
                    (peak_qc > 5.0e-4) &&
                    (min_q_ever >= 0.0) &&
                    (water_drift_pct < 0.1) &&
                    (dry_mass_err < 1.0e-12);
    std::cout << (ok ? "  [PASS] Gate 0E verified!\n" : "  [FAIL] Gate 0E failed!\n");
    return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=====================================================================\n";
        std::cout << "  ECHO-GALE Gate 0 Crucible Verification Suite (bench_gale_2d)\n";
        std::cout << "=====================================================================\n";

        const bool ok_a = run_gate_0a();
        const bool ok_b = run_gate_0b();
        const bool ok_c = run_gate_0c();
        const bool ok_d = run_gate_0d();
        const bool ok_e = run_gate_0e();

        std::cout << "\n---------------------------------------------------------------------\n";
        if (ok_a && ok_b && ok_c && ok_d && ok_e) {
            std::cout << "[ALL PASS] ECHO-GALE Gate 0 (0A-0E) passed all verification criteria!\n";
        } else {
            std::cerr << "[FAIL] One or more Gate 0 checks failed ("
                      << "0A=" << ok_a << " 0B=" << ok_b << " 0C=" << ok_c
                      << " 0D=" << ok_d << " 0E=" << ok_e << ")\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
