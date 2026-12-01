#include "ensemble/stochastic.hpp"
#include "dynamics/boundary.hpp"
#include <cmath>

namespace echo::ensemble {

namespace {

// Multi-pass 2D binomial spatial smoother on a (n_ens, ny_tot, nx_tot) field (zero deep_copy via pointer swap)
void smooth_2d_field(View3D<Real>& f, View3D<Real>& work, const GridConfig& cfg, int passes) {
    const int ne = f.extent_int(0);
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const bool has_y = (ny > 1);

    for (int p = 0; p < passes; ++p) {
        auto src = f;
        auto dst = work;
        Kokkos::parallel_for(
            "stoch.smooth_pass",
            make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                int im = (i > ng) ? i - 1 : ng + nx - 1;
                int ip = (i < ng + nx - 1) ? i + 1 : ng;
                if (has_y) {
                    int jm = (j > ng) ? j - 1 : ng + ny - 1;
                    int jp = (j < ng + ny - 1) ? j + 1 : ng;
                    dst(e, j, i) = Real(0.25) * src(e, j, i) +
                                   Real(0.125) * (src(e, j, im) + src(e, j, ip) + src(e, jm, i) + src(e, jp, i)) +
                                   Real(0.0625) * (src(e, jm, im) + src(e, jm, ip) + src(e, jp, im) + src(e, jp, ip));
                } else {
                    dst(e, j, i) = Real(0.5) * src(e, j, i) + Real(0.25) * (src(e, j, im) + src(e, j, ip));
                }
            });
        std::swap(f, work);
    }
}

void center_and_scale_3d(View3D<Real>& f, int ne, int ny, int nx, int ng) {
    if (ne < 2) return;
    Kokkos::parallel_for(
        "stoch.ic_center",
        Kokkos::MDRangePolicy<ExecSpace, Kokkos::Rank<2>>({ng, ng}, {ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int j, int i) {
            Real mean = Real(0.0);
            for (int e = 0; e < ne; ++e) mean += f(e, j, i);
            mean /= static_cast<Real>(ne);
            Real var = Real(0.0);
            for (int e = 0; e < ne; ++e) {
                f(e, j, i) -= mean;
                var += f(e, j, i) * f(e, j, i);
            }
            Real std_val = Kokkos::sqrt(var / static_cast<Real>(ne - 1));
            if (std_val > Real(1.0e-6)) {
                for (int e = 0; e < ne; ++e) f(e, j, i) /= std_val;
            }
        });
}

}  // namespace

StochasticEngine::StochasticEngine(const GridConfig& cfg, uint64_t seed)
    : seed_(seed) {
    pat_  = View3D<Real>("stoch.pat", cfg.n_ens, cfg.ny_tot(), cfg.nx_tot());
    tmp_  = View3D<Real>("stoch.tmp", cfg.n_ens, cfg.ny_tot(), cfg.nx_tot());
    work_ = View3D<Real>("stoch.work", cfg.n_ens, cfg.ny_tot(), cfg.nx_tot());
    Kokkos::deep_copy(pat_, Real(0.0));
    Kokkos::deep_copy(tmp_, Real(0.0));
    Kokkos::deep_copy(work_, Real(0.0));
}

void StochasticEngine::advance_patterns(const GridConfig& cfg, double dt, double tau_s) {
    // Update slow AR(1) stochastic pattern every ~60 s (zero per-step cudaMalloc, 6x fewer passes!)
    constexpr double update_cadence_s = 60.0;
    time_since_update_ += dt;
    if (time_since_update_ < update_cadence_s) return;
    const double dt_eff = (step_counter_ == 0) ? dt : time_since_update_;
    time_since_update_ = 0.0;

    ++step_counter_;
    const int ne = cfg.n_ens;
    const int ny = cfg.ny;
    const int nx = cfg.nx;
    const int ng = cfg.ng;
    const Real phi = static_cast<Real>(std::exp(-dt_eff / std::max(1.0, tau_s)));
    // Variance restoration factor after 6-pass 2D binomial smoothing (~3.5x std gain)
    const Real innov_scale = static_cast<Real>(std::sqrt(std::max(0.0, 1.0 - phi * phi))) *
                             ((ny > 1) ? Real(3.5) : Real(2.0));

    auto pat = pat_;
    auto tmp = tmp_;
    const uint64_t s0 = seed_;
    const uint64_t sc = step_counter_;

    // Generate white noise innovation into preallocated tmp_
    Kokkos::parallel_for(
        "stoch.white_noise",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            tmp(e, j, i) = hash_gaussian(s0, sc, static_cast<uint64_t>(e),
                                         static_cast<uint64_t>(j), static_cast<uint64_t>(i));
        });

    smooth_2d_field(tmp_, work_, cfg, 6);
    tmp = tmp_;

    // AR(1) update: pat <- phi * pat + innov_scale * smooth_noise
    Kokkos::parallel_for(
        "stoch.ar1_update",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real val = phi * pat(e, j, i) + innov_scale * tmp(e, j, i);
            pat(e, j, i) = Kokkos::max(Real(-3.0), Kokkos::min(Real(3.0), val));
        });
}

void StochasticEngine::apply_sppt(const Grid& grid, const ModelConfig& mcfg, State& state,
                                  const View4D<Real>& th_before, const View4D<Real>& qv_before) {
    if (!mcfg.enable_sppt || grid.cfg.n_ens <= 1) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real stddev = static_cast<Real>(mcfg.sppt_stddev);
    const bool has_moist = mcfg.enable_microphysics;

    auto thp = state.theta_p;
    auto qv  = state.qv;
    auto pat = pat_;

    Kokkos::parallel_for(
        "stoch.apply_sppt",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            // Taper SPPT smoothly to zero at model lid and lowest level
            Real z_frac = static_cast<Real>(k) / static_cast<Real>(nz - 1);
            Real taper = (z_frac < Real(0.05)) ? (z_frac / Real(0.05))
                       : (z_frac > Real(0.85)) ? Kokkos::max(Real(0.0), (Real(1.0) - z_frac) / Real(0.15))
                                               : Real(1.0);
            Real pert = Kokkos::max(Real(-0.75), Kokkos::min(Real(0.75), stddev * pat(e, j, i) * taper));

            Real dth = thp(e, k, j, i) - th_before(e, k, j, i);
            thp(e, k, j, i) = th_before(e, k, j, i) + (Real(1.0) + pert) * dth;

            if (has_moist) {
                Real dqv = qv(e, k, j, i) - qv_before(e, k, j, i);
                qv(e, k, j, i) = Kokkos::max(Real(0.0), qv_before(e, k, j, i) + (Real(1.0) + pert) * dqv);
            }
        });
}

void StochasticEngine::apply_skeb(const Grid& grid, const ModelConfig& mcfg, State& state, double dt) {
    if (!mcfg.enable_skeb || grid.cfg.n_ens <= 1) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const Real amp = static_cast<Real>(mcfg.skeb_amp * dt);
    const bool has_y = (ny > 1);

    auto u = state.u;
    auto v = state.v;
    auto pat = pat_;

    // Rotational (non-divergent) streamfunction forcing: du = -d(psi)/dy, dv = +d(psi)/dx
    Kokkos::parallel_for(
        "stoch.apply_skeb",
        make_policy_4d({0, 1, ng, ng}, {ne, nz - 2, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            int jm = Kokkos::max(ng, j - 1);
            int jp = Kokkos::min(ng + ny - 1, j + 1);
            int im = Kokkos::max(ng, i - 1);
            int ip = Kokkos::min(ng + nx - 1, i + 1);
            Real dpsi_dy = has_y ? Real(0.5) * (pat(e, jp, i) - pat(e, jm, i)) : pat(e, j, i);
            Real dpsi_dx = Real(0.5) * (pat(e, j, ip) - pat(e, j, im));
            u(e, k, j, i) -= amp * dpsi_dy;
            if (has_y) v(e, k, j, i) += amp * dpsi_dx;
        });
}

void StochasticEngine::add_ic_perturbations(const Grid& grid, State& state,
                                            Real amp_theta, Real amp_wind, Real amp_qv,
                                            uint64_t seed, int smooth_passes) {
    const int ne = grid.cfg.n_ens;
    if (ne <= 1) return;

    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ny_t = grid.cfg.ny_tot();
    const int nx_t = grid.cfg.nx_tot();

    View3D<Real> p_th("ic.p_th", ne, ny_t, nx_t);
    View3D<Real> p_u("ic.p_u", ne, ny_t, nx_t);
    View3D<Real> p_v("ic.p_v", ne, ny_t, nx_t);
    View3D<Real> work("ic.work", ne, ny_t, nx_t);

    Kokkos::parallel_for(
        "stoch.ic_raw",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            p_th(e, j, i) = hash_gaussian(seed, 1ULL, static_cast<uint64_t>(e),
                                          static_cast<uint64_t>(j), static_cast<uint64_t>(i));
            p_u(e, j, i)  = hash_gaussian(seed, 2ULL, static_cast<uint64_t>(e),
                                          static_cast<uint64_t>(j), static_cast<uint64_t>(i));
            p_v(e, j, i)  = hash_gaussian(seed, 3ULL, static_cast<uint64_t>(e),
                                          static_cast<uint64_t>(j), static_cast<uint64_t>(i));
        });

    smooth_2d_field(p_th, work, grid.cfg, smooth_passes);
    smooth_2d_field(p_u, work, grid.cfg, smooth_passes);
    smooth_2d_field(p_v, work, grid.cfg, smooth_passes);

    // Center perturbations to exact zero mean across ensemble members & normalize RMS to 1
    center_and_scale_3d(p_th, ne, ny, nx, ng);
    center_and_scale_3d(p_u, ne, ny, nx, ng);
    center_and_scale_3d(p_v, ne, ny, nx, ng);

    auto thp = state.theta_p;
    auto u = state.u;
    auto v = state.v;
    auto qv = state.qv;
    auto z_s = grid.z_s;
    auto z_w = grid.z_w;

    // Project smooth mesoscale perturbations through lower troposphere (scale height ~2.5 km)
    Kokkos::parallel_for(
        "stoch.ic_apply",
        make_policy_4d({0, 0, ng, ng}, {ne, nz, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int k, int j, int i) {
            Real z_agl = z_s(k, j, i) - z_w(0, j, i);
            Real v_prof = Kokkos::exp(-(z_agl / Real(2500.0)) * (z_agl / Real(2500.0)));
            thp(e, k, j, i) += amp_theta * v_prof * p_th(e, j, i);
            u(e, k, j, i)   += amp_wind * v_prof * p_u(e, j, i);
            if (ny > 1) v(e, k, j, i) += amp_wind * v_prof * p_v(e, j, i);
            if (amp_qv > Real(0.0)) {
                qv(e, k, j, i) = Kokkos::max(Real(0.0), qv(e, k, j, i) + amp_qv * v_prof * p_th(e, j, i));
            }
        });

    bc::fill_dynamics_halos(state, grid.cfg);
    bc::fill_moisture_halos(state, grid.cfg);
}

}  // namespace echo::ensemble
