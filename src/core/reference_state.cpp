#include "core/reference_state.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace echo {

ReferenceState::ReferenceState(const Grid& grid) : nz_(grid.cfg.nz) {
    theta_tab_  = View1D<Real>("ref.theta_tab", N_TAB + 1);
    thetav_tab_ = View1D<Real>("ref.thetav_tab", N_TAB + 1);
    pi_tab_     = View1D<Real>("ref.pi_tab", N_TAB + 1);
    rho_tab_    = View1D<Real>("ref.rho_tab", N_TAB + 1);
    cs2_tab_    = View1D<Real>("ref.cs2_tab", N_TAB + 1);
    qv_tab_     = View1D<Real>("ref.qv_tab", N_TAB + 1);

    h_theta_tab_  = Kokkos::create_mirror_view(theta_tab_);
    h_thetav_tab_ = Kokkos::create_mirror_view(thetav_tab_);
    h_pi_tab_     = Kokkos::create_mirror_view(pi_tab_);
    h_rho_tab_    = Kokkos::create_mirror_view(rho_tab_);
    h_cs2_tab_    = Kokkos::create_mirror_view(cs2_tab_);
    h_qv_tab_     = Kokkos::create_mirror_view(qv_tab_);
    h_z_s_        = grid.host_z_s();

    const double z_max = grid.cfg.z_top + 500.0;
    inv_dz_tab_ = static_cast<Real>(static_cast<double>(N_TAB) / z_max);
    theta_bar  = {theta_tab_,  grid.z_s, inv_dz_tab_, N_TAB};
    thetav_bar = {thetav_tab_, grid.z_s, inv_dz_tab_, N_TAB};
    pi_bar     = {pi_tab_,     grid.z_s, inv_dz_tab_, N_TAB};
    rho_bar    = {rho_tab_,    grid.z_s, inv_dz_tab_, N_TAB};
    cs2_bar    = {cs2_tab_,    grid.z_s, inv_dz_tab_, N_TAB};
    qv_bar     = {qv_tab_,     grid.z_s, inv_dz_tab_, N_TAB};
    dth_dz_bar = {theta_bar,   grid.z_s, nz_};
}

void ReferenceState::init_from_profile(const Grid& grid,
                                       const std::function<double(double)>& theta_profile,
                                       const std::function<double(double)>& qv_profile,
                                       double p_sfc) {
    nz_ = grid.cfg.nz;

    // Fine 1D RK4 integration of d(pi)/dz = -g / (cp * theta_v(z)) in FP64 (10 substeps per table interval)
    constexpr int SUB = 10;
    const int n_rk = N_TAB * SUB;
    const double z_max = grid.cfg.z_top + 500.0;
    const double dz_rk = z_max / static_cast<double>(n_rk);
    inv_dz_tab_ = static_cast<Real>(static_cast<double>(N_TAB) / z_max);

    auto eval_theta_v = [&](double z) {
        double th = theta_profile(z);
        double qv = qv_profile(z);
        return th * (1.0 + phys::rv_rd_m1 * qv);
    };

    double pi_cur = std::pow(p_sfc / phys::p0, phys::Rd_cp);
    for (int m = 0; m <= N_TAB; ++m) {
        const double z = (static_cast<double>(m) / static_cast<double>(N_TAB)) * z_max;
        const double th  = theta_profile(z);
        const double qv  = qv_profile(z);
        const double thv = th * (1.0 + phys::rv_rd_m1 * qv);
        const double rho = (phys::p0 / phys::Rd) * std::pow(pi_cur, phys::cv_Rd) / thv;
        const double cs2 = phys::gamma * phys::Rd * thv * pi_cur;

        h_theta_tab_(m)  = static_cast<Real>(th);
        h_thetav_tab_(m) = static_cast<Real>(thv);
        h_pi_tab_(m)     = static_cast<Real>(pi_cur);
        h_rho_tab_(m)    = static_cast<Real>(rho);
        h_cs2_tab_(m)    = static_cast<Real>(cs2);
        h_qv_tab_(m)     = static_cast<Real>(qv);

        if (m < N_TAB) {
            for (int s = 0; s < SUB; ++s) {
                const double z0 = z + s * dz_rk;
                const double k1 = -phys::g / (phys::cp * eval_theta_v(z0));
                const double k2 = -phys::g / (phys::cp * eval_theta_v(z0 + 0.5 * dz_rk));
                const double k3 = -phys::g / (phys::cp * eval_theta_v(z0 + 0.5 * dz_rk));
                const double k4 = -phys::g / (phys::cp * eval_theta_v(z0 + dz_rk));
                pi_cur += (dz_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            }
        }
    }

    Kokkos::deep_copy(theta_tab_, h_theta_tab_);
    Kokkos::deep_copy(thetav_tab_, h_thetav_tab_);
    Kokkos::deep_copy(pi_tab_, h_pi_tab_);
    Kokkos::deep_copy(rho_tab_, h_rho_tab_);
    Kokkos::deep_copy(cs2_tab_, h_cs2_tab_);
    Kokkos::deep_copy(qv_tab_, h_qv_tab_);

    h_z_s_     = grid.host_z_s();
    theta_bar  = {theta_tab_,  grid.z_s, inv_dz_tab_, N_TAB};
    thetav_bar = {thetav_tab_, grid.z_s, inv_dz_tab_, N_TAB};
    pi_bar     = {pi_tab_,     grid.z_s, inv_dz_tab_, N_TAB};
    rho_bar    = {rho_tab_,    grid.z_s, inv_dz_tab_, N_TAB};
    cs2_bar    = {cs2_tab_,    grid.z_s, inv_dz_tab_, N_TAB};
    qv_bar     = {qv_tab_,     grid.z_s, inv_dz_tab_, N_TAB};
    dth_dz_bar = {theta_bar,   grid.z_s, nz_};
}

void ReferenceState::init_constant_N(const Grid& grid, double theta0, double N, double p_sfc) {
    const double N2_g = (N * N) / phys::g;
    init_from_profile(
        grid,
        [theta0, N2_g](double z) { return theta0 * std::exp(N2_g * z); },
        [](double) { return 0.0; },
        p_sfc);
}

void ReferenceState::init_isentropic(const Grid& grid, double theta0, double p_sfc) {
    init_from_profile(
        grid,
        [theta0](double) { return theta0; },
        [](double) { return 0.0; },
        p_sfc);
}

}  // namespace echo
