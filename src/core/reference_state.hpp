#pragma once

#include "core/grid.hpp"
#include "core/types.hpp"
#include <functional>

namespace echo {

// L1-cached 1D uniform lookup table evaluated on-the-fly at SLEVE physical height z_s(k, j, i).
// Eliminates 28 B/cell of 3D reference-state views (~98 KB total for all 6 tables -> 100% L1-resident).
template <typename Table1D, typename SleveViewT>
struct RefProfileView {
    Table1D    tab;
    SleveViewT z_s;
    Real       inv_dz_tab = Real(0.0);
    int        n_tab      = 0;

    ECHO_INLINE Real eval_at_z(Real z) const {
        const Real f = z * inv_dz_tab;
        if (!(f > Real(0.0))) return tab(0);
        if (f >= static_cast<Real>(n_tab)) return tab(n_tab);
        const int idx = static_cast<int>(f);
        const Real frac = f - static_cast<Real>(idx);
        const Real v0 = tab(idx);
        return v0 + frac * (tab(idx + 1) - v0);
    }

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        return eval_at_z(z_s(k, j, i));
    }
};

// On-the-fly discrete vertical gradient d(theta_bar)/dz at w-levels
template <typename RefViewT, typename SleveViewT>
struct RefDthDzView {
    RefViewT   theta_bar;
    SleveViewT z_s;
    int        nz = 0;

    ECHO_INLINE Real operator()(int k, int j, int i) const {
        if (k <= 0 || nz <= 1) return Real(0.0);
        const int kk = (k >= nz) ? (nz - 1) : k;
        const Real dz = z_s(kk, j, i) - z_s(kk - 1, j, i);
        return (dz > Real(1.0e-6))
                   ? (theta_bar(kk, j, i) - theta_bar(kk - 1, j, i)) / dz
                   : Real(0.0);
    }
};

// Exact 1D hydrostatic reference state evaluated on physical SLEVE heights z_s(k, j, i).
// Built via 40,000-step FP64 RK4 integration of d(pi)/dz = -g/(cp*theta_v(z)) and stored in
// 4096-interval L1-cached 1D tables (< 1e-7 relative interpolation error, 0.0002 B/cell VRAM).
struct ReferenceState {
    static constexpr int N_TAB = 4096;

    using RefView       = RefProfileView<View1D<Real>, Grid::MetricView>;
    using HostRefView   = RefProfileView<HostView1D<Real>, Grid::HostMetricView>;
    using DthDzView     = RefDthDzView<RefView, Grid::MetricView>;
    using HostDthDzView = RefDthDzView<HostRefView, Grid::HostMetricView>;

    // Device 1D lookup tables (N_TAB + 1 entries = 16.4 KB each; 98 KB total!)
    View1D<Real> theta_tab_;
    View1D<Real> thetav_tab_;
    View1D<Real> pi_tab_;
    View1D<Real> rho_tab_;
    View1D<Real> cs2_tab_;
    View1D<Real> qv_tab_;

    // Host mirrors of 1D lookup tables + SLEVE z_s for zero-allocation host access
    HostView1D<Real> h_theta_tab_, h_thetav_tab_, h_pi_tab_, h_rho_tab_, h_cs2_tab_, h_qv_tab_;
    Grid::HostMetricView h_z_s_{};
    Real inv_dz_tab_ = Real(0.0);
    int  nz_         = 0;

    // Zero-VRAM on-the-fly 3D reference functors (same operator()(k,j,i) API + eval_at_z(z)!)
    RefView   theta_bar;   // (nz, ny_tot, nx_tot) base dry potential temperature [K]
    RefView   thetav_bar;  // (nz, ny_tot, nx_tot) base virtual potential temperature [K]
    RefView   pi_bar;      // (nz, ny_tot, nx_tot) base Exner pressure (p/p0)^(Rd/cp)
    RefView   rho_bar;     // (nz, ny_tot, nx_tot) base air density [kg m^-3]
    RefView   cs2_bar;     // (nz, ny_tot, nx_tot) base sound speed squared [m^2 s^-2]
    RefView   qv_bar;      // (nz, ny_tot, nx_tot) base water vapor mixing ratio [kg kg^-1]
    DthDzView dth_dz_bar;  // (nz + 1, ny_tot, nx_tot) d(theta_bar)/dz at w-levels [K m^-1]

    HostRefView   host_theta_bar()  const { return {h_theta_tab_,  h_z_s_, inv_dz_tab_, N_TAB}; }
    HostRefView   host_thetav_bar() const { return {h_thetav_tab_, h_z_s_, inv_dz_tab_, N_TAB}; }
    HostRefView   host_pi_bar()     const { return {h_pi_tab_,     h_z_s_, inv_dz_tab_, N_TAB}; }
    HostRefView   host_rho_bar()    const { return {h_rho_tab_,    h_z_s_, inv_dz_tab_, N_TAB}; }
    HostRefView   host_cs2_bar()    const { return {h_cs2_tab_,    h_z_s_, inv_dz_tab_, N_TAB}; }
    HostRefView   host_qv_bar()     const { return {h_qv_tab_,     h_z_s_, inv_dz_tab_, N_TAB}; }
    HostDthDzView host_dth_dz_bar() const { return {host_theta_bar(), h_z_s_, nz_}; }

    ReferenceState() = default;
    explicit ReferenceState(const Grid& grid);

    // Initialize from analytical 1D profiles theta(z) and qv(z) given surface pressure p_sfc [Pa]
    void init_from_profile(const Grid& grid,
                           const std::function<double(double)>& theta_profile,
                           const std::function<double(double)>& qv_profile,
                           double p_sfc = phys::p0);

    // Constant Brunt-Vaisala frequency N [s^-1] (Schär mountain / gravity wave tests)
    void init_constant_N(const Grid& grid, double theta0 = 300.0, double N = 0.01,
                         double p_sfc = phys::p0);

    // Neutral isentropic atmosphere (Straka cold bubble / dry thermal tests)
    void init_isentropic(const Grid& grid, double theta0 = 300.0, double p_sfc = phys::p0);
};

}  // namespace echo
