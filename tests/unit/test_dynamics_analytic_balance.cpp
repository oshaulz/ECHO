#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/ffsl/ffsl_hazards.hpp"

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_law(bool ok, const std::string& label, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::cout << "  [PASS] " << label;
        if (!detail.empty()) std::cout << " (" << detail << ")";
        std::cout << "\n";
    } else {
        ++g_fail;
        std::cerr << "  [FAIL] " << label;
        if (!detail.empty()) std::cerr << " (" << detail << ")";
        std::cerr << "\n";
    }
}

std::string fmt_sci(double v) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << v;
    return oss.str();
}

std::string fmt_fix(double v, int prec = 4) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

// ============================================================================
// 1. Resting Hydrostatic Atmosphere Over Steep SLEVE Mountain (P12-DYN1)
// ============================================================================
void test_resting_hydrostatic_over_sleve_mountain() {
    std::cout << "[Dyn 1] Resting Hydrostatic Atmosphere Over Steep SLEVE Mountain (RK3-HEVI)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 16; gcfg.ny = 6; gcfg.nz = 16; gcfg.n_ens = 1; gcfg.ng = 3;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
    gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Periodic;
    echo::Grid grid(gcfg);

    echo::HostView2D<echo::Real> h_topo("dyn.h_topo", gcfg.ny_tot(), gcfg.nx_tot());
    const double xc = 0.5 * static_cast<double>(gcfg.nx) * gcfg.dx;
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            const double x = (static_cast<double>(i - gcfg.ng) + 0.5) * gcfg.dx;
            const double r = (x - xc) / 6000.0;
            h_topo(j, i) = static_cast<echo::Real>(1200.0 * std::exp(-r * r));
        }
    }
    grid.set_terrain(h_topo);

    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 300.0, 0.01);
    echo::State state(gcfg);

    echo::ModelConfig mcfg;
    mcfg.enable_microphysics = false;
    mcfg.enable_surface = false;
    mcfg.enable_radiation = false;
    mcfg.enable_pbl_tke = false;
    mcfg.enable_turbulence = false;
    mcfg.n_acoustic = 6;

    echo::Dycore dycore(grid, ref, mcfg);
    dycore.advance(state, 5, 4.0);

    auto h_w   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.w);
    auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.u);
    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);

    double max_w = 0.0, max_u = 0.0, max_thp = 0.0;
    bool all_finite = true;
    for (int k = 0; k < gcfg.nz; ++k) {
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                const double wv = static_cast<double>(h_w(0, k, j, i));
                const double uv = static_cast<double>(h_u(0, k, j, i));
                const double tv = static_cast<double>(h_thp(0, k, j, i));
                if (!std::isfinite(wv) || !std::isfinite(uv) || !std::isfinite(tv)) all_finite = false;
                max_w   = std::max(max_w, std::abs(wv));
                max_u   = std::max(max_u, std::abs(uv));
                max_thp = std::max(max_thp, std::abs(tv));
            }
        }
    }
    check_law(all_finite && max_w < 0.05 && max_u < 0.15 && max_thp < 0.05,
              "Resting hydrostatic atmosphere stays balanced over 1200 m SLEVE mountain",
              "max|w|=" + fmt_sci(max_w) + ", max|u|=" + fmt_sci(max_u) + ", max|thp|=" + fmt_sci(max_thp));
}

// ============================================================================
// 2. Curved-LCC Geodesic Curvature Acceleration (P2-DYN1)
// ============================================================================
void test_curved_lcc_geodesic_curvature() {
    std::cout << "[Dyn 2] Curved-LCC Conformal Geodesic Curvature Acceleration (P2-DYN1)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 8; gcfg.n_ens = 1; gcfg.ng = 3;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 8000.0;
    gcfg.bc_x = echo::BoundaryType::Periodic; gcfg.bc_y = echo::BoundaryType::Open;
    gcfg.enable_map_factors = true;
    echo::Grid grid(gcfg);

    // Linear conformal map-scale factor m(y) = 1.0 + dm_dy * (y - yc)
    const double dm_dy = 2.0e-7;  // [m^-1], realistic LCC curvature (~2% over 100 km)
    const double yc = 0.5 * static_cast<double>(gcfg.ny) * gcfg.dy;
    auto h_msf = Kokkos::create_mirror_view(grid.msf);
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        const double y = (static_cast<double>(j - gcfg.ng) + 0.5) * gcfg.dy;
        const echo::Real mv = static_cast<echo::Real>(1.0 + dm_dy * (y - yc));
        for (int i = 0; i < gcfg.nx_tot(); ++i) h_msf(j, i) = mv;
    }
    Kokkos::deep_copy(grid.msf, h_msf);
    Kokkos::deep_copy(grid.coriolis, echo::Real(0.0));

    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 300.0, 0.01);
    echo::State state(gcfg);

    // Uniform zonal jet U0 = 40 m/s, v = 0 -> analytic geodesic acceleration dv/dt = -U0^2 * (dm/dy)
    const double U0 = 40.0;
    Kokkos::deep_copy(state.u, static_cast<echo::Real>(U0));
    Kokkos::deep_copy(state.v, echo::Real(0.0));

    echo::ModelConfig mcfg;
    mcfg.dycore = echo::DycoreType::FFSL;
    mcfg.enable_microphysics = false;
    mcfg.enable_surface = false;
    mcfg.enable_radiation = false;
    mcfg.enable_pbl_tke = false;
    mcfg.enable_turbulence = false;
    mcfg.dt = 2.0;

    const double dt = 2.0;
    echo::ffsl::Ffsl3DDycore dycore(grid, ref, mcfg);
    dycore.step(state, dt);

    auto h_v = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.v);
    const int jc = gcfg.ng + gcfg.ny / 2;
    const int ic = gcfg.ng + gcfg.nx / 2;
    const int kc = gcfg.nz / 2;
    const double dv_dt_num = static_cast<double>(h_v(0, kc, jc, ic)) / dt;
    const double dv_dt_ana = -U0 * U0 * dm_dy;  // -1600 * 2e-7 = -3.2e-4 m/s^2
    const double rel_err = std::abs(dv_dt_num - dv_dt_ana) / std::abs(dv_dt_ana);

    check_law(rel_err < 0.10,
              "Curved-LCC metric dv/dt matches analytic -U0^2 * (dm/dy)",
              "num=" + fmt_sci(dv_dt_num) + ", ana=" + fmt_sci(dv_dt_ana) + ", rel=" + fmt_fix(rel_err, 3));
}

// ============================================================================
// 3. Lagrangian Hail Tracker dt-Stride Invariance (P11-HAZ1)
// ============================================================================
void test_hail_tracker_dt_stride_invariance() {
    std::cout << "[Dyn 3] Lagrangian Hail Tracker dt-Stride Invariance (P11-HAZ1)\n";
    echo::GridConfig gcfg;
    gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 16; gcfg.n_ens = 1; gcfg.ng = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 300.0, 0.01);
    echo::State state(gcfg);

    // Steady supercooled updraft column
    auto h_w   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.w);
    auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.u);
    auto h_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qc);
    auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
    auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();
    auto h_z   = grid.host_z_s();

    for (int k = 0; k < gcfg.nz; ++k) {
        const double zk = static_cast<double>(h_z(k, gcfg.ng, gcfg.ng));
        const double T_k = std::max(220.0, 290.0 - 0.007 * zk);
        const echo::Real thp_k = static_cast<echo::Real>(T_k / static_cast<double>(h_pib(k, gcfg.ng, gcfg.ng)) - static_cast<double>(h_thb(k, gcfg.ng, gcfg.ng)));
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                h_thp(0, k, j, i) = thp_k;
                h_u(0, k, j, i)   = echo::Real(12.0);
                h_w(0, k, j, i)   = (zk > 1500.0 && zk < 9000.0) ? echo::Real(14.0) : echo::Real(2.0);
                h_qc(0, k, j, i)  = (T_k < 273.15 && T_k > 235.0) ? echo::StorageReal(0.0020f) : echo::StorageReal(0.0f);
                h_qv(0, k, j, i)  = echo::Real(0.005);
            }
        }
    }
    Kokkos::deep_copy(state.w, h_w);
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.theta_p, h_thp);

    echo::ffsl::HailTrackerConfig hcfg;
    hcfg.embryos_per_cell = 1;
    hcfg.max_sub_dt_s = 5.0;

    echo::ffsl::FfslHailTracker t_fine(hcfg);
    echo::ffsl::FfslHailTracker t_stride(hcfg);
    echo::ffsl::SparseHazardCanvas500m c_fine(gcfg.nx, gcfg.ny, gcfg.dx, gcfg.dy);
    echo::ffsl::SparseHazardCanvas500m c_stride(gcfg.nx, gcfg.ny, gcfg.dx, gcfg.dy);

    t_fine.seed_embryos(grid, ref, state, 0);
    t_stride.seed_embryos(grid, ref, state, 0);

    // Advance 6 x 5s vs 1 x 30s (both total 30 s)
    for (int s = 0; s < 6; ++s) {
        t_fine.step(grid, ref, state, 5.0, c_fine, 0);
    }
    t_stride.step(grid, ref, state, 30.0, c_stride, 0);

    const double d_fine   = t_fine.max_aloft_diam_mm();
    const double d_stride = t_stride.max_aloft_diam_mm();
    const double d_rel = std::abs(d_fine - d_stride) / std::max(1.0e-6, d_fine);
    const size_t n_fine = t_fine.active_count();
    const size_t n_stride = t_stride.active_count();

    check_law(n_fine > 0 && n_fine == n_stride && d_rel < 1.0e-3,
              "FfslHailTracker 6x5s vs 1x30s strided step produces identical hail growth",
              "d_fine=" + fmt_fix(d_fine, 3) + " mm, d_stride=" + fmt_fix(d_stride, 3) +
                  " mm, rel=" + fmt_sci(d_rel));
}

// ============================================================================
// 4. v5.4.2 FFSL3D Spectral-Nudging Exner Coupling & EOS Mass Conservation
// ============================================================================
void test_v542_ffsl3d_spectral_nudging_mass_conservation() {
    std::cout << "[Dyn 4] v5.4.2 FFSL3D Spectral-Nudging Diabatic Exner Coupling & Mass Conservation\n";
    echo::GridConfig gcfg;
    gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 32; gcfg.n_ens = 1; gcfg.ng = 3;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 32000.0;
    gcfg.bc_x = echo::BoundaryType::Periodic;
    gcfg.bc_y = echo::BoundaryType::Periodic;
    gcfg.enable_coriolis = false;
    gcfg.enable_map_factors = false;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    echo::State state(gcfg);
    // Initialize dry atmosphere with a -2.0 K aloft cold anomaly (z > 1500 m) in hydrostatic balance,
    // and activate spectral nudging toward 0 K LBC target (strictly dry -> tests || enable_spectral_nudging).
    auto h_zs   = grid.host_z_s();
    auto h_dzs  = grid.host_dz_s();
    auto h_thb  = ref.host_theta_bar();
    auto h_pib  = ref.host_pi_bar();
    auto h_thp  = Kokkos::create_mirror_view(state.theta_p);
    auto h_pip  = Kokkos::create_mirror_view(state.pi_p);
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            for (int k = 0; k < gcfg.nz; ++k) {
                const double z = static_cast<double>(h_zs(k, j, i));
                double ramp = 0.0;
                if (z > 1500.0) {
                    const double f = std::min(1.0, (z - 1500.0) / 2000.0);
                    const double s = std::sin(0.5 * echo::phys::pi_num * f);
                    ramp = s * s;
                }
                h_thp(0, k, j, i) = static_cast<echo::Real>(-2.0 * ramp);
                h_pip(0, k, j, i) = echo::Real(0.0);
            }
            // Top-down hydrostatic balance for initial state
            for (int k = gcfg.nz - 2; k >= 0; --k) {
                const double dzm  = static_cast<double>(h_zs(k + 1, j, i) - h_zs(k, j, i));
                const double thm  = 0.5 * static_cast<double>(h_thb(k, j, i) + h_thb(k + 1, j, i));
                const double thpm = 0.5 * static_cast<double>(h_thp(0, k, j, i) + h_thp(0, k + 1, j, i));
                const double dpi  = (echo::phys::g / (echo::phys::cp * thm)) * (thpm / thm) * dzm;
                h_pip(0, k, j, i) = static_cast<echo::Real>(static_cast<double>(h_pip(0, k + 1, j, i)) - dpi);
            }
        }
    }
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.pi_p, h_pip);

    // Zero LBC targets (so spectral nudging warms the -2 K aloft cold anomaly back toward 0 K!)
    state.lbc.active = true;
    auto set_lbc_const = [](echo::CompactLBCField& f, echo::Real val) {
        f.use_const = true;
        f.const_val = val;
    };
    set_lbc_const(state.lbc.u_tgt,       echo::Real(0.0));
    set_lbc_const(state.lbc.v_tgt,       echo::Real(0.0));
    set_lbc_const(state.lbc.w_tgt,       echo::Real(0.0));
    set_lbc_const(state.lbc.theta_p_tgt, echo::Real(0.0));
    set_lbc_const(state.lbc.pi_p_tgt,    echo::Real(0.0));
    set_lbc_const(state.lbc.qv_tgt,      echo::Real(0.0));

    auto eval_eos_mass_and_psfc = [&](double& mass_out, double& psfc_hpa_out, double& thp_mid_out) {
        auto m_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
        auto m_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
        double msum = 0.0, p0sum = 0.0, tmsum = 0.0;
        const int km = gcfg.nz / 2;
        int n_col = 0;
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                for (int k = 0; k < gcfg.nz; ++k) {
                    const double pi = std::max(0.05, static_cast<double>(h_pib(k, j, i) + m_pip(0, k, j, i)));
                    const double th = static_cast<double>(h_thb(k, j, i) + m_thp(0, k, j, i));
                    const double p  = echo::phys::p0 * std::pow(pi, echo::phys::cp / echo::phys::Rd);
                    const double T  = th * pi;
                    const double rho = p / (echo::phys::Rd * T);
                    msum += rho * static_cast<double>(h_dzs(k, j, i));
                }
                const double pi0 = std::max(0.05, static_cast<double>(h_pib(0, j, i) + m_pip(0, 0, j, i)));
                p0sum += echo::phys::p0 * std::pow(pi0, echo::phys::cp / echo::phys::Rd) / 100.0;
                tmsum += static_cast<double>(m_thp(0, km, j, i));
                ++n_col;
            }
        }
        mass_out     = msum / static_cast<double>(n_col);
        psfc_hpa_out = p0sum / static_cast<double>(n_col);
        thp_mid_out  = tmsum / static_cast<double>(n_col);
    };

    double mass0 = 0.0, ps0 = 0.0, thm0 = 0.0;
    eval_eos_mass_and_psfc(mass0, ps0, thm0);

    echo::ModelConfig mcfg;
    mcfg.dt                          = 60.0;
    mcfg.enable_microphysics         = false;
    mcfg.enable_surface              = false;
    mcfg.enable_radiation            = false;
    mcfg.enable_pbl_tke              = false;
    mcfg.enable_turbulence           = false;
    mcfg.enable_spectral_nudging     = true;
    mcfg.spectral_nudge_tau          = 1800.0;
    mcfg.spectral_nudge_wavelength_m = 40000.0;

    echo::FfslSettings gcfg_dyn;
    gcfg_dyn.n_fast_modes = std::min(gcfg.nz, 12);
    echo::ffsl::Ffsl3DDycore dycore(grid, ref, mcfg, gcfg_dyn);
    dycore.import_from_state(state);
    for (int s = 0; s < 30; ++s) {
        dycore.step(state, 60.0);
    }

    double mass1 = 0.0, ps1 = 0.0, thm1 = 0.0;
    eval_eos_mass_and_psfc(mass1, ps1, thm1);
    const double dm_pct  = 100.0 * (mass1 - mass0) / std::max(1.0, mass0);
    const double dp0_hpa = ps1 - ps0;
    const double dth_mid = thm1 - thm0;

    // Without Exner coupling, +1.2 K nudged warming destroys >0.25% EOS mass & drops Psfc by ~-2.8 hPa!
    // With v5.4.2 spectral-nudging Exner coupling, mass drift is < 0.03% and |dp0| < 0.35 hPa.
    check_law(dth_mid > 0.8 && std::abs(dm_pct) < 0.03 && std::abs(dp0_hpa) < 0.35,
              "v5.4.2 dry FFSL3D spectral nudging couples into dphi_diab_ with negligible mass/pressure drift",
              "dth_mid=" + fmt_fix(dth_mid, 3) + " K, dm=" + fmt_fix(dm_pct, 4) +
                  "%, dp0=" + fmt_fix(dp0_hpa, 3) + " hPa");
}

// ============================================================================
// 5. v5.4.3 Exact Nonlinear Hydrostatic Buoyancy (Formulation B / V2):
//    0-Drift on +20 K & -15 K Airmasses + Unconditional Stability at alpha=0.50/0.55
// ============================================================================
void test_v543_exact_nonlinear_hydrostatic_pgf_and_stability() {
    std::cout << "[Dyn 5] v5.4.3 Exact Nonlinear Hydrostatic Buoyancy (+20K/-15K 0-Drift & alpha=0.50/0.55 Stability)\n";

    auto run_case = [](double dth_k, double alpha_si, int n_steps, bool use_davies, double w_seed,
                       double& rebal_dp500_hpa, double& dp_sfc_hpa, double& max_w, bool& all_finite) {
        echo::GridConfig gcfg;
        gcfg.nx = 10; gcfg.ny = 10; gcfg.nz = 60; gcfg.n_ens = 1; gcfg.ng = 3;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 32000.0;
        gcfg.dz_stretch = 2.2;
        gcfg.bc_x = use_davies ? echo::BoundaryType::Davies : echo::BoundaryType::Periodic;
        gcfg.bc_y = use_davies ? echo::BoundaryType::Davies : echo::BoundaryType::Periodic;

        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        auto ref_theta = [](double z) {
            constexpr double z_tr  = 11000.0;
            constexpr double th0   = 280.0;
            constexpr double th_tr = 325.0;
            if (z <= z_tr) return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.15);
            return th_tr * std::exp((echo::phys::g / (echo::phys::cp * 216.0)) * (z - z_tr));
        };
        auto ref_qv = [](double z) { return 0.004 * std::exp(-z / 2200.0); };
        ref.init_from_profile(grid, ref_theta, ref_qv, 101325.0);

        echo::ModelConfig mcfg;
        mcfg.dt = 60.0;
        mcfg.rayleigh_depth = 6000.0;
        mcfg.rayleigh_tau   = 300.0;
        mcfg.davies_width   = 4;
        mcfg.davies_tau     = 180.0;
        mcfg.enable_turbulence   = false;
        mcfg.enable_microphysics = false;
        mcfg.enable_p3_ice       = false;

        echo::FfslSettings gs;
        gs.alpha_si = alpha_si;
        gs.cheb_outer_iters = 8;
        gs.n_fast_modes = 10;

        echo::State state(gcfg);
        state.init_moisture_from_ref(ref);

        const int nz = gcfg.nz;
        const int ng = gcfg.ng;
        const int ny_t = gcfg.ny_tot();
        const int nx_t = gcfg.nx_tot();
        auto h_zs  = grid.host_z_s();
        auto h_zw  = grid.host_z_w();
        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        auto h_qvb = ref.host_qv_bar();

        std::vector<double> thp_1d(static_cast<size_t>(nz), 0.0);
        std::vector<double> pip_1d(static_cast<size_t>(nz), 0.0);
        const double pi_sfc_target = std::pow(101325.0 / echo::phys::p0, echo::phys::Rd_cp);
        int k500 = 0;
        double best_p500_diff = 1.0e9;

        for (int k = 0; k < nz; ++k) {
            const double z = static_cast<double>(h_zs(k, ng, ng));
            double w_taper = 1.0;
            if (z > 12000.0) {
                const double t = std::min(1.0, (z - 12000.0) / 6000.0);
                w_taper = 0.5 * (1.0 + std::cos(echo::phys::pi_num * t));
            }
            thp_1d[static_cast<size_t>(k)] = dth_k * w_taper;
        }
        {
            const double thv0 = (static_cast<double>(h_thb(0, ng, ng)) + thp_1d[0]) *
                                (1.0 + echo::phys::rv_rd_m1 * static_cast<double>(h_qvb(0, ng, ng)));
            const double dz0 = static_cast<double>(h_zs(0, ng, ng) - h_zw(0, ng, ng));
            double pi_prev = pi_sfc_target - (echo::phys::g / (echo::phys::cp * thv0)) * dz0;
            pip_1d[0] = pi_prev - static_cast<double>(h_pib(0, ng, ng));
            for (int k = 1; k < nz; ++k) {
                const double dzm = static_cast<double>(h_zs(k, ng, ng) - h_zs(k - 1, ng, ng));
                const double thv_lo = (static_cast<double>(h_thb(k - 1, ng, ng)) + thp_1d[static_cast<size_t>(k - 1)]) *
                                      (1.0 + echo::phys::rv_rd_m1 * static_cast<double>(h_qvb(k - 1, ng, ng)));
                const double thv_hi = (static_cast<double>(h_thb(k, ng, ng)) + thp_1d[static_cast<size_t>(k)]) *
                                      (1.0 + echo::phys::rv_rd_m1 * static_cast<double>(h_qvb(k, ng, ng)));
                const double pi_k = pi_prev - (echo::phys::g / (echo::phys::cp * 0.5 * (thv_lo + thv_hi))) * dzm;
                pip_1d[static_cast<size_t>(k)] = pi_k - static_cast<double>(h_pib(k, ng, ng));
                pi_prev = pi_k;
                const double p_hpa = 0.01 * echo::phys::p0 * std::pow(std::max(0.05, pi_k), echo::phys::cp / echo::phys::Rd);
                if (std::abs(p_hpa - 500.0) < best_p500_diff) {
                    best_p500_diff = std::abs(p_hpa - 500.0);
                    k500 = k;
                }
            }
        }

        auto h_thp = Kokkos::create_mirror_view(state.theta_p);
        auto h_pip = Kokkos::create_mirror_view(state.pi_p);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_t; ++j) {
                for (int i = 0; i < nx_t; ++i) {
                    h_thp(0, k, j, i) = static_cast<echo::Real>(thp_1d[static_cast<size_t>(k)]);
                    h_pip(0, k, j, i) = static_cast<echo::Real>(pip_1d[static_cast<size_t>(k)]);
                }
            }
        }
        Kokkos::deep_copy(state.theta_p, h_thp);
        Kokkos::deep_copy(state.pi_p, h_pip);

        if (use_davies) {
            state.lbc.active = true;
            state.lbc.u_tgt.set_constant(echo::Real(0.0));
            state.lbc.v_tgt.set_constant(echo::Real(0.0));
            state.lbc.w_tgt.set_constant(echo::Real(0.0));
            echo::View3D<echo::Real> thp_t("dyn5.thp", nz, ny_t, nx_t);
            echo::View3D<echo::Real> pip_t("dyn5.pip", nz, ny_t, nx_t);
            echo::View3D<echo::Real> qv_t("dyn5.qv", nz, ny_t, nx_t);
            auto ht = Kokkos::create_mirror_view(thp_t);
            auto hp = Kokkos::create_mirror_view(pip_t);
            auto hq = Kokkos::create_mirror_view(qv_t);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny_t; ++j) {
                    for (int i = 0; i < nx_t; ++i) {
                        ht(k, j, i) = static_cast<echo::Real>(thp_1d[static_cast<size_t>(k)]);
                        hp(k, j, i) = static_cast<echo::Real>(pip_1d[static_cast<size_t>(k)]);
                        hq(k, j, i) = h_qvb(k, j, i);
                    }
                }
            }
            Kokkos::deep_copy(thp_t, ht);
            Kokkos::deep_copy(pip_t, hp);
            Kokkos::deep_copy(qv_t, hq);
            state.lbc.theta_p_tgt.copy_from("dyn5.thp", thp_t);
            state.lbc.pi_p_tgt.copy_from("dyn5.pip", pip_t);
            state.lbc.qv_tgt.copy_from("dyn5.qv", qv_t);
        }

        const int gjc = ng + gcfg.ny / 2;
        const int gic = ng + gcfg.nx / 2;
        auto eval_psfc_hpa = [&]() {
            auto mp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
            auto mt = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
            const double thv0 = (static_cast<double>(h_thb(0, gjc, gic)) + static_cast<double>(mt(0, 0, gjc, gic))) *
                                (1.0 + echo::phys::rv_rd_m1 * static_cast<double>(h_qvb(0, gjc, gic)));
            const double pi0  = static_cast<double>(h_pib(0, gjc, gic)) + static_cast<double>(mp(0, 0, gjc, gic));
            const double dz0  = static_cast<double>(h_zs(0, gjc, gic) - h_zw(0, gjc, gic));
            const double pi_s = pi0 + (echo::phys::g / (echo::phys::cp * std::max(100.0, thv0))) * dz0;
            return 0.01 * echo::phys::p0 * std::pow(std::max(0.05, pi_s), echo::phys::cp / echo::phys::Rd);
        };
        auto eval_p500_hpa = [&]() {
            auto mp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.pi_p);
            const double pi_k = static_cast<double>(h_pib(k500, gjc, gic)) + static_cast<double>(mp(0, k500, gjc, gic));
            return 0.01 * echo::phys::p0 * std::pow(std::max(0.05, pi_k), echo::phys::cp / echo::phys::Rd);
        };

        const double psfc_0 = eval_psfc_hpa();
        const double p500_0 = eval_p500_hpa();
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, state, false, /*anchor_surface=*/true);
        rebal_dp500_hpa = eval_p500_hpa() - p500_0;

        if (w_seed != 0.0) {
            auto h_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.w);
            for (int k = 1; k < nz; ++k) {
                const double sgn = ((k & 1) == 0) ? 1.0 : -1.0;
                for (int j = 0; j < gcfg.ny; ++j)
                    for (int i = 0; i < gcfg.nx; ++i)
                        h_w(0, k, ng + j, ng + i) = static_cast<echo::Real>(w_seed * sgn);
            }
            Kokkos::deep_copy(state.w, h_w);
        }

        echo::ffsl::Ffsl3DDycore dycore(grid, ref, mcfg, gs);
        dycore.reset_mass_baselines(state);
        all_finite = true;
        max_w = 0.0;
        for (int s = 0; s < n_steps; ++s) {
            dycore.step(state, mcfg.dt);
            auto h_w = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.w);
            for (int k = 0; k <= nz; ++k) {
                for (int j = ng; j < ng + gcfg.ny; ++j) {
                    for (int i = ng; i < ng + gcfg.nx; ++i) {
                        const double wv = static_cast<double>(h_w(0, k, j, i));
                        if (!std::isfinite(wv)) { all_finite = false; return; }
                        max_w = std::max(max_w, std::abs(wv));
                    }
                }
            }
        }
        dp_sfc_hpa = eval_psfc_hpa() - psfc_0;
    };

    double r500 = 0.0, dp = 0.0, mw = 0.0;
    bool fin = true;

    // (5a) +20 K warm airmass over 3 hours (180 x 60 s): old linearized PGF plunged -3.255 hPa!
    run_case(+20.0, 0.55, 180, true, 0.0, r500, dp, mw, fin);
    check_law(fin && std::abs(r500) < 0.05 && std::abs(dp) < 0.05 && mw < 0.05,
              "v5.4.3 exact nonlinear vertical PGF: +20 K warm airmass has < 0.05 hPa 3h drift",
              "rebal_dP500=" + fmt_fix(r500, 4) + " hPa, dPsfc_3h=" + fmt_fix(dp, 4) +
                  " hPa, max|w|=" + fmt_sci(mw));

    // (5b) -15 K cold airmass over 3 hours (180 x 60 s): old linearized PGF plunged ~-2.0 hPa!
    run_case(-15.0, 0.55, 180, true, 0.0, r500, dp, mw, fin);
    check_law(fin && std::abs(r500) < 0.05 && std::abs(dp) < 0.05 && mw < 0.05,
              "v5.4.3 exact nonlinear vertical PGF: -15 K cold airmass has < 0.05 hPa 3h drift",
              "rebal_dP500=" + fmt_fix(r500, 4) + " hPa, dPsfc_3h=" + fmt_fix(dp, 4) +
                  " hPa, max|w|=" + fmt_sci(mw));

    // (5c) Unconditional acoustic stability at alpha=0.50 (+15 K, 2dz w_seed=1e-3): Formulation A blew up 9,660x!
    run_case(+15.0, 0.50, 60, false, 1.0e-3, r500, dp, mw, fin);
    check_law(fin && std::abs(dp) < 0.05 && mw < 0.05,
              "v5.4.3 Formulation B unconditionally stable at alpha_si=0.50, +15 K (w_seed=1e-3)",
              "dPsfc=" + fmt_fix(dp, 4) + " hPa, max|w|=" + fmt_sci(mw));

    // (5d) Unconditional acoustic stability at alpha=0.55 (+45 K, 2dz w_seed=1e-3): Formulation A blew up 3,170x!
    run_case(+45.0, 0.55, 60, false, 1.0e-3, r500, dp, mw, fin);
    check_law(fin && std::abs(dp) < 0.05 && mw < 0.05,
              "v5.4.3 Formulation B unconditionally stable at alpha_si=0.55, +45 K (w_seed=1e-3)",
              "dPsfc=" + fmt_fix(dp, 4) + " hPa, max|w|=" + fmt_sci(mw));
}

}  // namespace

int main(int argc, char** argv) {
    Kokkos::initialize(argc, argv);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::cout << "=== ECHO Layer-2 Dynamics & Hazard Analytic Balance Laws ===\n";
        test_resting_hydrostatic_over_sleve_mountain();
        test_curved_lcc_geodesic_curvature();
        test_hail_tracker_dt_stride_invariance();
        test_v542_ffsl3d_spectral_nudging_mass_conservation();
        test_v543_exact_nonlinear_hydrostatic_pgf_and_stability();
    }
    const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "=== Summary: " << g_pass << " PASS, " << g_fail << " FAIL ("
              << fmt_fix(elapsed_s, 3) << " s) ===\n";
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
