#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_3d.hpp"
#include "dynamics/gale/gale_helmholtz_3d.hpp"
#include "dynamics/gale/gale_qdeim.hpp"
#include "dynamics/gale/gale_tucker.hpp"
#include "dynamics/gale/gale_types.hpp"
#include "ensemble/diagnostics.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/surface/surface_layer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace echo;
using namespace echo::gale;

// =============================================================================
// Gate 1A: 3-Slab Lossless Integer-Shift Tucker + Pinned-Constant Q-DEIM
// =============================================================================
bool run_gate_1a() {
    std::cout << "\n=== Gate 1A: 3-Slab Lossless Integer-Shift Tucker & Pinned-Constant Q-DEIM ===\n";

    constexpr int nx = 48;
    constexpr int ny = 48;
    constexpr int nz = 60;
    constexpr double dx = 2000.0;

    int k_start[N_SLABS], k_len[N_SLABS];
    compute_slab_bounds(nz, k_start, k_len);

    // Build synthetic 3D 48x48x60 atmospheric field with:
    //   - Slab 0 (16 levels): Curved 42 deg outflow boundary (-6 K cold pool + bore)
    //     + Group B hydrometeor band strictly zero on dry levels (l=0..3, 12..15)
    //   - Slab 1 (24 levels): Veered 115 deg mid-tropospheric jet front (triggers x<->y swap!)
    //   - Slab 2 (20 levels): Calm smooth stratospheric wave (Group B completely dry -> unallocated!)
    const double ang0 = 42.0 * phys::pi_num / 180.0;
    const double c0 = std::cos(ang0), s0 = std::sin(ang0);
    const double ang1 = 115.0 * phys::pi_num / 180.0;
    const double c1 = std::cos(ang1), s1 = std::sin(ang1);

    auto eval_outflow_2d = [&](int gi, int gj) {
        const double x = (static_cast<double>(gi) - 23.5) * dx;
        const double y = (static_cast<double>(gj) - 23.5) * dx;
        const double s_along = x * c0 + y * s0;
        const double s_cross = -x * s0 + y * c0;
        // Slight realistic front curvature (~1.5 km bow across 32 km tile) + gust bore
        const double curve = 1200.0 * (s_along / 18000.0) * (s_along / 18000.0);
        const double d = s_cross - curve;
        const double cold_pool = -6.0 * 0.5 * (1.0 - std::tanh(d / 2600.0));
        const double bore      =  1.4 * std::exp(-(d / 3200.0) * (d / 3200.0));
        return cold_pool + bore;
    };

    // 1. Standalone 2D lossless integer-shear round-trip + 1%-Frob rank reduction check on central tile [16..31]^2
    const auto rmet = analyze_2d_integer_shear_rank([&](int ir, int jr) {
        const int gi = std::max(0, std::min(nx - 1, 16 + ir));
        const int gj = std::max(0, std::min(ny - 1, 16 + jr));
        return eval_outflow_2d(gi, gj);
    });

    // 2. Full 3-slab, 2-group (7 FP32 + 8 BF16) compression + conservation + positivity audit
    TuckerCompressOptions opts;
    opts.eps_frob       = 1.0e-2;
    opts.force_compress = true;

    double max_cons_err_a = 0.0;
    double max_cons_err_b = 0.0;
    double max_dry_leak   = 0.0;
    double min_cloudy_val = std::numeric_limits<double>::max();
    bool   slab2_b_unalloc = false;

    const std::vector<uint8_t> nn_a = {0u, 0u, 0u, 0u, 0u, 1u, 1u};
    const std::vector<uint8_t> nn_b(N_GROUP_B, 1u);

    QDeimOperator qdeim_slab0;
    size_t tot_raw_b = 0, tot_cmp_b = 0;
    int slab_rpar[N_SLABS] = {}, slab_rperp[N_SLABS] = {};
    double slab_tau[N_SLABS] = {};
    bool slab_swap[N_SLABS] = {};

    for (int s = 0; s < N_SLABS; ++s) {
        const int nl = k_len[s];
        auto read_a = [&](int v, int ir, int jr, int l) -> double {
            const int gi = std::max(0, std::min(nx - 1, 16 + ir));
            const int gj = std::max(0, std::min(ny - 1, 16 + jr));
            const double lf = static_cast<double>(l) / static_cast<double>(std::max(1, nl - 1));
            if (s == 0) {
                const double f = eval_outflow_2d(gi, gj);
                const double z_env = std::exp(-1.2 * lf);
                if (v == 0) return 0.02 * f * z_env;                       // rho'
                if (v == 1) return (8.0 + 1.5 * f) * (0.6 + 0.4 * lf);     // rho*u
                if (v == 2) return (4.0 - 1.1 * f) * (0.6 + 0.4 * lf);     // rho*v
                if (v == 3) return 0.4 * f * std::sin(phys::pi_num * lf);  // rho*w
                if (v == 4) return f * z_env;                              // rho*theta'
                if (v == 5) return std::max(0.0, 0.012 + 0.0008 * f) * std::exp(-0.8 * lf);  // rho*qv >= 0
                return std::max(0.01, 0.25 + 0.08 * std::abs(f)) * z_env;  // rho*tke >= 0
            } else if (s == 1) {
                const double x = (static_cast<double>(gi) - 23.5) * dx;
                const double y = (static_cast<double>(gj) - 23.5) * dx;
                const double d = -x * s1 + y * c1;
                const double jet = std::tanh(d / 4500.0) * (1.0 + 0.3 * std::sin(phys::pi_num * lf));
                if (v == 5) return std::max(0.0, 0.004 * (1.0 - 0.5 * lf) * (1.0 + 0.25 * jet));
                if (v == 6) return 0.05 + 0.02 * jet * jet;
                return (1.0 + 0.2 * v) * jet;
            } else {
                const double x = (static_cast<double>(gi) - 23.5) * dx;
                const double y = (static_cast<double>(gj) - 23.5) * dx;
                const double wv = std::sin(2.0 * phys::pi_num * x / 96000.0) *
                                  std::cos(2.0 * phys::pi_num * y / 96000.0) * std::cos(phys::pi_num * lf);
                if (v == 5) return 0.00005 * (1.0 + 0.05 * wv);
                if (v == 6) return 0.01;
                return 0.2 * (1.0 + 0.1 * v) * wv;
            }
        };

        auto read_b = [&](int v, int ir, int jr, int l) -> double {
            if (s == 2) return 0.0;  // Stratospheric slab strictly dry -> Group B unallocated!
            if (s == 0 && (l < 4 || l >= 12)) return 0.0;  // Strictly dry levels inside Slab 0!
            if (s == 1 && (l < 6 || l >= 14)) return 0.0;  // Strictly dry levels inside Slab 1!
            const int gi = std::max(0, std::min(nx - 1, 16 + ir));
            const int gj = std::max(0, std::min(ny - 1, 16 + jr));
            const double x = (static_cast<double>(gi) - 23.5) * dx;
            const double y = (static_cast<double>(gj) - 23.5) * dx;
            const double d = (s == 0) ? (-x * s0 + y * c0) : (-x * s1 + y * c1);
            // Sharp compactly-supported cloud band (goes cleanly to 0 outside front -> triggers Zhang-Shu!)
            const double band = std::max(0.0, 1.0 - (d / 5500.0) * (d / 5500.0));
            const double amp  = (v % 2 == 0) ? 2.5e-3 : 1.0e5;
            return amp * band * band;
        };

        // Compute structure tensor from physical square of Group A
        std::vector<double> phys_a(static_cast<size_t>(N_GROUP_A) * nl * 256u, 0.0);
        for (int v = 0; v < N_GROUP_A; ++v)
            for (int l = 0; l < nl; ++l)
                for (int j = 0; j < TILE_N; ++j)
                    for (int i = 0; i < TILE_N; ++i)
                        phys_a[(static_cast<size_t>(v) * nl + l) * 256u + j * TILE_N + i] = read_a(v, i, j, l);

        const ShearGeometry sg = compute_slab_structure_tensor(phys_a.data(), N_GROUP_A, nl);
        slab_tau[s]  = sg.tau;
        slab_swap[s] = sg.swap_xy;

        TuckerGroupData grp_a, grp_b;
        compress_tucker_group(grp_a, N_GROUP_A, nl, false, nn_a, sg, read_a, opts, false);
        compress_tucker_group(grp_b, N_GROUP_B, nl, true,  nn_b, sg, read_b, opts, false);

        slab_rpar[s]  = grp_a.r_par;
        slab_rperp[s] = grp_a.r_perp;
        if (s == 2) slab2_b_unalloc = (!grp_b.allocated && grp_b.compressed_bytes() == 0u);

        tot_raw_b += grp_a.raw_bytes_equivalent() + grp_b.raw_bytes_equivalent();
        tot_cmp_b += grp_a.compressed_bytes() + grp_b.compressed_bytes();

        std::vector<double> rec_a, rec_b;
        reconstruct_tucker_group(grp_a, sg, rec_a);
        reconstruct_tucker_group(grp_b, sg, rec_b);

        // Verify < 1e-14 per-level physical-square conservation on Group A
        for (int v = 0; v < N_GROUP_A; ++v) {
            for (int l = 0; l < nl; ++l) {
                double m_orig = 0.0, m_rec = 0.0;
                const size_t base = (static_cast<size_t>(v) * nl + l) * 256u;
                for (size_t n = 0; n < 256u; ++n) {
                    m_orig += phys_a[base + n];
                    m_rec  += rec_a[base + n];
                }
                const double scale = std::max(1.0, std::abs(m_orig / 256.0));
                max_cons_err_a = std::max(max_cons_err_a, std::abs(m_rec - m_orig) / (256.0 * scale));
            }
        }

        // Verify < 1e-14 per-level conservation + zero dry-level leakage + strict positivity on Group B
        for (int v = 0; v < N_GROUP_B; ++v) {
            for (int l = 0; l < nl; ++l) {
                double m_orig = 0.0, m_rec = 0.0;
                bool level_dry = true;
                for (int j = 0; j < TILE_N; ++j) {
                    for (int i = 0; i < TILE_N; ++i) {
                        if (read_b(v, i, j, l) > 0.0) level_dry = false;
                    }
                }
                const size_t base = (static_cast<size_t>(v) * nl + l) * 256u;
                for (int j = 0; j < TILE_N; ++j) {
                    for (int i = 0; i < TILE_N; ++i) {
                        const double orig = read_b(v, i, j, l);
                        const double rec  = rec_b[base + j * TILE_N + i];
                        m_orig += orig;
                        m_rec  += rec;
                        if (level_dry) {
                            max_dry_leak = std::max(max_dry_leak, std::abs(rec));
                        } else {
                            min_cloudy_val = std::min(min_cloudy_val, rec);
                        }
                    }
                }
                const double scale = std::max(1.0, std::abs(m_orig / 256.0));
                max_cons_err_b = std::max(max_cons_err_b, std::abs(m_rec - m_orig) / (256.0 * scale));
            }
        }

        if (s == 0) {
            qdeim_slab0 = build_pinned_qdeim_from_tucker(grp_a, sg, 17, 2, 1.0e-3);
        }
    }

    const double vram_ratio = static_cast<double>(tot_raw_b) / static_cast<double>(std::max<size_t>(1u, tot_cmp_b));

    std::cout << std::fixed << std::setprecision(3)
              << "  Slab layout (nz=60)          : " << k_len[0] << " / " << k_len[1] << " / " << k_len[2] << " levels\n"
              << "  Curved 42 deg front shear    : tau=" << rmet.shear.tau
              << " (swap_xy=" << rmet.shear.swap_xy << ")\n"
              << std::scientific << std::setprecision(2)
              << "  No-SVD shear roundtrip err   : " << rmet.no_svd_roundtrip_err << "\n"
              << std::fixed << std::setprecision(2)
              << "  1%-Frob rank (unsh -> sh)    : " << rmet.r_1pct_unsheared << " -> " << rmet.r_1pct_sheared
              << " (" << rmet.rank_reduction_1pct << "x reduction!)\n"
              << "  Slab ranks (r_par x r_perp)  : S0=" << slab_rpar[0] << "x" << slab_rperp[0]
              << " (tau=" << slab_tau[0] << "), S1=" << slab_rpar[1] << "x" << slab_rperp[1]
              << " (swap=" << slab_swap[1] << "), S2=" << slab_rpar[2] << "x" << slab_rperp[2] << "\n"
              << std::scientific << std::setprecision(3)
              << "  Per-level cons err (A / B)   : " << max_cons_err_a << " / " << max_cons_err_b << "\n"
              << "  Dry-level leak / min cloudy  : " << max_dry_leak << " / " << min_cloudy_val << "\n"
              << "  Slab 2 Group B unallocated   : " << (slab2_b_unalloc ? "YES (0 B)" : "NO") << "\n"
              << std::fixed << std::setprecision(2)
              << "  3-slab byte compression      : " << tot_cmp_b << " B vs " << tot_raw_b
              << " B (" << vram_ratio << "x)\n"
              << "  Pinned Q-DEIM (Slab 0)       : " << qdeim_slab0.n_samples << "/256 cols (r_eff="
              << qdeim_slab0.r_eff << "), kappa=" << qdeim_slab0.cond_number
              << ", |sum w - 256|=" << std::scientific << qdeim_slab0.weight_sum_err << "\n";

    const bool ok = (k_len[0] == 16 && k_len[1] == 24 && k_len[2] == 20) &&
                    (rmet.no_svd_roundtrip_err == 0.0) &&
                    (rmet.rank_reduction_1pct >= 2.5) &&
                    (max_cons_err_a < 1.0e-14) &&
                    (max_cons_err_b < 1.0e-14) &&
                    (max_dry_leak == 0.0) &&
                    (min_cloudy_val >= 0.0) &&
                    slab2_b_unalloc &&
                    slab_swap[1] &&
                    qdeim_slab0.valid &&
                    (qdeim_slab0.cond_number < 8.0) &&
                    (qdeim_slab0.weight_sum_err < 1.0e-12);

    std::cout << (ok ? "  [PASS] Gate 1A verified!\n" : "  [FAIL] Gate 1A failed!\n");
    return ok;
}

// =============================================================================
// Gate 1B: 3D Resting Steep SLEVE Mountain Hydrostatic Balance (10 steps, dt=60s)
// =============================================================================
bool run_gate_1b() {
    std::cout << "\n=== Gate 1B: 3D Resting Steep SLEVE Mountain Balance (10 steps, dt=60s) ===\n";

    GridConfig gcfg;
    gcfg.nx = 32;
    gcfg.ny = 32;
    gcfg.nz = 40;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 24000.0;
    gcfg.dz_stretch = 1.8;
    gcfg.sleve_s1 = 10000.0;
    gcfg.sleve_s2 = 3500.0;
    gcfg.bc_x = BoundaryType::Periodic;
    gcfg.bc_y = BoundaryType::Periodic;

    Grid grid(gcfg);

    // Steep 3D Schar-Gaussian mountain (h_max = 2500 m)
    auto h_topo = Kokkos::create_mirror_view(grid.h_topo);
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        const double y = (static_cast<double>(j - gcfg.ng) - 0.5 * gcfg.ny + 0.5) * gcfg.dy;
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            const double x = (static_cast<double>(i - gcfg.ng) - 0.5 * gcfg.nx + 0.5) * gcfg.dx;
            const double env = std::exp(-(x * x + y * y) / (8000.0 * 8000.0));
            const double wav = std::cos(phys::pi_num * x / 12000.0);
            h_topo(j, i) = static_cast<Real>(2500.0 * env * wav * wav);
        }
    }
    grid.set_terrain(h_topo);

    ReferenceState ref(grid);
    ref.init_constant_N(grid, 300.0, 0.01);

    ModelConfig mcfg;
    mcfg.dt = 60.0;
    mcfg.rayleigh_depth = 6000.0;
    mcfg.rayleigh_tau = 200.0;
    mcfg.enable_turbulence = false;
    mcfg.enable_microphysics = false;

    GaleSettings gs;
    gs.cheb_outer_iters = 8;

    State state(gcfg);
    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_diff_6th_factor(0.0);
    dycore.reset_mass_baselines(state);

    const double sym_err = dycore.helmholtz().symmetry_error();
    double lmin = 0.0, lmax = 0.0;
    dycore.helmholtz().estimate_preconditioned_spectrum(lmin, lmax, 20, false);
    const double kappa = lmax / std::max(1.0e-12, lmin);

    dycore.advance(state, 10, 60.0);
    Kokkos::fence();

    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
    auto h_vb = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.v);
    double max_abs_v = 0.0;
    for (int k = 0; k < gcfg.nz; ++k)
        for (int j = gcfg.ng; j <= gcfg.ng + gcfg.ny; ++j)
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i)
                max_abs_v = std::max(max_abs_v, std::abs(static_cast<double>(h_vb(0, k, j, i))));
    const auto& st = dycore.last_stats();

    std::cout << std::scientific << std::setprecision(3)
              << "  3D H_SLEVE symmetry error    : " << sym_err << "\n"
              << std::fixed << std::setprecision(3)
              << "  3D |G|^2-SLEVE spectrum      : [" << lmin << ", " << lmax << "], kappa = " << kappa << "\n"
              << std::scientific << std::setprecision(4)
              << "  max|w| (t=600s, dt=60s)      : " << diag.max_abs_w << " m/s\n"
              << "  max|u| / max|v|              : " << diag.max_abs_u << " / " << max_abs_v << " m/s\n"
              << "  Dry mass relative drift      : " << st.dry_mass_rel_drift << "\n";

    const bool ok = (sym_err < 1.0e-12) &&
                    (kappa < 3.0) &&
                    (diag.max_abs_w < 1.0e-12) &&
                    (diag.max_abs_u < 1.0e-12) &&
                    (max_abs_v < 1.0e-12) &&
                    (st.dry_mass_rel_drift < 1.0e-13);

    std::cout << (ok ? "  [PASS] Gate 1B verified!\n" : "  [FAIL] Gate 1B failed!\n");
    return ok;
}

// =============================================================================
// Gate 1C: 3D 45-deg-Rotated Supercell (Wet-Cell P3 + 2D Smag + 6th-Order + d(pi'))
// =============================================================================
bool run_gate_1c() {
    std::cout << "\n=== Gate 1C: 3D 45 deg-Rotated Supercell (dt=15s, Wet-Cell P3 + 2D Smag + diff6) ===\n";

    GridConfig gcfg;
    gcfg.nx = 32;   // 64 km x 64 km at dx = dy = 2 km
    gcfg.ny = 32;
    gcfg.nz = 30;   // 18 km lid at dz = 600 m
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 18000.0;
    gcfg.bc_x = BoundaryType::Periodic;
    gcfg.bc_y = BoundaryType::Periodic;

    Grid grid(gcfg);
    ReferenceState ref(grid);

    // Exact Weisman & Klemp (1982) supercell sounding
    auto wk_theta = [](double z) {
        constexpr double z_tr  = 12000.0;
        constexpr double th0   = 300.0;
        constexpr double th_tr = 343.0;
        if (z <= z_tr) return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.25);
        return th_tr * std::exp((phys::g / (phys::cp * 213.0)) * (z - z_tr));
    };
    auto wk_qv = [&](double z) {
        constexpr double z_tr = 12000.0;
        if (z >= z_tr) return 0.00005;
        const double rh = 1.0 - 0.75 * std::pow(z / z_tr, 1.25);
        const double th = wk_theta(z);
        const double pi_est = std::max(0.2, 1.0 - (phys::g / (phys::cp * 310.0)) * z);
        const double T_est = th * pi_est;
        const double p_est = phys::p0 * std::pow(pi_est, phys::cp / phys::Rd);
        const double qs = echo::microphysics::qsat_from_es(
            echo::microphysics::esat_liquid(static_cast<Real>(T_est)),
            static_cast<Real>(p_est));
        return std::min(0.014, rh * qs);
    };
    ref.init_from_profile(grid, wk_theta, wk_qv);

    ModelConfig mcfg;
    mcfg.dt = 15.0;  // 2.5x larger uniform timestep than RK3-HEVI, zero acoustic substeps!
    mcfg.rayleigh_depth = 4000.0;
    mcfg.rayleigh_tau = 180.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 1.0e8;

    GaleSettings gs;
    gs.cheb_outer_iters = 6;
    gs.n_fast_modes = 10;

    State state(gcfg);
    state.init_moisture_from_ref(ref);

    // Quarter-circle turning supercell hodograph ROTATED BY 45 DEGREES!
    constexpr double rot = 45.0 * phys::pi_num / 180.0;
    const double cr = std::cos(rot);
    const double sr = std::sin(rot);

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
        } else if (z < 6000.0) {
            u0 = 22.0 * ((z - 2000.0) / 4000.0);
            v0 = 7.0;
        } else {
            u0 = 22.0;
            v0 = 7.0;
        }
        // Storm-motion subtraction then 45 deg rotation
        u0 -= 7.0;
        v0 -= 3.0;
        const double u_rot = cr * u0 - sr * v0;
        const double v_rot = sr * u0 + cr * v0;

        for (int j = 0; j < gcfg.ny_tot(); ++j)
            for (int i = 0; i < gcfg.nx_tot() + 1; ++i)
                h_u(0, k, j, i) = static_cast<Real>(u_rot);
        for (int j = 0; j < gcfg.ny_tot() + 1; ++j)
            for (int i = 0; i < gcfg.nx_tot(); ++i)
                h_v(0, k, j, i) = static_cast<Real>(v_rot);

        // Warm ellipsoidal trigger bubble at domain center
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            const double y = (static_cast<double>(j - gcfg.ng) - 0.5 * gcfg.ny + 0.5) * gcfg.dy;
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                const double x = (static_cast<double>(i - gcfg.ng) - 0.5 * gcfg.nx + 0.5) * gcfg.dx;
                const double r = std::sqrt((x / 10000.0) * (x / 10000.0) +
                                           (y / 10000.0) * (y / 10000.0) +
                                           ((z - 1500.0) / 1500.0) * ((z - 1500.0) / 1500.0));
                if (r < 1.0) {
                    const double fac = std::cos(0.5 * phys::pi_num * r);
                    h_thp(0, k, j, i) = static_cast<Real>(3.0 * fac * fac);
                }
            }
        }
    }
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);
    Kokkos::deep_copy(state.theta_p, h_thp);

    ensemble::EnsembleDiagnostics ediag(gcfg);
    ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
    auto h_cape0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ediag.cape);
    const double init_cape = static_cast<double>(h_cape0(0, gcfg.ng + gcfg.ny / 2, gcfg.ng + gcfg.nx / 2));

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_tucker_audit_interval(30);
    dycore.reset_mass_baselines(state);

    double peak_w = 0.0, peak_dbz = -30.0, peak_uh = 0.0, peak_qi = 0.0;
    double min_sfc_thp = 0.0;
    double min_q_ever = std::numeric_limits<double>::max();
    double sum_wet_frac = 0.0;
    int n_wet_samples = 0;

    // Integrate 30 simulated minutes (120 steps * 15 s = 1800 s)
    constexpr int n_steps = 120;
    for (int s = 0; s < n_steps; ++s) {
        dycore.step(state, mcfg.dt);
        sum_wet_frac += dycore.last_stats().wet_p3_cell_frac;
        ++n_wet_samples;

        if ((s + 1) % 15 == 0) {
            auto d = echo::io::compute_diagnostics(grid, ref, state, 0);
            ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
            Kokkos::fence();
            auto h_dbz = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ediag.dbz_comp);
            auto h_uh  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ediag.uh_2_5);
            auto h_thc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.theta_p);
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                    peak_dbz    = std::max(peak_dbz, static_cast<double>(h_dbz(0, j, i)));
                    peak_uh     = std::max(peak_uh, std::abs(static_cast<double>(h_uh(0, j, i))));
                    min_sfc_thp = std::min(min_sfc_thp, static_cast<double>(h_thc(0, 0, j, i)));
                }
            }
            peak_w  = std::max(peak_w, d.max_abs_w);
            peak_qi = std::max(peak_qi, d.max_qi);
        }
    }
    Kokkos::fence();

    // Check strict non-negativity across all 9 moisture/P3 species
    auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qv);
    auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qc);
    auto h_nc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nc);
    auto h_qr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qr);
    auto h_nr  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.nr);
    auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qi);
    auto h_qir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.bir);
    auto h_ni  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.ni);
    for (int k = 0; k < gcfg.nz; ++k) {
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                min_q_ever = std::min({min_q_ever,
                                       static_cast<double>(h_qv(0, k, j, i)),
                                       static_cast<double>(h_qc(0, k, j, i)),
                                       static_cast<double>(h_nc(0, k, j, i)),
                                       static_cast<double>(h_qr(0, k, j, i)),
                                       static_cast<double>(h_nr(0, k, j, i)),
                                       static_cast<double>(h_qi(0, k, j, i)),
                                       static_cast<double>(h_qir(0, k, j, i)),
                                       static_cast<double>(h_bir(0, k, j, i)),
                                       static_cast<double>(h_ni(0, k, j, i))});
            }
        }
    }

    const auto& st = dycore.last_stats();
    const double mean_wet_pct = 100.0 * sum_wet_frac / static_cast<double>(std::max(1, n_wet_samples));

    std::cout << std::fixed << std::setprecision(2)
              << "  Initial SBCAPE               : " << init_cape << " J/kg\n"
              << "  Peak 3D updraft |w|          : " << peak_w << " m/s\n"
              << "  Peak |UH 2-5 km|             : " << peak_uh << " m^2/s^2\n"
              << "  Peak composite reflectivity  : " << peak_dbz << " dBZ\n"
              << "  Cold-pool min sfc theta'     : " << min_sfc_thp << " K\n"
              << "  Peak P3 ice/graupel          : " << peak_qi * 1000.0 << " g/kg\n"
              << "  Wet-cell P3 compaction avg   : " << mean_wet_pct << " % of 3D cells\n"
              << "  Slab mix (calm/front/raw)    : " << st.pct_calm_slabs << "% / "
              << st.pct_front_slabs << "% / " << st.pct_raw_slabs << "%\n"
              << std::scientific << std::setprecision(3)
              << "  min(q_x) all 9 P3 species    : " << min_q_ever << "\n"
              << "  Total water mass drift       : " << st.water_rel_drift * 100.0 << " %\n"
              << "  Dry mass relative drift      : " << st.dry_mass_rel_drift << "\n"
              << "  Max Fused Cheb rel res       : " << st.max_helm_rel_res << "\n";

    const bool ok = std::isfinite(peak_w) &&
                    (init_cape > 1200.0) &&
                    (peak_w > 12.0 && peak_w < 75.0) &&
                    (peak_uh > 15.0) &&
                    (peak_dbz > 40.0) &&
                    (min_sfc_thp < -0.5) &&
                    (min_q_ever >= 0.0) &&
                    (st.water_rel_drift < 0.005) &&
                    (st.dry_mass_rel_drift < 1.0e-12) &&
                    (mean_wet_pct > 0.1 && mean_wet_pct < 60.0);

    std::cout << (ok ? "  [PASS] Gate 1C verified!\n" : "  [FAIL] Gate 1C failed!\n");
    return ok;
}

// =============================================================================
// Gate 1D: 3D Great Lakes Lake-Effect Snowband (Full 4-Physics + Q-DEIM + RH Guard)
// =============================================================================
bool run_gate_1d() {
    std::cout << "\n=== Gate 1D: 3D Great Lakes Lake-Effect Snowband (Full 4-Physics + Q-DEIM) ===\n";

    GridConfig gcfg;
    gcfg.nx = 96;  // 192 km E-W (6 tiles of 16x16: upwind land | 96 km lake fetch | lee shore)
    gcfg.ny = 16;  // 32 km N-S (1 tile of 16x16)
    gcfg.nz = 28;  // 10 km stretched vertical grid (fine lowest layer)
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 10000.0;
    gcfg.dz_stretch = 1.6;
    gcfg.bc_x = BoundaryType::Davies;
    gcfg.bc_y = BoundaryType::Periodic;
    gcfg.ref_lat = 44.5;
    gcfg.ref_lon = -81.0;

    Grid grid(gcfg);
    ReferenceState ref(grid);

    // Cold arctic outbreak airmass: T_sfc = 260 K (-13 C), weak stability below 2.2 km
    // capping inversion, upwind RH ~ 80-88% (< 95% so Tile 0 stays clear-sky for Q-DEIM!)
    ref.init_from_profile(
        grid,
        [](double z) {
            if (z < 2200.0) return 260.0 + 0.0018 * z;
            return 260.0 + 0.0018 * 2200.0 + 0.0085 * (z - 2200.0);
        },
        [](double z) {
            return 0.00115 * std::exp(-z / 1100.0);
        });

    ModelConfig mcfg;
    mcfg.dt = 20.0;
    mcfg.rayleigh_depth = 2000.0;
    mcfg.rayleigh_tau = 180.0;
    mcfg.davies_width = 6;
    mcfg.davies_tau = 120.0;
    mcfg.enable_turbulence = true;
    mcfg.enable_surface = true;
    mcfg.enable_pbl_tke = true;
    mcfg.enable_radiation = true;
    mcfg.rad_dt = 300.0;
    mcfg.start_day_of_year = 335;
    mcfg.start_utc_seconds = 16.0 * 3600.0;  // 11:00 EST daytime LES so upwind snow doesn't pre-dawn radiation-fog Tile 0
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 1.0e8;

    GaleSettings gs;
    gs.cheb_outer_iters = 6;
    gs.n_fast_modes = 10;
    gs.enable_qdeim = true;
    gs.rh_guard_thresh = 0.95;

    State state(gcfg);
    state.init_moisture_from_ref(ref);
    state.sfc.init_defaults(260.0f, 282.15f);

    // Configure 3D surface geography aligned cleanly with 16x16 tiles:
    //   ii in [0, 16)  : Tile 0    — Upwind cold snow-covered land (32 km, -13 C; clear-sky Q-DEIM!)
    //   ii in [16, 64) : Tiles 1-3 — Warm open Great Lake (96 km fetch, SST = 282.15 K = +9 C)
    //   ii in [64, 96) : Tiles 4-5 — Downwind lee-shore snow-covered land (64 km, -13 C)
    auto h_land = Kokkos::create_mirror_view(state.sfc.land_mask);
    auto h_sst  = Kokkos::create_mirror_view(state.sfc.sst);
    auto h_swe  = Kokkos::create_mirror_view(state.sfc.snow_swe);
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            const int ii = i - gcfg.ng;
            if (ii >= 16 && ii < 64) {
                h_land(j, i)   = 0.0f;
                h_sst(j, i)    = 282.15f;
                h_swe(0, j, i) = 0.0f;
            } else {
                h_land(j, i)   = 1.0f;
                h_sst(j, i)    = 260.0f;
                h_swe(0, j, i) = 40.0f;
            }
        }
    }
    Kokkos::deep_copy(state.sfc.land_mask, h_land);
    Kokkos::deep_copy(state.sfc.sst, h_sst);
    Kokkos::deep_copy(state.sfc.snow_swe, h_swe);

    // Steady westerly 10 m/s arctic outbreak flow (~2.7 h over-water transit) + Davies LBC target
    Kokkos::deep_copy(state.u, 10.0f);
    state.lbc.active = true;
    state.lbc.u_tgt.set_constant(10.0f);
    state.lbc.qv_tgt.copy_from("lbc.qv", ref.qv_bar);

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_tucker_audit_interval(15);
    dycore.reset_mass_baselines(state);

    // Integrate 3.33 simulated hours (600 steps * 20 s = 12000 s) so the lake-effect snowband
    // clears the 2.67 h (96 km / 10 m s^-1) over-water fetch and accumulates cleanly on the lee shore
    dycore.advance(state, 600, mcfg.dt);
    Kokkos::fence();

    ensemble::EnsembleDiagnostics ediag(gcfg);
    ensemble::compute_convective_diagnostics(grid, ref, state, ediag);
    Kokkos::fence();

    auto h_hfx  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.hfx);
    auto h_lhfx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.lhfx);
    auto h_pblh = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.pblh);
    auto h_pr_i = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.precip_ice);
    auto h_swe1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.snow_swe);
    auto h_dbz  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, ediag.dbz_comp);

    double lake_hfx = 0.0, lake_lhfx = 0.0, lake_pblh_max = 0.0;
    double upwind_hfx = 0.0;
    double max_snow_mm = 0.0, max_swe_gain = 0.0, max_dbz = -30.0;
    int n_lake = 0, n_up = 0;

    for (int jj = 0; jj < gcfg.ny; ++jj) {
        const int j = gcfg.ng + jj;
        for (int ii = 0; ii < gcfg.nx; ++ii) {
            const int i = gcfg.ng + ii;
            if (ii >= 3 && ii < 14) {
                upwind_hfx += static_cast<double>(h_hfx(0, j, i));
                ++n_up;
            }
            if (ii >= 18 && ii < 62) {
                lake_hfx  += static_cast<double>(h_hfx(0, j, i));
                lake_lhfx += static_cast<double>(h_lhfx(0, j, i));
                lake_pblh_max = std::max(lake_pblh_max, static_cast<double>(h_pblh(0, j, i)));
                ++n_lake;
            }
            if (ii >= 48 && ii < 90) {
                max_snow_mm = std::max(max_snow_mm, static_cast<double>(h_pr_i(0, j, i)));
                max_dbz     = std::max(max_dbz, static_cast<double>(h_dbz(0, j, i)));
            }
            if (ii >= 64 && ii < 90) {
                max_swe_gain = std::max(max_swe_gain, static_cast<double>(h_swe1(0, j, i)) - 40.0);
            }
        }
    }
    lake_hfx   /= std::max(1, n_lake);
    lake_lhfx  /= std::max(1, n_lake);
    upwind_hfx /= std::max(1, n_up);

    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
    const auto& st = dycore.last_stats();

    std::cout << std::fixed << std::setprecision(2)
              << "  Upwind land HFX              : " << upwind_hfx << " W/m^2\n"
              << "  Warm lake HFX / LHFX         : " << lake_hfx << " / " << lake_lhfx << " W/m^2\n"
              << "  Peak lake PBLH               : " << lake_pblh_max << " m\n"
              << "  Peak cloud/ice (qc / qi)     : " << diag.max_qc * 1000.0 << " / "
              << diag.max_qi * 1000.0 << " g/kg (max|w|=" << diag.max_abs_w << " m/s)\n"
              << "  Lee-shore max dBZ            : " << max_dbz << " dBZ\n"
              << "  Lee-shore snow / SWE gain    : " << max_snow_mm << " mm / +" << max_swe_gain << " mm\n"
              << "  Slab mix (calm/front/raw)    : " << st.pct_calm_slabs << "% / "
              << st.pct_front_slabs << "% / " << st.pct_raw_slabs << "%\n"
              << "  Active 3D physics col frac   : " << st.active_3d_col_frac * 100.0 << " %\n"
              << "  Q-DEIM radiation col frac    : " << st.qdeim_rad_col_frac * 100.0 << " %\n"
              << "  Wet-cell P3 compaction       : " << st.wet_p3_cell_frac * 100.0 << " % of 3D cells\n";

    const bool ok = std::isfinite(diag.max_abs_w) &&
                    (diag.max_abs_w < 25.0) &&
                    (lake_hfx > 80.0 && lake_lhfx > 50.0) &&
                    (lake_pblh_max > 400.0) &&
                    (max_dbz > 15.0) &&
                    (max_snow_mm > 0.01 && max_swe_gain > 0.0) &&
                    (st.pct_raw_slabs > 0.0 && st.pct_raw_slabs < 100.0) &&
                    (st.qdeim_rad_col_frac < 0.90);

    std::cout << (ok ? "  [PASS] Gate 1D verified!\n" : "  [FAIL] Gate 1D failed!\n");
    return ok;
}

// =============================================================================
// Gate 1E: Open-Boundary 40 m/s Winter Jet Stream Stability (Davies LBC + P3 + Smag)
// =============================================================================
bool run_gate_1e() {
    std::cout << "\n=== Gate 1E: Open-Boundary 40 m/s Winter Jet Stream Regression (15 steps, dt=60s) ===\n";

    GridConfig gcfg;
    gcfg.nx = 32;
    gcfg.ny = 32;
    gcfg.nz = 30;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 18000.0;
    gcfg.bc_x = BoundaryType::Davies;
    gcfg.bc_y = BoundaryType::Davies;

    Grid grid(gcfg);
    ReferenceState ref(grid);

    // Realistic subsaturated winter moist sounding (clearly below ice & liquid saturation at all levels)
    auto winter_theta = [](double z) {
        constexpr double z_tr  = 10500.0;
        constexpr double th0   = 276.0;
        constexpr double th_tr = 318.0;
        if (z <= z_tr) return th0 + (th_tr - th0) * std::pow(z / z_tr, 1.15);
        return th_tr * std::exp((phys::g / (phys::cp * 215.0)) * (z - z_tr));
    };
    auto winter_qv = [](double z) {
        return 0.0020 * std::exp(-z / 1300.0);
    };
    ref.init_from_profile(grid, winter_theta, winter_qv);

    ModelConfig mcfg;
    mcfg.dt = 60.0;
    mcfg.rayleigh_depth = 4000.0;
    mcfg.rayleigh_tau = 200.0;
    mcfg.davies_width = 6;
    mcfg.davies_tau = 180.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 1.0e8;

    GaleSettings gs;
    gs.cheb_outer_iters = 8;
    gs.n_fast_modes = 10;

    State state(gcfg);
    state.init_moisture_from_ref(ref);

    // Uniform 40 m/s zonal + 15 m/s meridional jet + matching Davies LBC targets
    Kokkos::deep_copy(state.u, 40.0f);
    Kokkos::deep_copy(state.v, 15.0f);
    state.lbc.active = true;
    state.lbc.u_tgt.set_constant(40.0f);
    state.lbc.v_tgt.set_constant(15.0f);
    state.lbc.w_tgt.set_constant(0.0f);
    state.lbc.theta_p_tgt.set_constant(0.0f);
    state.lbc.pi_p_tgt.set_constant(0.0f);
    state.lbc.qv_tgt.copy_from("lbc.qv", ref.qv_bar);

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.reset_mass_baselines(state);

    // Integrate 15 simulated minutes (15 steps * 60 s = 900 s)
    dycore.advance(state, 15, mcfg.dt);
    Kokkos::fence();

    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
    const auto& st = dycore.last_stats();

    std::cout << std::scientific << std::setprecision(4)
              << "  max|w| (t=900s, dt=60s)      : " << diag.max_abs_w << " m/s\n"
              << std::fixed << std::setprecision(3)
              << "  max|u| (target 40.0 m/s)     : " << diag.max_abs_u << " m/s\n"
              << std::scientific << std::setprecision(3)
              << "  max_qr / max_qi              : " << diag.max_qr << " / " << diag.max_qi << " kg/kg\n"
              << "  Max Fused Cheb rel res       : " << st.max_helm_rel_res << "\n";

    const bool ok_jet = std::isfinite(diag.max_abs_w) &&
                        (diag.max_abs_w < 0.05) &&
                        (diag.max_qr < 1.0e-6) &&
                        (diag.max_qi < 1.0e-6) &&
                        (diag.max_abs_u > 39.0 && diag.max_abs_u < 41.0);

    // Part 2: 20 K Horizontal Synoptic Temperature Front on Fine Stretched Grid (dz_stretch=2.0,
    //         lowest dz ~ 50-60 m, dt=60 s, 30 steps) verifying unconditional semi-implicit acoustic stability!
    GridConfig fcfg = gcfg;
    fcfg.dz_stretch = 2.0;
    fcfg.z_top = 20000.0;

    Grid fgrid(fcfg);
    ReferenceState fref(fgrid);
    fref.init_from_profile(fgrid, winter_theta, winter_qv);

    State fstate(fcfg);
    fstate.init_moisture_from_ref(fref);

    auto hf_zs   = fgrid.host_z_s();
    auto hf_dzs  = fgrid.host_dz_s();
    auto hf_thb  = fref.host_theta_bar();
    auto hf_thvb = fref.host_thetav_bar();
    auto hf_qvb  = fref.host_qv_bar();
    auto hf_u    = Kokkos::create_mirror_view(fstate.u);
    auto hf_thp  = Kokkos::create_mirror_view(fstate.theta_p);
    auto hf_pip  = Kokkos::create_mirror_view(fstate.pi_p);
    HostView3D<Real> hf_utgt("hf_utgt", fcfg.nz, fcfg.ny_tot(), fcfg.nx_tot() + 1);
    HostView3D<Real> hf_ttgt("hf_ttgt", fcfg.nz, fcfg.ny_tot(), fcfg.nx_tot());
    HostView3D<Real> hf_ptgt("hf_ptgt", fcfg.nz, fcfg.ny_tot(), fcfg.nx_tot());

    const double dz0_m = static_cast<double>(hf_dzs(0, fcfg.ng, fcfg.ng));
    for (int j = 0; j < fcfg.ny_tot(); ++j) {
        const double y = (static_cast<double>(j - fcfg.ng) - 0.5 * fcfg.ny + 0.5) * fcfg.dy;
        const double front_y = -std::tanh(y / 14000.0);  // +1 south (warm) to -1 north (cold) -> 20 K front!
        for (int i = 0; i < fcfg.nx_tot(); ++i) {
            for (int k = 0; k < fcfg.nz; ++k) {
                const double z = static_cast<double>(hf_zs(k, j, i));
                const double thp_val = 10.0 * front_y * std::exp(-z / 6000.0);
                hf_thp(0, k, j, i) = static_cast<Real>(thp_val);
                hf_ttgt(k, j, i)   = static_cast<Real>(thp_val);
            }
            // Exact discrete linearized hydrostatic balance from top down
            double pip_above = 0.0;
            hf_pip(0, fcfg.nz - 1, j, i) = Real(0.0);
            hf_ptgt(fcfg.nz - 1, j, i)   = Real(0.0);
            for (int k = fcfg.nz - 2; k >= 0; --k) {
                const double dzm  = static_cast<double>(hf_zs(k + 1, j, i) - hf_zs(k, j, i));
                const double thvm = 0.5 * (static_cast<double>(hf_thvb(k, j, i)) +
                                           static_cast<double>(hf_thvb(k + 1, j, i)));
                const double m0 = 1.0 + phys::rv_rd_m1 * static_cast<double>(hf_qvb(k, j, i));
                const double m1 = 1.0 + phys::rv_rd_m1 * static_cast<double>(hf_qvb(k + 1, j, i));
                const double thvp = 0.5 * (static_cast<double>(hf_thp(0, k, j, i)) * m0 +
                                           static_cast<double>(hf_thp(0, k + 1, j, i)) * m1);
                const double dphi_dz = phys::g * (thvp / (thvm * thvm));
                const double pip_k = pip_above - (dphi_dz * dzm) / phys::cp;
                hf_pip(0, k, j, i) = static_cast<Real>(pip_k);
                hf_ptgt(k, j, i)   = static_cast<Real>(pip_k);
                pip_above = pip_k;
            }
        }
        for (int i = 0; i < fcfg.nx_tot() + 1; ++i) {
            for (int k = 0; k < fcfg.nz; ++k) {
                const double z = static_cast<double>(hf_zs(k, j, std::min(i, fcfg.nx_tot() - 1)));
                const double u_jet = 15.0 + 25.0 * std::min(1.0, z / 10000.0);
                hf_u(0, k, j, i) = static_cast<Real>(u_jet);
                hf_utgt(k, j, i) = static_cast<Real>(u_jet);
            }
        }
    }
    Kokkos::deep_copy(fstate.u, hf_u);
    Kokkos::deep_copy(fstate.theta_p, hf_thp);
    Kokkos::deep_copy(fstate.pi_p, hf_pip);
    fstate.lbc.active = true;
    fstate.lbc.u_tgt.copy_from_host("lbc.u", hf_utgt);
    fstate.lbc.v_tgt.set_constant(0.0f);
    fstate.lbc.w_tgt.set_constant(0.0f);
    fstate.lbc.theta_p_tgt.copy_from_host("lbc.thp", hf_ttgt);
    fstate.lbc.pi_p_tgt.copy_from_host("lbc.pip", hf_ptgt);
    fstate.lbc.qv_tgt.copy_from("lbc.qv", fref.qv_bar);

    GaleSettings fgs = gs;
    fgs.cheb_outer_iters = 5;  // Match operational config (mg_vcycles = 1, 5 outer Cheb iters)

    Gale3DDycore fdycore(fgrid, fref, mcfg, fgs);
    fdycore.reset_mass_baselines(fstate);
    fdycore.advance(fstate, 30, mcfg.dt);  // 30 min at dt = 60 s across 20 K front!
    Kokkos::fence();

    auto fdiag = echo::io::compute_diagnostics(fgrid, fref, fstate, 0);
    const auto& fst = fdycore.last_stats();

    auto hf_w_end = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, fstate.w);
    auto hf_v_end = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, fstate.v);
    auto hf_t_end = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, fstate.theta_p);
    bool all_finite = true;
    double f_max_v = 0.0, f_min_thp = 1e9, f_max_thp = -1e9;
    for (int k = 0; k < fcfg.nz; ++k) {
        for (int j = fcfg.ng; j < fcfg.ng + fcfg.ny; ++j) {
            for (int i = fcfg.ng; i < fcfg.ng + fcfg.nx; ++i) {
                const double wv = static_cast<double>(hf_w_end(0, k, j, i));
                const double vv = static_cast<double>(hf_v_end(0, k, j, i));
                const double tv = static_cast<double>(hf_t_end(0, k, j, i));
                if (!std::isfinite(wv) || !std::isfinite(vv) || !std::isfinite(tv)) all_finite = false;
                f_max_v   = std::max(f_max_v, std::abs(vv));
                f_min_thp = std::min(f_min_thp, tv);
                f_max_thp = std::max(f_max_thp, tv);
            }
        }
    }

    std::cout << std::fixed << std::setprecision(2)
              << "  20 K Front (dz0=" << dz0_m << " m, 30x60s): max|w|=" << std::setprecision(4) << fdiag.max_abs_w
              << " m/s, max|u|=" << std::setprecision(2) << fdiag.max_abs_u
              << " m/s, max|v|=" << f_max_v
              << " m/s, thp=[" << f_min_thp << ", " << f_max_thp << "] K, max_res="
              << std::scientific << std::setprecision(3) << fst.max_helm_rel_res << "\n";

    const bool ok_front = all_finite &&
                          std::isfinite(fdiag.max_abs_w) &&
                          std::isfinite(fdiag.max_abs_u) &&
                          (dz0_m >= 18.0 && dz0_m < 80.0) &&
                          (fdiag.max_abs_w < 12.0) &&
                          (fdiag.max_abs_u < 60.0) &&
                          (f_max_v < 50.0) &&
                          (f_max_thp - f_min_thp > 15.0) &&
                          (fst.max_helm_rel_res < 1.0e-4);

    const bool ok = ok_jet && ok_front;
    std::cout << (ok ? "  [PASS] Gate 1E verified!\n" : "  [FAIL] Gate 1E failed!\n");
    return ok;
}

// =============================================================================
// Gate 1F: Strong-Divergence + Hydrometeor FFSL Stress Test (CFL_z > 3, CFL_x > 3)
//   Reproduces the opposing-face mass-depletion / division-by-1e-12 failure mode
//   on fine stretched vertical levels (dz0 ~ 55 m, dt = 60 s) with nonzero qi/qr.
//   Verifies: strict scalar boundedness, exact dry/tracer mass conservation,
//   strict positive density (no 1e-12 collapse), and zero blowup/NaN with P3!
// =============================================================================
bool run_gate_1f() {
    std::cout << "\n=== Gate 1F: Strong-Divergence + Hydrometeor FFSL Stress Test (CFL_z > 3, dt=60s) ===\n";

    GridConfig gcfg;
    gcfg.nx = 16;
    gcfg.ny = 16;
    gcfg.nz = 30;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 18000.0;
    gcfg.dz_stretch = 2.0;  // Fine lowest layer dz0 ~ 50-60 m matching Great Lakes 2 km
    gcfg.bc_x = BoundaryType::Periodic;
    gcfg.bc_y = BoundaryType::Periodic;

    Grid grid(gcfg);
    ReferenceState ref(grid);
    ref.init_constant_N(grid, 280.0, 0.01);

    ModelConfig mcfg;
    mcfg.dt = 60.0;
    mcfg.rayleigh_depth = 4000.0;
    mcfg.rayleigh_tau = 200.0;
    mcfg.enable_turbulence = true;
    mcfg.smag_cs = 0.21;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;
    mcfg.p3_nc0 = 1.0e8;

    GaleSettings gs;
    gs.cheb_outer_iters = 6;
    gs.n_fast_modes = 10;

    auto h_dz = grid.host_dz_s();
    const double dz0 = static_cast<double>(h_dz(0, gcfg.ng, gcfg.ng));
    const double dz2 = static_cast<double>(h_dz(2, gcfg.ng, gcfg.ng));

    // Helper to seed extreme opposing-face vertical & horizontal divergence + nonzero qi/qr
    constexpr double qi_peak_init = 4.0e-3;  // 4.0 g/kg ice right inside the diverging cell!
    constexpr double qr_peak_init = 4.0e-3;  // 4.0 g/kg rain
    const double w_div = 16.0;               // |w| = 16 m/s opposing faces -> CFL_z(dt/2) = 16*30/dz2 > 5!
    const double u_div = 110.0;              // |u| = 110 m/s opposing faces -> CFL_x(dt) = 110*60/2000 = 3.3!
    const double cfl_z_half = w_div * (0.5 * mcfg.dt) / dz2;
    const double cfl_x_full = u_div * mcfg.dt / gcfg.dx;

    auto seed_divergent_state = [&](State& st) {
        st.init_moisture_from_ref(ref);
        auto h_u   = Kokkos::create_mirror_view(st.u);
        auto h_v   = Kokkos::create_mirror_view(st.v);
        auto h_w   = Kokkos::create_mirror_view(st.w);
        auto h_qv  = Kokkos::create_mirror_view(st.qv);
        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        auto h_qr  = Kokkos::create_mirror_view(st.qr);
        auto h_nr  = Kokkos::create_mirror_view(st.nr);
        Kokkos::deep_copy(h_u, 0.0f);
        Kokkos::deep_copy(h_v, 0.0f);
        Kokkos::deep_copy(h_w, 0.0f);
        Kokkos::deep_copy(h_qv, 0.001f);
        Kokkos::deep_copy(h_qi, StorageReal(0.0f));
        Kokkos::deep_copy(h_ni, StorageReal(0.0f));
        Kokkos::deep_copy(h_qr, StorageReal(0.0f));
        Kokkos::deep_copy(h_nr, StorageReal(0.0f));

        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                const int ii = i - gcfg.ng;
                const int jj = j - gcfg.ng;
                // Opposing vertical faces across cell k=2 (w[2] < 0, w[3] > 0) AND strong updraft
                // above ground cell k=0 (w[0] = 0, w[1] = +16 m/s -> CFL_z > 8 on dz0!)
                if (ii >= 5 && ii <= 10 && jj >= 5 && jj <= 10) {
                    h_w(0, 1, j, i) = static_cast<Real>(+w_div);
                    h_w(0, 2, j, i) = static_cast<Real>(-w_div);
                    h_w(0, 3, j, i) = static_cast<Real>(+w_div);
                    h_w(0, 4, j, i) = static_cast<Real>(+w_div);
                }
                // Compact hydrometeor patch spanning the diverging cells k=0..5
                if (ii >= 4 && ii <= 11 && jj >= 4 && jj <= 11) {
                    for (int k = 0; k <= 5; ++k) {
                        h_qi(0, k, j, i) = static_cast<Real>(qi_peak_init);
                        h_ni(0, k, j, i) = 1.0e5f;
                        h_qr(0, k, j, i) = static_cast<Real>(qr_peak_init);
                        h_nr(0, k, j, i) = 5.0e3f;
                    }
                }
                // Opposing horizontal X faces around cell ii=8 (u(8) = -u_div, u(9) = +u_div)
                if (jj >= 5 && jj <= 10) {
                    for (int k = 0; k <= 5; ++k) {
                        if (ii <= 8) h_u(0, k, j, i) = static_cast<Real>(-u_div);
                        else         h_u(0, k, j, i) = static_cast<Real>(+u_div);
                    }
                }
            }
        }
        // Periodic wrap on east u face
        for (int k = 0; k < gcfg.nz; ++k)
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j)
                h_u(0, k, j, gcfg.ng + gcfg.nx) = h_u(0, k, j, gcfg.ng);

        Kokkos::deep_copy(st.u, h_u);
        Kokkos::deep_copy(st.v, h_v);
        Kokkos::deep_copy(st.w, h_w);
        Kokkos::deep_copy(st.qv, h_qv);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.ni, h_ni);
        Kokkos::deep_copy(st.qr, h_qr);
        Kokkos::deep_copy(st.nr, h_nr);
    };

    // Part 1: Pure dynamics + 3D Strang FFSL (no P3 phase conversions) verifying EXACT
    //         dry/tracer mass conservation, strict scalar boundedness, and positive density!
    State state_adv(gcfg);
    seed_divergent_state(state_adv);
    Gale3DDycore dycore_adv(grid, ref, mcfg, gs);
    dycore_adv.reset_mass_baselines(state_adv);

    const double area = gcfg.dx * gcfg.dy;
    auto compute_qi_mass = [&](const State& st, const Gale3DDycore& dc,
                               double& min_qi, double& max_qi,
                               double& min_qr, double& max_qr,
                               double& min_rho, bool& all_fin) {
        auto h_rd = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dc.rho_dry());
        auto h_qi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qi);
        auto h_qr = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.qr);
        auto h_u  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.u);
        auto h_w  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.w);
        double tot_qi = 0.0;
        min_qi = 1e30; max_qi = -1e30;
        min_qr = 1e30; max_qr = -1e30;
        min_rho = 1e30;
        all_fin = true;
        for (int j = 0; j < gcfg.ny; ++j) {
            const int gj = gcfg.ng + j;
            for (int i = 0; i < gcfg.nx; ++i) {
                const int gi = gcfg.ng + i;
                for (int k = 0; k < gcfg.nz; ++k) {
                    const double r  = h_rd(0, k, j, i);
                    const double qi = static_cast<double>(h_qi(0, k, gj, gi));
                    const double qr = static_cast<double>(h_qr(0, k, gj, gi));
                    const double uv = static_cast<double>(h_u(0, k, gj, gi));
                    const double wv = static_cast<double>(h_w(0, k, gj, gi));
                    if (!std::isfinite(r) || !std::isfinite(qi) || !std::isfinite(qr) ||
                        !std::isfinite(uv) || !std::isfinite(wv)) {
                        all_fin = false;
                    }
                    min_rho = std::min(min_rho, r);
                    min_qi  = std::min(min_qi, qi);
                    max_qi  = std::max(max_qi, qi);
                    min_qr  = std::min(min_qr, qr);
                    max_qr  = std::max(max_qr, qr);
                    tot_qi += area * static_cast<double>(h_dz(k, gj, gi)) * r * qi;
                }
            }
        }
        return tot_qi;
    };

    double min_qi0 = 0, max_qi0 = 0, min_qr0 = 0, max_qr0 = 0, min_rho0 = 0;
    bool fin0 = true;
    const double qi_mass_0 = compute_qi_mass(state_adv, dycore_adv, min_qi0, max_qi0, min_qr0, max_qr0, min_rho0, fin0);

    // Run 3 pure dynamics + FFSL steps at dt = 60 s (re-imposing extreme divergence before step 0)
    for (int s = 0; s < 3; ++s) {
        dycore_adv.step_member_dynamics(state_adv, 0, mcfg.dt, true);
    }
    dycore_adv.compute_mass_stats(state_adv);
    Kokkos::fence();

    double min_qi1 = 0, max_qi1 = 0, min_qr1 = 0, max_qr1 = 0, min_rho1 = 0;
    bool fin1 = true;
    const double qi_mass_1 = compute_qi_mass(state_adv, dycore_adv, min_qi1, max_qi1, min_qr1, max_qr1, min_rho1, fin1);
    const double qi_mass_rel_err = std::abs(qi_mass_1 - qi_mass_0) / std::max(1.0, qi_mass_0);
    const double dry_drift_adv   = dycore_adv.last_stats().dry_mass_rel_drift;

    // Part 2: Full coupled 10-step run (dt = 60 s) WITH 2M P3 microphysics + Smag + Filter6
    State state_p3(gcfg);
    seed_divergent_state(state_p3);
    Gale3DDycore dycore_p3(grid, ref, mcfg, gs);
    dycore_p3.reset_mass_baselines(state_p3);
    dycore_p3.advance(state_p3, 10, mcfg.dt);
    Kokkos::fence();

    double min_qi2 = 0, max_qi2 = 0, min_qr2 = 0, max_qr2 = 0, min_rho2 = 0;
    bool fin2 = true;
    (void)compute_qi_mass(state_p3, dycore_p3, min_qi2, max_qi2, min_qr2, max_qr2, min_rho2, fin2);
    const auto& st_p3 = dycore_p3.last_stats();

    std::cout << std::fixed << std::setprecision(2)
              << "  Grid dz0 / dz2               : " << dz0 << " / " << dz2 << " m (CFL_z="
              << cfl_z_half << ", CFL_x=" << cfl_x_full << ")\n"
              << std::scientific << std::setprecision(3)
              << "  Part 1 FFSL qi [min, max]    : [" << min_qi1 << ", " << max_qi1 << "] kg/kg (init max=" << qi_peak_init << ")\n"
              << "  Part 1 FFSL qr [min, max]    : [" << min_qr1 << ", " << max_qr1 << "] kg/kg (init max=" << qr_peak_init << ")\n"
              << "  Part 1 min(rho_dry)          : " << min_rho1 << " kg/m^3 (init min=" << min_rho0 << ")\n"
              << "  Part 1 dry / qi mass drift   : " << dry_drift_adv << " / " << qi_mass_rel_err << "\n"
              << "  Part 2 10x60s P3 max(qi/qr)  : " << max_qi2 << " / " << max_qr2 << " kg/kg, min(rho)=" << min_rho2 << "\n"
              << "  Part 2 dry / water rel drift : " << st_p3.dry_mass_rel_drift << " / " << st_p3.water_rel_drift << "\n";

    const bool ok_part1 = fin1 &&
                          (cfl_z_half > 3.0) &&
                          (cfl_x_full > 3.0) &&
                          (min_qi1 >= 0.0) &&
                          (max_qi1 <= qi_peak_init * (1.0 + 1.0e-5)) &&
                          (min_qr1 >= 0.0) &&
                          (max_qr1 <= qr_peak_init * (1.0 + 1.0e-5)) &&
                          (min_rho1 > 1.0e-5 * min_rho0) &&
                          (dry_drift_adv < 1.0e-12) &&
                          (qi_mass_rel_err < 1.0e-5);

    const bool ok_part2 = fin2 &&
                          (min_qi2 >= 0.0) &&
                          (max_qi2 < 0.02) &&
                          (min_qr2 >= 0.0) &&
                          (max_qr2 < 0.02) &&
                          (min_rho2 > 0.02 * min_rho0) &&
                          (st_p3.dry_mass_rel_drift < 1.0e-12) &&
                          (st_p3.water_rel_drift < 0.005);

    // Part 3: Simmons-Hoskins-Burridge (1978) winter excess-stratification regression:
    //         Lowered 7.5 km polar tropopause + sharp 45 K/km frontal inversion (+9 K over 200 m)
    //         + 45 m/s jet + 0.05 m/s grid-scale w seed at dt=60 s, alpha_si=0.55 for 60 steps (1 h).
    GridConfig scfg = gcfg;
    scfg.nz = 60;
    scfg.z_top = 20000.0;
    scfg.dz_stretch = 2.0;
    Grid sgrid(scfg);
    ReferenceState sref(sgrid);
    auto th_ref_s = [](double z) {
        if (z <= 12000.0) return 275.0 + 3.2e-3 * z;
        return (275.0 + 3.2e-3 * 12000.0) * std::exp((phys::g / (phys::cp * 215.0)) * (z - 12000.0));
    };
    sref.init_from_profile(sgrid, th_ref_s, [](double z) { return 0.001 * std::exp(-z / 1500.0); });

    ModelConfig smcfg = mcfg;
    smcfg.enable_microphysics = false;
    GaleSettings sgs = gs;
    sgs.alpha_si = 0.55;
    sgs.cheb_outer_iters = 5;
    sgs.n_fast_modes = 15;

    State sstate(scfg);
    {
        auto hs_thp  = Kokkos::create_mirror_view(sstate.theta_p);
        auto hs_pip  = Kokkos::create_mirror_view(sstate.pi_p);
        auto hs_u    = Kokkos::create_mirror_view(sstate.u);
        auto hs_w    = Kokkos::create_mirror_view(sstate.w);
        auto hs_zs   = sgrid.host_z_s();
        auto hs_thvb = sref.host_thetav_bar();
        for (int j = 0; j < scfg.ny_tot(); ++j) {
            for (int i = 0; i < scfg.nx_tot(); ++i) {
                for (int k = 0; k < scfg.nz; ++k) {
                    const double z = static_cast<double>(hs_zs(k, j, i));
                    double th_p = 260.0 + 3.2e-3 * std::min(z, 7500.0) +
                                  4.5 * (1.0 + std::tanh((z - 1500.0) / 100.0));
                    if (z > 7500.0) th_p *= std::exp((phys::g / (phys::cp * 215.0)) * (z - 7500.0));
                    hs_thp(0, k, j, i) = static_cast<Real>(th_p - th_ref_s(z));
                }
                double pip_abv = 0.0;
                hs_pip(0, scfg.nz - 1, j, i) = Real(0.0);
                for (int k = scfg.nz - 2; k >= 0; --k) {
                    const double dzm  = static_cast<double>(hs_zs(k + 1, j, i) - hs_zs(k, j, i));
                    const double thvm = 0.5 * (static_cast<double>(hs_thvb(k, j, i)) +
                                               static_cast<double>(hs_thvb(k + 1, j, i)));
                    const double thvp = 0.5 * (static_cast<double>(hs_thp(0, k, j, i)) +
                                               static_cast<double>(hs_thp(0, k + 1, j, i)));
                    const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                    hs_pip(0, k, j, i) = static_cast<Real>(pipk);
                    pip_abv = pipk;
                }
                for (int k = 1; k < scfg.nz; ++k) {
                    const double s = std::sin(2.0 * phys::pi_num * (i - scfg.ng) / 4.0) *
                                     std::sin(2.0 * phys::pi_num * (j - scfg.ng) / 4.0);
                    hs_w(0, k, j, i) = static_cast<Real>(0.05 * s);
                }
            }
            for (int i = 0; i < scfg.nx_tot() + 1; ++i)
                for (int k = 0; k < scfg.nz; ++k)
                    hs_u(0, k, j, i) = 45.0f;
        }
        Kokkos::deep_copy(sstate.theta_p, hs_thp);
        Kokkos::deep_copy(sstate.pi_p, hs_pip);
        Kokkos::deep_copy(sstate.u, hs_u);
        Kokkos::deep_copy(sstate.w, hs_w);
    }
    Gale3DDycore sdycore(sgrid, sref, smcfg, sgs);
    sdycore.reset_mass_baselines(sstate);
    sdycore.advance(sstate, 60, smcfg.dt);
    Kokkos::fence();
    auto sdiag = echo::io::compute_diagnostics(sgrid, sref, sstate, 0);
    std::cout << std::fixed << std::setprecision(4)
              << "  Part 3 SHB 45K/km+tropo (60x60s): max|w|=" << sdiag.max_abs_w
              << " m/s, max|u|=" << sdiag.max_abs_u << " m/s, helm="
              << std::scientific << std::setprecision(2) << sdycore.last_stats().helm_rel_res << "\n";

    const bool ok_part3 = std::isfinite(sdiag.max_abs_w) &&
                          (sdiag.max_abs_w < 0.05) &&
                          (std::abs(sdiag.max_abs_u - 45.0) < 0.1) &&
                          (sdycore.last_stats().helm_rel_res < 1.0e-5);

    // Part 4: Exact #53 stratospheric 4*dx sheared-jet SISL phase-mismatch regression:
    //         U(z) ramping 10 -> 33.3 m/s (CFL_h = 1.0 at z >= 10 km), nz=60, z_top=20 km,
    //         ray_depth=5 km (undamped stratosphere z=11..15 km), ZERO turbulence & ZERO diff6,
    //         seeded with 0.05 m/s 4*dx w wave for 60 steps (1 h) at dt=60 s, alpha_si=0.55.
    //         (Grew at |lam|=1.174 -> >100 m/s before Robert-1981 SISL; must strictly damp!)
    ModelConfig jcfg = smcfg;
    jcfg.enable_turbulence = false;
    State jstate(scfg);
    {
        auto hj_u  = Kokkos::create_mirror_view(jstate.u);
        auto hj_w  = Kokkos::create_mirror_view(jstate.w);
        auto hj_zs = sgrid.host_z_s();
        for (int j = 0; j < scfg.ny_tot(); ++j) {
            for (int i = 0; i < scfg.nx_tot() + 1; ++i) {
                for (int k = 0; k < scfg.nz; ++k) {
                    const int ic = std::min(i, scfg.nx_tot() - 1);
                    const double z = static_cast<double>(hj_zs(k, j, ic));
                    const double u_jet = 33.333 * std::min(1.0, 0.3 + 0.7 * z / 10000.0);
                    hj_u(0, k, j, i) = static_cast<Real>(u_jet);
                }
            }
            for (int i = 0; i < scfg.nx_tot(); ++i) {
                for (int k = 1; k < scfg.nz; ++k) {
                    const double s4 = std::sin(2.0 * phys::pi_num * (i - scfg.ng) / 4.0);
                    hj_w(0, k, j, i) = static_cast<Real>(0.05 * s4);
                }
            }
        }
        Kokkos::deep_copy(jstate.u, hj_u);
        Kokkos::deep_copy(jstate.w, hj_w);
    }
    Gale3DDycore jdycore(sgrid, sref, jcfg, sgs);
    jdycore.set_diff_6th_factor(0.0);
    jdycore.reset_mass_baselines(jstate);
    jdycore.advance(jstate, 60, jcfg.dt);
    Kokkos::fence();
    auto jdiag = echo::io::compute_diagnostics(sgrid, sref, jstate, 0);
    std::cout << std::fixed << std::setprecision(4)
              << "  Part 4 4dx sheared-jet SISL (0 diff6, 60x60s): max|w|=" << jdiag.max_abs_w
              << " m/s, max|u|=" << jdiag.max_abs_u << " m/s, helm="
              << std::scientific << std::setprecision(2) << jdycore.last_stats().helm_rel_res << "\n";

    const bool ok_part4 = std::isfinite(jdiag.max_abs_w) &&
                          (jdiag.max_abs_w < 0.05) &&
                          (std::abs(jdiag.max_abs_u - 33.333) < 0.1) &&
                          (jdycore.last_stats().helm_rel_res < 1.0e-5);

    // Part 5: Continental LCC map-scale-factor (m in [0.982, 1.094], 18N..69N) conservation &
    //         Helmholtz/PGF/FFSL consistency check (#86 #1).
    GridConfig mcfg_g;
    mcfg_g.nx = 32;
    mcfg_g.ny = 26;
    mcfg_g.nz = 16;
    mcfg_g.dx = 200000.0;
    mcfg_g.dy = 200000.0;
    mcfg_g.z_top = 20000.0;
    mcfg_g.ref_lat = 46.0;
    mcfg_g.ref_lon = -97.0;
    mcfg_g.truelat1 = 35.0;
    mcfg_g.truelat2 = 57.0;
    mcfg_g.enable_map_factors = true;
    mcfg_g.enable_coriolis = true;
    mcfg_g.bc_x = BoundaryType::Periodic;
    mcfg_g.bc_y = BoundaryType::Periodic;
    Grid mgrid(mcfg_g);
    ReferenceState mref(mgrid);
    mref.init_constant_N(mgrid, 300.0, 0.01);
    ModelConfig mmcfg;
    mmcfg.dt = 60.0;
    mmcfg.rayleigh_depth = 4000.0;
    mmcfg.rayleigh_tau = 200.0;
    mmcfg.enable_turbulence = true;
    mmcfg.smag_cs = 0.21;
    mmcfg.enable_microphysics = true;
    mmcfg.enable_p3_ice = false;
    GaleSettings mgs;
    mgs.cheb_outer_iters = 8;
    mgs.n_fast_modes = 8;

    State mstate(mcfg_g);
    Kokkos::deep_copy(mstate.u, Real(20.0));
    Kokkos::deep_copy(mstate.v, Real(10.0));
    // Uniform subsaturated tracer (<= 1e-6 so P3 skips condensation while Step 6 FFSL advects qv everywhere)
    constexpr double qv_const = 5.0e-7;
    Kokkos::deep_copy(mstate.qv, static_cast<Real>(qv_const));
    {
        auto hm_thp = Kokkos::create_mirror_view(mstate.theta_p);
        for (int k = 0; k < mcfg_g.nz; ++k) {
            for (int j = 0; j < mcfg_g.ny; ++j) {
                for (int i = 0; i < mcfg_g.nx; ++i) {
                    const double dx_c = (static_cast<double>(i) - 16.0) / 4.0;
                    const double dy_c = (static_cast<double>(j) - 13.0) / 4.0;
                    const double dz_c = (static_cast<double>(k) - 4.0) / 3.0;
                    hm_thp(0, k, mcfg_g.ng + j, mcfg_g.ng + i) =
                        static_cast<Real>(1.5 * std::exp(-(dx_c * dx_c + dy_c * dy_c + dz_c * dz_c)));
                }
            }
        }
        Kokkos::deep_copy(mstate.theta_p, hm_thp);
    }
    Gale3DDycore mdycore(mgrid, mref, mmcfg, mgs);
    mdycore.import_from_state(mstate);
    mdycore.advance(mstate, 10, mmcfg.dt);
    Kokkos::fence();
    auto mdiag = echo::io::compute_diagnostics(mgrid, mref, mstate, 0);
    auto h_mqv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, mstate.qv);
    double max_qv_rel = 0.0;
    for (int k = 0; k < mcfg_g.nz; ++k) {
        for (int j = 0; j < mcfg_g.ny; ++j) {
            for (int i = 0; i < mcfg_g.nx; ++i) {
                max_qv_rel = std::max(max_qv_rel,
                                      std::abs(static_cast<double>(h_mqv(0, k, mcfg_g.ng + j, mcfg_g.ng + i)) - qv_const) / qv_const);
            }
        }
    }
    const auto& mst = mdycore.last_stats();
    std::cout << std::scientific << std::setprecision(2)
              << "  Part 5 Continental LCC m!=1 (10x60s): dry_drift=" << mst.dry_mass_rel_drift
              << ", wat_drift=" << mst.water_rel_drift
              << ", max|dqv|/qv=" << max_qv_rel
              << ", helm=" << mst.max_helm_rel_res
              << ", max|w|=" << std::fixed << std::setprecision(4) << mdiag.max_abs_w << " m/s\n";

    const bool ok_part5 = std::isfinite(mdiag.max_abs_w) &&
                          (mdiag.max_abs_w < 1.0) &&
                          (mst.dry_mass_rel_drift < 1.0e-12) &&
                          (mst.water_rel_drift < 1.0e-5) &&
                          (max_qv_rel < 1.0e-5) &&
                          (mst.max_helm_rel_res < 1.0e-4);

    // Part 6: Steep 800 m single-cell terrain cliff (40% slope) + 25 m/s cross-cliff jet +
    //         active 2M P3 rain/ice sedimentation (reproduces #105 Lake Ontario cliff mode;
    //         verifies conservative EOS rho_dry_ repair prevents P3 rho_{k+1}/rho_k amplification
    //         while preserving < 1e-13 dry-air and < 1e-5 water conservation!).
    GridConfig ccfg;
    ccfg.nx = 24;
    ccfg.ny = 16;
    ccfg.nz = 24;
    ccfg.dx = 2000.0;
    ccfg.dy = 2000.0;
    ccfg.z_top = 16000.0;
    ccfg.dz_stretch = 1.6;
    ccfg.bc_x = BoundaryType::Periodic;
    ccfg.bc_y = BoundaryType::Periodic;
    Grid cgrid(ccfg);
    {
        auto h_top = Kokkos::create_mirror_view(cgrid.h_topo);
        for (int j = 0; j < ccfg.ny_tot(); ++j) {
            for (int i = 0; i < ccfg.nx_tot(); ++i) {
                const int il = ((i - ccfg.ng) % ccfg.nx + ccfg.nx) % ccfg.nx;
                h_top(j, i) = (il >= 8 && il <= 15) ? Real(800.0) : Real(0.0);
            }
        }
        cgrid.set_terrain(h_top);
    }
    ReferenceState cref(cgrid);
    auto cliff_th = [](double z) {
        return 276.0 + 4.5e-3 * z;
    };
    auto cliff_qv = [](double z) {
        return 0.0045 * std::exp(-z / 2200.0);
    };
    cref.init_from_profile(cgrid, cliff_th, cliff_qv);

    ModelConfig cmcfg;
    cmcfg.dt = 60.0;
    cmcfg.rayleigh_depth = 4000.0;
    cmcfg.rayleigh_tau = 200.0;
    cmcfg.enable_turbulence = true;
    cmcfg.smag_cs = 0.21;
    cmcfg.enable_microphysics = true;
    cmcfg.enable_p3_ice = true;
    cmcfg.p3_nc0 = 1.0e8;
    GaleSettings cgs;
    cgs.cheb_outer_iters = 8;
    cgs.n_fast_modes = 8;

    State cstate(ccfg);
    cstate.init_moisture_from_ref(cref);
    Kokkos::deep_copy(cstate.u, Real(25.0));
    {
        auto h_qr  = Kokkos::create_mirror_view(cstate.qr);
        auto h_nr  = Kokkos::create_mirror_view(cstate.nr);
        auto h_qi  = Kokkos::create_mirror_view(cstate.qi);
        auto h_ni  = Kokkos::create_mirror_view(cstate.ni);
        auto h_qir = Kokkos::create_mirror_view(cstate.qir);
        auto h_bir = Kokkos::create_mirror_view(cstate.bir);
        for (int k = 1; k <= 12; ++k) {
            for (int j = 0; j < ccfg.ny_tot(); ++j) {
                for (int i = 0; i < ccfg.nx_tot(); ++i) {
                    h_qr(0, k, j, i)  = Real(2.0e-3);
                    h_nr(0, k, j, i)  = Real(5.0e3);
                    h_qi(0, k, j, i)  = Real(2.0e-3);
                    h_ni(0, k, j, i)  = Real(5.0e4);
                    h_qir(0, k, j, i) = Real(1.0e-3);
                    h_bir(0, k, j, i) = Real(1.0e-3 / 300.0);
                }
            }
        }
        Kokkos::deep_copy(cstate.qr, h_qr);
        Kokkos::deep_copy(cstate.nr, h_nr);
        Kokkos::deep_copy(cstate.qi, h_qi);
        Kokkos::deep_copy(cstate.ni, h_ni);
        Kokkos::deep_copy(cstate.qir, h_qir);
        Kokkos::deep_copy(cstate.bir, h_bir);
    }
    Gale3DDycore cdycore(cgrid, cref, cmcfg, cgs);
    cdycore.import_from_state(cstate);
    double peak_qr_cliff = 0.0;
    double peak_qi_cliff = 0.0;
    for (int step = 0; step < 30; ++step) {
        cdycore.step(cstate, cmcfg.dt);
        auto cd = echo::io::compute_diagnostics(cgrid, cref, cstate, 0);
        peak_qr_cliff = std::max(peak_qr_cliff, cd.max_qr);
        peak_qi_cliff = std::max(peak_qi_cliff, cd.max_qi);
    }
    Kokkos::fence();
    auto cdiag = echo::io::compute_diagnostics(cgrid, cref, cstate, 0);
    const auto& cst = cdycore.last_stats();
    std::cout << std::fixed << std::setprecision(3)
              << "  Part 6 800m Cliff + P3 (30x60s): peak qr=" << peak_qr_cliff * 1000.0
              << " g/kg, peak qi=" << peak_qi_cliff * 1000.0
              << " g/kg, max|w|=" << cdiag.max_abs_w << " m/s, "
              << std::scientific << std::setprecision(2)
              << "dry_drift=" << cst.dry_mass_rel_drift
              << ", wat_drift=" << cst.water_rel_drift << "\n";

    const bool ok_part6 = std::isfinite(cdiag.max_abs_w) &&
                          (cdiag.max_abs_w < 30.0) &&
                          (peak_qr_cliff < 0.020) &&
                          (peak_qi_cliff < 0.020) &&
                          (cst.dry_mass_rel_drift < 1.0e-13) &&
                          (cst.water_rel_drift < 1.0e-5);

    // Part 7: Geostrophically-balanced Coriolis + Davies East/North rim wind stability (< 1 m/s drift)
    //         AND 500 hPa jet diagnostic underground voiding (-999.0f where p_sfc < 50000 Pa).
    GridConfig dcfg;
    dcfg.nx = 32;
    dcfg.ny = 32;
    dcfg.nz = 20;
    dcfg.dx = 2000.0;
    dcfg.dy = 2000.0;
    dcfg.z_top = 18000.0;
    dcfg.bc_x = BoundaryType::Davies;
    dcfg.bc_y = BoundaryType::Davies;
    dcfg.enable_coriolis = true;
    dcfg.ref_lat = 45.0;
    dcfg.ref_lon = -70.0;

    Grid dgrid(dcfg);
    ReferenceState dref(dgrid);
    dref.init_from_profile(
        dgrid,
        [](double z) { return 280.0 + 4.0e-3 * z; },
        [](double z) { return 0.0020 * std::exp(-z / 2000.0); });

    ModelConfig dmcfg;
    dmcfg.dt = 60.0;
    dmcfg.rayleigh_depth = 4000.0;
    dmcfg.rayleigh_tau = 200.0;
    dmcfg.davies_width = 8;
    dmcfg.davies_tau = 180.0;
    dmcfg.enable_turbulence = true;
    dmcfg.smag_cs = 0.21;

    GaleSettings dgs;
    dgs.cheb_outer_iters = 8;
    dgs.n_fast_modes = 8;

    State dstate(dcfg);
    dstate.init_moisture_from_ref(dref);
    const double u0_rim = 20.0;
    const double v0_rim = 15.0;
    Kokkos::deep_copy(dstate.u, static_cast<Real>(u0_rim));
    Kokkos::deep_copy(dstate.v, static_cast<Real>(v0_rim));
    {
        auto h_cor  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dgrid.coriolis);
        auto h_thb  = dref.host_theta_bar();
        auto h_qvb  = dref.host_qv_bar();
        auto h_pip  = Kokkos::create_mirror_view(dstate.pi_p);
        HostView3D<Real> h_pip_lbc("p7.pip_lbc", dcfg.nz, dcfg.ny_tot(), dcfg.nx_tot());
        const double xc = 0.5 * (dcfg.nx - 1) * dcfg.dx;
        const double yc = 0.5 * (dcfg.ny - 1) * dcfg.dy;
        for (int k = 0; k < dcfg.nz; ++k) {
            for (int j = 0; j < dcfg.ny_tot(); ++j) {
                const double y_m = (j - dcfg.ng) * dcfg.dy - yc;
                for (int i = 0; i < dcfg.nx_tot(); ++i) {
                    const double x_m = (i - dcfg.ng) * dcfg.dx - xc;
                    const double f_c = static_cast<double>(h_cor(j, i));
                    const double thv = static_cast<double>(h_thb(k, j, i)) *
                                       (1.0 + phys::rv_rd_m1 * static_cast<double>(h_qvb(k, j, i)));
                    const Real pip_geo = static_cast<Real>((f_c / (phys::cp * thv)) * (v0_rim * x_m - u0_rim * y_m));
                    h_pip(0, k, j, i) = pip_geo;
                    h_pip_lbc(k, j, i) = pip_geo;
                }
            }
        }
        Kokkos::deep_copy(dstate.pi_p, h_pip);
        dstate.lbc.active = true;
        dstate.lbc.u_tgt.set_constant(static_cast<Real>(u0_rim));
        dstate.lbc.v_tgt.set_constant(static_cast<Real>(v0_rim));
        dstate.lbc.w_tgt.set_constant(Real(0.0));
        dstate.lbc.theta_p_tgt.set_constant(Real(0.0));
        dstate.lbc.pi_p_tgt.copy_from_host("p7.lbc_pip", h_pip_lbc, 12);
        dstate.lbc.qv_tgt.copy_from("p7.lbc_qv", dref.qv_bar, 12);
    }

    Gale3DDycore ddycore(dgrid, dref, dmcfg, dgs);
    ddycore.import_from_state(dstate);
    ddycore.advance(dstate, 20, dmcfg.dt);
    Kokkos::fence();

    auto h_du = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dstate.u);
    auto h_dv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dstate.v);
    double max_east_drift = 0.0;
    double max_north_drift = 0.0;
    for (int k = 0; k < dcfg.nz; ++k) {
        for (int j = 0; j < dcfg.ny; ++j) {
            const int gj = dcfg.ng + j;
            for (int i = dcfg.nx - 2; i < dcfg.nx; ++i) {
                const int gi = dcfg.ng + i;
                const double uc = 0.5 * (static_cast<double>(h_du(0, k, gj, gi)) + static_cast<double>(h_du(0, k, gj, gi + 1)));
                const double vc = 0.5 * (static_cast<double>(h_dv(0, k, gj, gi)) + static_cast<double>(h_dv(0, k, gj + 1, gi)));
                max_east_drift = std::max(max_east_drift, std::max(std::abs(uc - u0_rim), std::abs(vc - v0_rim)));
            }
        }
        for (int j = dcfg.ny - 2; j < dcfg.ny; ++j) {
            const int gj = dcfg.ng + j;
            for (int i = 0; i < dcfg.nx; ++i) {
                const int gi = dcfg.ng + i;
                const double uc = 0.5 * (static_cast<double>(h_du(0, k, gj, gi)) + static_cast<double>(h_du(0, k, gj, gi + 1)));
                const double vc = 0.5 * (static_cast<double>(h_dv(0, k, gj, gi)) + static_cast<double>(h_dv(0, k, gj + 1, gi)));
                max_north_drift = std::max(max_north_drift, std::max(std::abs(uc - u0_rim), std::abs(vc - v0_rim)));
            }
        }
    }

    // 500 hPa jet interpolation + underground -999.0f voiding over 6000 m high plateau
    GridConfig p5cfg;
    p5cfg.nx = 12;
    p5cfg.ny = 8;
    p5cfg.nz = 24;
    p5cfg.dx = 2000.0;
    p5cfg.dy = 2000.0;
    p5cfg.z_top = 16000.0;
    Grid p5grid(p5cfg);
    {
        auto h_top = Kokkos::create_mirror_view(p5grid.h_topo);
        for (int j = 0; j < p5cfg.ny_tot(); ++j) {
            for (int i = 0; i < p5cfg.nx_tot(); ++i) {
                const int il = i - p5cfg.ng;
                h_top(j, i) = (il >= 6) ? Real(6000.0) : Real(0.0);
            }
        }
        p5grid.set_terrain(h_top);
    }
    ReferenceState p5ref(p5grid);
    p5ref.init_from_profile(
        p5grid,
        [](double z) { return 285.0 + 3.5e-3 * z; },
        [](double z) { return 0.002 * std::exp(-z / 2500.0); });
    State p5state(p5cfg);
    p5state.init_moisture_from_ref(p5ref);
    {
        auto h_zs = p5grid.host_z_s();
        auto h_ju = Kokkos::create_mirror_view(p5state.u);
        auto h_jv = Kokkos::create_mirror_view(p5state.v);
        for (int k = 0; k < p5cfg.nz; ++k) {
            for (int j = 0; j < p5cfg.ny_tot(); ++j) {
                for (int i = 0; i < p5cfg.nx_tot(); ++i) {
                    const double z_m = static_cast<double>(h_zs(k, j, i));
                    const Real uv = static_cast<Real>(10.0 + 30.0 * (z_m / 10000.0));
                    const Real vv = static_cast<Real>(-5.0 + 10.0 * (z_m / 10000.0));
                    h_ju(0, k, j, i) = uv;
                    if (i == p5cfg.nx_tot() - 1) h_ju(0, k, j, i + 1) = uv;
                    h_jv(0, k, j, i) = vv;
                    if (j == p5cfg.ny_tot() - 1) h_jv(0, k, j + 1, i) = vv;
                }
            }
        }
        Kokkos::deep_copy(p5state.u, h_ju);
        Kokkos::deep_copy(p5state.v, h_jv);
    }
    echo::ensemble::EnsembleDiagnostics p5diag(p5cfg);
    echo::ensemble::compute_convective_diagnostics(p5grid, p5ref, p5state, p5diag);
    auto h_u500 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, p5diag.u500_mean);
    auto h_v500 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, p5diag.v500_mean);
    bool ok_500_valid = true;
    bool ok_500_void  = true;
    double sample_u500 = 0.0;
    for (int j = 0; j < p5cfg.ny; ++j) {
        for (int i = 0; i < p5cfg.nx; ++i) {
            const float u5 = static_cast<float>(h_u500(p5cfg.ng + j, p5cfg.ng + i));
            const float v5 = static_cast<float>(h_v500(p5cfg.ng + j, p5cfg.ng + i));
            if (i < 6) {
                sample_u500 = u5;
                if (!std::isfinite(u5) || !std::isfinite(v5) || u5 < 18.0f || u5 > 36.0f || v5 < -5.0f || v5 > 8.0f) {
                    ok_500_valid = false;
                }
            } else {
                if (u5 != -999.0f || v5 != -999.0f) {
                    ok_500_void = false;
                }
            }
        }
    }

    // Smith (1984) / Thompson-P3 light/mod/heavy snow dBZ calibration check (low aggregated ni)
    const float dbz_sn_005 = static_cast<float>(echo::ensemble::compute_p3_reflectivity_dbz(
        Real(1.2), Real(0.0), Real(0.0), Real(0.05e-3), Real(0.0), Real(0.0), Real(100.0)));
    const float dbz_sn_020 = static_cast<float>(echo::ensemble::compute_p3_reflectivity_dbz(
        Real(1.2), Real(0.0), Real(0.0), Real(0.20e-3), Real(0.0), Real(0.0), Real(100.0)));
    const float dbz_sn_100 = static_cast<float>(echo::ensemble::compute_p3_reflectivity_dbz(
        Real(1.2), Real(0.0), Real(0.0), Real(1.00e-3), Real(0.0), Real(0.0), Real(100.0)));
    const float dbz_hail   = static_cast<float>(echo::ensemble::compute_p3_reflectivity_dbz(
        Real(1.0), Real(0.0), Real(0.0), Real(5.0e-3), Real(4.5e-3), Real(4.5e-3 / 850.0), Real(50.0)));
    const bool ok_dbz_cal = (dbz_sn_005 >= 5.0f && dbz_sn_005 <= 11.0f) &&
                            (dbz_sn_020 >= 15.0f && dbz_sn_020 <= 21.0f) &&
                            (dbz_sn_100 >= 28.0f && dbz_sn_100 <= 34.0f) &&
                            (dbz_hail >= 50.0f && dbz_hail <= 72.0f);

    std::cout << std::fixed << std::setprecision(4)
              << "  Part 7 Davies Geostrophic Rim (20x60s) & 500hPa Void: east_drift=" << max_east_drift
              << " m/s, north_drift=" << max_north_drift
              << " m/s, u500_sea=" << std::setprecision(2) << sample_u500
              << " m/s, void_6km=" << (ok_500_void ? "OK(-999)" : "FAIL")
              << ", snow_dBZ(0.05/0.2/1.0/hail)=" << std::setprecision(1)
              << dbz_sn_005 << "/" << dbz_sn_020 << "/" << dbz_sn_100 << "/" << dbz_hail << "\n";

    const bool ok_part7 = std::isfinite(max_east_drift) && std::isfinite(max_north_drift) &&
                          (max_east_drift < 1.0) && (max_north_drift < 1.0) &&
                          ok_500_valid && ok_500_void && ok_dbz_cal;

    // Part 8: B6-Gated-BE Stratification-Aware SHB + Terrain-Slip Preservation Mandatory Gate (#198/#200):
    //   (8A) Combined 800 m Cliff (40% slope) + 45 K/km Arctic Inversion + 20 m/s Flow (30x60s, alpha=0.55):
    //        proves w_kin-centered BE damping preserves kinematic terrain slip, max|w| stability,
    //        < 1e-12 dry mass conservation, and zero rho_dry/rho_eos drift at k=0!
    //   (8B) 100 K/km Extreme Super-Inversion (60x60s, 60 levels, 45 m/s jet, 0.05 m/s 4*dx w seed):
    //        proves unconditional A-stability far beyond the legacy 45 K/km floor!
    //   (8C) Convective tropospheric dwk check: gale_shb_n2_floor == 0 and dwk_conv in [1.05, 1.15] (vs 1.92)!
    GridConfig b8cfg;
    b8cfg.nx = 24;
    b8cfg.ny = 16;
    b8cfg.nz = 32;
    b8cfg.dx = 2000.0;
    b8cfg.dy = 2000.0;
    b8cfg.z_top = 16000.0;
    b8cfg.dz_stretch = 2.0;
    b8cfg.bc_x = BoundaryType::Periodic;
    b8cfg.bc_y = BoundaryType::Periodic;
    Grid b8grid(b8cfg);
    {
        auto h_top = Kokkos::create_mirror_view(b8grid.h_topo);
        for (int j = 0; j < b8cfg.ny_tot(); ++j) {
            for (int i = 0; i < b8cfg.nx_tot(); ++i) {
                const int il = ((i - b8cfg.ng) % b8cfg.nx + b8cfg.nx) % b8cfg.nx;
                h_top(j, i) = (il >= 8 && il <= 15) ? Real(800.0) : Real(0.0);
            }
        }
        b8grid.set_terrain(h_top);
    }
    ReferenceState b8ref(b8grid);
    auto b8_th_ref = [](double z) {
        if (z <= 12000.0) return 275.0 + 3.2e-3 * z;
        return (275.0 + 3.2e-3 * 12000.0) * std::exp((phys::g / (phys::cp * 215.0)) * (z - 12000.0));
    };
    b8ref.init_from_profile(b8grid, b8_th_ref, [](double z) { return 0.001 * std::exp(-z / 1500.0); });

    ModelConfig b8mcfg;
    b8mcfg.dt = 60.0;
    b8mcfg.rayleigh_depth = 4000.0;
    b8mcfg.rayleigh_tau = 200.0;
    b8mcfg.enable_turbulence = true;
    b8mcfg.smag_cs = 0.25;
    b8mcfg.enable_microphysics = false;

    GaleSettings b8gs;
    b8gs.alpha_si = 0.55;
    b8gs.cheb_outer_iters = 8;
    b8gs.n_fast_modes = 10;

    State b8state(b8cfg);
    Kokkos::deep_copy(b8state.u, Real(20.0));
    {
        auto h8_thp  = Kokkos::create_mirror_view(b8state.theta_p);
        auto h8_pip  = Kokkos::create_mirror_view(b8state.pi_p);
        auto h8_zs   = b8grid.host_z_s();
        auto h8_thvb = b8ref.host_thetav_bar();
        for (int j = 0; j < b8cfg.ny_tot(); ++j) {
            for (int i = 0; i < b8cfg.nx_tot(); ++i) {
                for (int k = 0; k < b8cfg.nz; ++k) {
                    const double z = static_cast<double>(h8_zs(k, j, i));
                    // 45 K/km Arctic inversion spanning the 800 m cliff altitude (z ~ 600-1000 m!)
                    double th_p = 260.0 + 3.2e-3 * std::min(z, 7500.0) +
                                  4.5 * (1.0 + std::tanh((z - 800.0) / 100.0));
                    if (z > 7500.0) th_p *= std::exp((phys::g / (phys::cp * 215.0)) * (z - 7500.0));
                    h8_thp(0, k, j, i) = static_cast<Real>(th_p - b8_th_ref(z));
                }
                double pip_abv = 0.0;
                h8_pip(0, b8cfg.nz - 1, j, i) = Real(0.0);
                for (int k = b8cfg.nz - 2; k >= 0; --k) {
                    const double dzm  = static_cast<double>(h8_zs(k + 1, j, i) - h8_zs(k, j, i));
                    const double thvm = 0.5 * (static_cast<double>(h8_thvb(k, j, i)) +
                                               static_cast<double>(h8_thvb(k + 1, j, i)));
                    const double thvp = 0.5 * (static_cast<double>(h8_thp(0, k, j, i)) +
                                               static_cast<double>(h8_thp(0, k + 1, j, i)));
                    const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                    h8_pip(0, k, j, i) = static_cast<Real>(pipk);
                    pip_abv = pipk;
                }
            }
        }
        Kokkos::deep_copy(b8state.theta_p, h8_thp);
        Kokkos::deep_copy(b8state.pi_p, h8_pip);
    }
    Gale3DDycore b8dycore(b8grid, b8ref, b8mcfg, b8gs);
    b8dycore.import_from_state(b8state);
    b8dycore.advance(b8state, 30, b8mcfg.dt);
    Kokkos::fence();

    auto b8diag = echo::io::compute_diagnostics(b8grid, b8ref, b8state, 0);
    const auto& b8st = b8dycore.last_stats();
    double min_rho_ratio_b8 = 1.0e9;
    double max_rho_ratio_b8 = 0.0;
    {
        auto h8_rd  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b8dycore.rho_dry());
        auto h8_thp = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b8state.theta_p);
        auto h8_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, b8state.pi_p);
        auto h8_thb = b8ref.host_theta_bar();
        auto h8_pib = b8ref.host_pi_bar();
        for (int k = 0; k < b8cfg.nz; ++k) {
            for (int j = 0; j < b8cfg.ny; ++j) {
                const int gj = b8cfg.ng + j;
                for (int i = 0; i < b8cfg.nx; ++i) {
                    const int gi = b8cfg.ng + i;
                    const double th_tot = static_cast<double>(h8_thb(k, gj, gi) + h8_thp(0, k, gj, gi));
                    const double pi_tot = std::max(0.05, static_cast<double>(h8_pib(k, gj, gi) + h8_pip(0, k, gj, gi)));
                    const double r_eos  = (phys::p0 / phys::Rd) * std::pow(pi_tot, phys::cv_Rd) / std::max(100.0, th_tot);
                    const double eta    = h8_rd(0, k, j, i) / r_eos;
                    min_rho_ratio_b8 = std::min(min_rho_ratio_b8, eta);
                    max_rho_ratio_b8 = std::max(max_rho_ratio_b8, eta);
                }
            }
        }
    }

    // (8B) 100 K/km Extreme Super-Inversion (+20 K over 200 m) + 7.5 km tropopause + 45 m/s jet (75x60s)
    //      Advances 75 steps past the step-30 nonlinear adjustment beat (~0.016..0.058 m/s around step 57-62
    //      even at 2e-8 Helmholtz) to verify strict A-stable decay to << 0.05 m/s!
    State s100_state(scfg);
    {
        auto hs_thp  = Kokkos::create_mirror_view(s100_state.theta_p);
        auto hs_pip  = Kokkos::create_mirror_view(s100_state.pi_p);
        auto hs_u    = Kokkos::create_mirror_view(s100_state.u);
        auto hs_w    = Kokkos::create_mirror_view(s100_state.w);
        auto hs_zs   = sgrid.host_z_s();
        auto hs_thvb = sref.host_thetav_bar();
        for (int j = 0; j < scfg.ny_tot(); ++j) {
            for (int i = 0; i < scfg.nx_tot(); ++i) {
                for (int k = 0; k < scfg.nz; ++k) {
                    const double z = static_cast<double>(hs_zs(k, j, i));
                    double th_p = 260.0 + 3.2e-3 * std::min(z, 7500.0) +
                                  10.0 * (1.0 + std::tanh((z - 1500.0) / 100.0));
                    if (z > 7500.0) th_p *= std::exp((phys::g / (phys::cp * 215.0)) * (z - 7500.0));
                    hs_thp(0, k, j, i) = static_cast<Real>(th_p - th_ref_s(z));
                }
                double pip_abv = 0.0;
                hs_pip(0, scfg.nz - 1, j, i) = Real(0.0);
                for (int k = scfg.nz - 2; k >= 0; --k) {
                    const double dzm  = static_cast<double>(hs_zs(k + 1, j, i) - hs_zs(k, j, i));
                    const double thvm = 0.5 * (static_cast<double>(hs_thvb(k, j, i)) +
                                               static_cast<double>(hs_thvb(k + 1, j, i)));
                    const double thvp = 0.5 * (static_cast<double>(hs_thp(0, k, j, i)) +
                                               static_cast<double>(hs_thp(0, k + 1, j, i)));
                    const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                    hs_pip(0, k, j, i) = static_cast<Real>(pipk);
                    pip_abv = pipk;
                }
                for (int k = 1; k < scfg.nz; ++k) {
                    const double s = std::sin(2.0 * phys::pi_num * (i - scfg.ng) / 4.0) *
                                     std::sin(2.0 * phys::pi_num * (j - scfg.ng) / 4.0);
                    hs_w(0, k, j, i) = static_cast<Real>(0.05 * s);
                }
            }
            for (int i = 0; i < scfg.nx_tot() + 1; ++i)
                for (int k = 0; k < scfg.nz; ++k)
                    hs_u(0, k, j, i) = 45.0f;
        }
        Kokkos::deep_copy(s100_state.theta_p, hs_thp);
        Kokkos::deep_copy(s100_state.pi_p, hs_pip);
        Kokkos::deep_copy(s100_state.u, hs_u);
        Kokkos::deep_copy(s100_state.w, hs_w);
    }
    Gale3DDycore s100_dycore(sgrid, sref, smcfg, sgs);
    s100_dycore.reset_mass_baselines(s100_state);
    s100_dycore.advance(s100_state, 150, smcfg.dt);
    Kokkos::fence();
    auto s100_diag = echo::io::compute_diagnostics(sgrid, sref, s100_state, 0);

    // (8C) Verify zero SHB floor & physical convective tropospheric dwk in [1.05, 1.15] (vs 1.92)
    const double n2_fl_60 = gale_shb_n2_floor(60.0, 0.55);
    const double adt_conv = 0.55 * 60.0;
    const double n2_conv  = (phys::g / 290.0) * 3.2e-3;
    const double dwk_conv = 1.0 + adt_conv * adt_conv * std::max(n2_fl_60, n2_conv);

    std::cout << std::fixed << std::setprecision(4)
              << "  Part 8 B6-Gated-BE Cliff+45K/km+20m/s (30x60s): max|w|=" << b8diag.max_abs_w
              << " m/s, rho/eos=[" << std::setprecision(3) << min_rho_ratio_b8 << "," << max_rho_ratio_b8 << "], "
              << std::scientific << std::setprecision(2)
              << "dry_drift=" << b8st.dry_mass_rel_drift
              << ", helm=" << b8st.max_helm_rel_res
              << " | 100K/km(150x60s) max|w|=" << std::fixed << std::setprecision(4) << s100_diag.max_abs_w
              << " m/s | dwk_conv=" << std::setprecision(3) << dwk_conv << "\n";

    const bool ok_part8 = std::isfinite(b8diag.max_abs_w) &&
                          (b8diag.max_abs_w < 15.0) &&
                          (b8st.dry_mass_rel_drift < 1.0e-12) &&
                          (b8st.max_helm_rel_res < 3.0e-4) &&
                          (min_rho_ratio_b8 >= 0.65 && max_rho_ratio_b8 <= 1.85) &&
                          std::isfinite(s100_diag.max_abs_w) &&
                          (s100_diag.max_abs_w < 0.05) &&
                          (n2_fl_60 == 0.0) &&
                          (dwk_conv >= 1.05 && dwk_conv <= 1.15);

    // Part 9: 5,000 m Steep Rockies + 45 K/km Arctic Inversion + 60 m/s Jet (Continental z_top=32 km,
    //         nz=60, dz_stretch=2.2, LCC m!=1, dt=60 s, alpha=0.55, 20 steps):
    //         Proves tropopause-shift-equilibrated wv_g2 (dw_prec=min(dw_col, dw_flat)) + continuous
    //         degree-8 steep-terrain Chebyshev keeps lmax < 1.25 and helm <= 2.5e-4 (vs 5.3e-4..1.0e-3
    //         unfixed) with exact < 1e-12 dry-air conservation and rock-solid w stability!
    GridConfig r9cfg;
    r9cfg.nx = 48;
    r9cfg.ny = 48;
    r9cfg.nz = 60;
    r9cfg.dx = 2000.0;
    r9cfg.dy = 2000.0;
    r9cfg.z_top = 32000.0;
    r9cfg.dz_stretch = 2.2;
    r9cfg.bc_x = BoundaryType::Periodic;
    r9cfg.bc_y = BoundaryType::Periodic;
    r9cfg.enable_map_factors = true;
    r9cfg.ref_lat = 46.0;
    r9cfg.ref_lon = -97.0;
    r9cfg.truelat1 = 35.0;
    r9cfg.truelat2 = 57.0;

    Grid r9grid(r9cfg);
    {
        auto h_top = Kokkos::create_mirror_view(r9grid.h_topo);
        const double xc = 0.5 * r9cfg.nx * r9cfg.dx;
        const double yc = 0.5 * r9cfg.ny * r9cfg.dy;
        for (int j = 0; j < r9cfg.ny_tot(); ++j) {
            const double y = (j - r9cfg.ng + 0.5) * r9cfg.dy - yc;
            for (int i = 0; i < r9cfg.nx_tot(); ++i) {
                const double x = (i - r9cfg.ng + 0.5) * r9cfg.dx - xc;
                const double r2 = (x * x) / (16000.0 * 16000.0) + (y * y) / (22000.0 * 22000.0);
                double h = 4991.0 / (1.0 + r2);
                h = std::max(0.0, h + 250.0 * std::exp(-r2 * 0.4) *
                                          std::cos(2.0 * phys::pi_num * x / 10000.0) *
                                          std::cos(2.0 * phys::pi_num * y / 14000.0));
                h_top(j, i) = static_cast<Real>(h);
            }
        }
        r9grid.set_terrain(h_top);
    }
    ReferenceState r9ref(r9grid);
    r9ref.init_from_profile(r9grid, b8_th_ref, [](double z) { return 0.002 * std::exp(-z / 2000.0); });

    ModelConfig r9mcfg;
    r9mcfg.dt = 60.0;
    r9mcfg.rayleigh_depth = 6000.0;
    r9mcfg.rayleigh_tau = 300.0;
    r9mcfg.enable_turbulence = true;
    r9mcfg.smag_cs = 0.25;
    r9mcfg.enable_microphysics = false;

    GaleSettings r9gs;
    r9gs.alpha_si = 0.55;
    r9gs.cheb_outer_iters = 8;
    r9gs.n_fast_modes = 15;
    r9gs.cheb_local_sweeps = 6;

    State r9state(r9cfg);
    {
        auto h9_thp  = Kokkos::create_mirror_view(r9state.theta_p);
        auto h9_pip  = Kokkos::create_mirror_view(r9state.pi_p);
        auto h9_u    = Kokkos::create_mirror_view(r9state.u);
        auto h9_zs   = r9grid.host_z_s();
        auto h9_thvb = r9ref.host_thetav_bar();
        for (int j = 0; j < r9cfg.ny_tot(); ++j) {
            for (int i = 0; i < r9cfg.nx_tot(); ++i) {
                for (int k = 0; k < r9cfg.nz; ++k) {
                    const double z = static_cast<double>(h9_zs(k, j, i));
                    double th_p = 260.0 + 3.2e-3 * std::min(z, 7500.0) +
                                  4.5 * (1.0 + std::tanh((z - 1500.0) / 100.0));
                    if (z > 7500.0) th_p *= std::exp((phys::g / (phys::cp * 215.0)) * (z - 7500.0));
                    h9_thp(0, k, j, i) = static_cast<Real>(th_p - b8_th_ref(z));
                }
                double pip_abv = 0.0;
                h9_pip(0, r9cfg.nz - 1, j, i) = Real(0.0);
                for (int k = r9cfg.nz - 2; k >= 0; --k) {
                    const double dzm  = static_cast<double>(h9_zs(k + 1, j, i) - h9_zs(k, j, i));
                    const double thvm = 0.5 * (static_cast<double>(h9_thvb(k, j, i)) +
                                               static_cast<double>(h9_thvb(k + 1, j, i)));
                    const double thvp = 0.5 * (static_cast<double>(h9_thp(0, k, j, i)) +
                                               static_cast<double>(h9_thp(0, k + 1, j, i)));
                    const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                    h9_pip(0, k, j, i) = static_cast<Real>(pipk);
                    pip_abv = pipk;
                }
            }
            for (int i = 0; i < r9cfg.nx_tot() + 1; ++i) {
                for (int k = 0; k < r9cfg.nz; ++k) {
                    const int ic = std::min(i, r9cfg.nx_tot() - 1);
                    const double z = static_cast<double>(h9_zs(k, j, ic));
                    h9_u(0, k, j, i) = static_cast<Real>(10.0 + 50.0 * std::min(1.0, z / 10000.0));
                }
            }
        }
        Kokkos::deep_copy(r9state.theta_p, h9_thp);
        Kokkos::deep_copy(r9state.pi_p, h9_pip);
        Kokkos::deep_copy(r9state.u, h9_u);
    }

    Gale3DDycore r9dycore(r9grid, r9ref, r9mcfg, r9gs);
    r9dycore.set_diag_interval(1);
    r9dycore.import_from_state(r9state);
    const double r9_lmin = r9dycore.helmholtz().cheb_lmin;
    const double r9_lmax = r9dycore.helmholtz().cheb_lmax;
    double r9_helm_step1 = 0.0;
    for (int s = 1; s <= 20; ++s) {
        r9dycore.step(r9state, r9mcfg.dt);
        if (s == 1) r9_helm_step1 = r9dycore.last_stats().helm_rel_res;
    }
    Kokkos::fence();
    auto r9diag = echo::io::compute_diagnostics(r9grid, r9ref, r9state, 0);
    const auto& r9st = r9dycore.last_stats();

    std::cout << std::fixed << std::setprecision(3)
              << "  Part 9 5000m Rockies+45K/km+60m/s (20x60s): spec=[" << r9_lmin << "," << r9_lmax
              << "] kappa=" << std::setprecision(2) << (r9_lmax / r9_lmin)
              << ", helm(s1/s20)=" << std::scientific << std::setprecision(2)
              << r9_helm_step1 << "/" << r9st.helm_rel_res
              << ", max|w|=" << std::fixed << std::setprecision(3) << r9diag.max_abs_w
              << " m/s, dry_drift=" << std::scientific << std::setprecision(2) << r9st.dry_mass_rel_drift << "\n";

    const bool ok_part9 = (r9_lmax < 1.25) &&
                          (r9_helm_step1 < 3.0e-4) &&
                          (r9st.helm_rel_res < 2.5e-4) &&
                          std::isfinite(r9diag.max_abs_w) &&
                          (r9diag.max_abs_w < 30.0) &&
                          (r9st.dry_mass_rel_drift < 1.0e-12);

    // Part 10: HELM-1 + S-2 NaN-Propagation & Steep-Terrain iters=2 Sentinel Guard:
    //   - Proves norm3d() and solve_fused_chebyshev() return NaN (NEVER silent 0.0!) on non-finite rhs.
    //   - Proves steep-terrain (kappa > 2.2) n_iters=2 never reads uninitialized x_out.
    bool ok_part10 = false;
    {
        const auto& h9 = r9dycore.helmholtz();
        GaleView3D<double> rhs10("p10.rhs", r9cfg.ny, r9cfg.nx, r9cfg.nz);
        GaleView3D<double> x10("p10.x", r9cfg.ny, r9cfg.nx, r9cfg.nz);
        auto hr10 = Kokkos::create_mirror_view(rhs10);
        for (int j = 0; j < r9cfg.ny; ++j)
            for (int i = 0; i < r9cfg.nx; ++i)
                for (int k = 0; k < r9cfg.nz; ++k)
                    hr10(j, i, k) = std::sin(0.25 * (i + 1)) * std::cos(0.2 * (j + 1)) * (1.0 + 0.1 * k);
        Kokkos::deep_copy(rhs10, hr10);
        Kokkos::deep_copy(x10, 1.0e9);
        const double res_it2 = h9.solve_fused_chebyshev(rhs10, x10, 2, true, true);

        hr10(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
        Kokkos::deep_copy(rhs10, hr10);
        const double n_nan   = h9.norm3d(rhs10);
        const double res_nan = h9.solve_fused_chebyshev(rhs10, x10, 8, true, true);

        ok_part10 = std::isfinite(res_it2) && (res_it2 < 0.5) &&
                    std::isnan(n_nan) && std::isnan(res_nan);
        std::cout << "  Part 10 HELM-1/S-2 NaN & iters=2 guard: iters2_res=" << std::scientific << std::setprecision(2)
                  << res_it2 << ", norm3d(NaN)=" << (std::isnan(n_nan) ? "NaN(OK)" : "FAIL")
                  << ", solve(NaN)=" << (std::isnan(res_nan) ? "NaN(OK)" : "FAIL") << "\n";
    }

    // Part 11: HELM-2 LCC Map-Scale Factor m^2 Parity on Local Chebyshev Modes (m = 1.0937, 1.20):
    //   - Proves m^2-scaled local Chebyshev eliminates the +0.11..+0.25 upper eigenvalue outlier
    //     on Continental/wide LCC domains (res <= 4e-8 vs 1.3e-6 without m^2!).
    bool ok_part11 = true;
    double p11_lmax_109 = 0.0, p11_res_109 = 0.0, p11_lmax_120 = 0.0, p11_res_120 = 0.0;
    {
        for (double m_val : {1.0937, 1.20}) {
            GridConfig mcfg11;
            mcfg11.nx = 32;
            mcfg11.ny = 32;
            mcfg11.nz = 60;
            mcfg11.dx = 2000.0;
            mcfg11.dy = 2000.0;
            mcfg11.z_top = 32000.0;
            mcfg11.dz_stretch = 2.2;
            mcfg11.bc_x = BoundaryType::Periodic;
            mcfg11.bc_y = BoundaryType::Periodic;
            mcfg11.enable_map_factors = true;
            Grid g11(mcfg11);
            Kokkos::deep_copy(g11.msf, static_cast<Real>(m_val));
            ReferenceState ref11(g11);
            ref11.init_from_profile(g11, b8_th_ref, [](double z) { return 0.002 * std::exp(-z / 2000.0); });

            GaleSettings gs11;
            gs11.alpha_si = 0.55;
            gs11.cheb_outer_iters = 8;
            gs11.n_fast_modes = 15;
            gs11.cheb_local_sweeps = 6;
            Gale3DHelmholtz h11;
            h11.init_from_echo_grid(g11, ref11, 60.0, 6000.0, 300.0, gs11);

            double lmin11 = 0.0, lmax11 = 0.0;
            h11.estimate_preconditioned_spectrum(lmin11, lmax11, 24, false);
            const double pad11 = std::max(0.02, 0.06 * (lmax11 - lmin11));
            h11.cheb_lmin = std::max(0.05, lmin11 - pad11);
            h11.cheb_lmax = lmax11 + pad11;

            GaleView3D<double> rhs11("p11.rhs", mcfg11.ny, mcfg11.nx, mcfg11.nz);
            GaleView3D<double> x11("p11.x", mcfg11.ny, mcfg11.nx, mcfg11.nz);
            auto hr11 = Kokkos::create_mirror_view(rhs11);
            for (int j = 0; j < mcfg11.ny; ++j)
                for (int i = 0; i < mcfg11.nx; ++i)
                    for (int k = 0; k < mcfg11.nz; ++k) {
                        uint64_t hh = (static_cast<uint64_t>(j) * 73856093ULL) ^
                                      (static_cast<uint64_t>(i) * 19349663ULL) ^
                                      (static_cast<uint64_t>(k) * 83492791ULL);
                        hr11(j, i, k) = static_cast<double>(hh & 0xffffu) / 32768.0 - 1.0;
                    }
            Kokkos::deep_copy(rhs11, hr11);
            const double res_mix = h11.solve_fused_chebyshev(rhs11, x11, 8, true, true);
            const double res_f64 = h11.solve_fused_chebyshev(rhs11, x11, 8, false, true);
            if (m_val < 1.15) {
                p11_lmax_109 = lmax11;
                p11_res_109  = std::max(res_mix, res_f64);
            } else {
                p11_lmax_120 = lmax11;
                p11_res_120  = std::max(res_mix, res_f64);
            }
            if (!(lmax11 < 1.03 && res_mix < 1.0e-7 && res_f64 < 6.0e-8)) ok_part11 = false;
        }
        std::cout << std::fixed << std::setprecision(4)
                  << "  Part 11 HELM-2 LCC m^2 Local Cheb: m=1.0937 lmax=" << p11_lmax_109
                  << " res=" << std::scientific << std::setprecision(2) << p11_res_109
                  << " | m=1.20 lmax=" << std::fixed << std::setprecision(4) << p11_lmax_120
                  << " res=" << std::scientific << std::setprecision(2) << p11_res_120 << "\n";
    }

    // Part 12: S-4 / DYN-1 Steep 2,400 m Coastal Mountain Inside w_dav=12 Davies Rim (150 x 60 s):
    //   - Reproduces Continental Step-121 rim shock if dist_rim=4..11 relaxes w -> 0 instead of w_kin.
    //   - Verifies 150 steps stay rock-solid across dist_rim=0..11 with bounded max|w|, max|u|, helm, dry_drift.
    bool ok_part12 = false;
    {
        GridConfig d12cfg;
        d12cfg.nx = 36;
        d12cfg.ny = 36;
        d12cfg.nz = 36;
        d12cfg.dx = 2000.0;
        d12cfg.dy = 2000.0;
        d12cfg.z_top = 24000.0;
        d12cfg.dz_stretch = 2.0;
        d12cfg.bc_x = BoundaryType::Davies;
        d12cfg.bc_y = BoundaryType::Davies;
        d12cfg.enable_map_factors = true;
        d12cfg.ref_lat = 46.0;
        d12cfg.ref_lon = -97.0;
        d12cfg.truelat1 = 35.0;
        d12cfg.truelat2 = 57.0;
        Grid d12grid(d12cfg);
        {
            auto h_top = Kokkos::create_mirror_view(d12grid.h_topo);
            for (int j = 0; j < d12cfg.ny_tot(); ++j) {
                const int jl = j - d12cfg.ng;
                for (int i = 0; i < d12cfg.nx_tot(); ++i) {
                    const int il = i - d12cfg.ng;
                    // Steep 2,400 m coastal massif centered at (il=6, jl=18) squarely inside dist_rim=4..11!
                    const double dx_c = (il - 6.0) * d12cfg.dx;
                    const double dy_c = (jl - 18.0) * d12cfg.dy;
                    const double r2_c = (dx_c * dx_c) / (4500.0 * 4500.0) + (dy_c * dy_c) / (7000.0 * 7000.0);
                    const double h_coast = 2400.0 * std::exp(-r2_c);
                    // Interior 3,200 m peak at center (18, 18)
                    const double dx_i = (il - 18.0) * d12cfg.dx;
                    const double dy_i = (jl - 18.0) * d12cfg.dy;
                    const double r2_i = (dx_i * dx_i) / (8000.0 * 8000.0) + (dy_i * dy_i) / (8000.0 * 8000.0);
                    const double h_int = 3200.0 * std::exp(-r2_i);
                    const double h = std::max(h_coast, h_int);
                    h_top(j, i) = static_cast<Real>((h > 1.0) ? h : 0.0);
                }
            }
            d12grid.set_terrain(h_top);
        }
        ReferenceState d12ref(d12grid);
        d12ref.init_from_profile(d12grid, b8_th_ref, [](double z) { return 0.002 * std::exp(-z / 2000.0); });

        ModelConfig d12mcfg;
        d12mcfg.dt = 60.0;
        d12mcfg.rayleigh_depth = 5000.0;
        d12mcfg.rayleigh_tau = 300.0;
        d12mcfg.enable_turbulence = true;
        d12mcfg.smag_cs = 0.20;
        d12mcfg.enable_microphysics = false;

        GaleSettings d12gs;
        d12gs.alpha_si = 0.55;
        d12gs.cheb_outer_iters = 8;
        d12gs.n_fast_modes = 12;
        d12gs.cheb_local_sweeps = 6;

        State d12state(d12cfg);
        {
            auto h_u   = Kokkos::create_mirror_view(d12state.u);
            auto h_thp = Kokkos::create_mirror_view(d12state.theta_p);
            auto h_pip = Kokkos::create_mirror_view(d12state.pi_p);
            auto h_zs  = d12grid.host_z_s();
            auto h_thv = d12ref.host_thetav_bar();
            auto h_ulbc   = Kokkos::View<Real***, Kokkos::LayoutRight, HostMemSpace>("p12.ulbc", d12cfg.nz, d12cfg.ny_tot(), d12cfg.nx_tot() + 1);
            auto h_thlbc  = Kokkos::View<Real***, Kokkos::LayoutRight, HostMemSpace>("p12.thlbc", d12cfg.nz, d12cfg.ny_tot(), d12cfg.nx_tot());
            auto h_piplbc = Kokkos::View<Real***, Kokkos::LayoutRight, HostMemSpace>("p12.piplbc", d12cfg.nz, d12cfg.ny_tot(), d12cfg.nx_tot());
            for (int j = 0; j < d12cfg.ny_tot(); ++j) {
                for (int i = 0; i < d12cfg.nx_tot(); ++i) {
                    for (int k = 0; k < d12cfg.nz; ++k) {
                        const double z = static_cast<double>(h_zs(k, j, i));
                        double th_p = 260.0 + 3.2e-3 * std::min(z, 7500.0) +
                                      4.5 * (1.0 + std::tanh((z - 1500.0) / 100.0));
                        if (z > 7500.0) th_p *= std::exp((phys::g / (phys::cp * 215.0)) * (z - 7500.0));
                        const Real dth = static_cast<Real>(th_p - b8_th_ref(z));
                        h_thp(0, k, j, i) = dth;
                        h_thlbc(k, j, i)  = dth;
                    }
                    double pip_abv = 0.0;
                    h_pip(0, d12cfg.nz - 1, j, i) = Real(0.0);
                    h_piplbc(d12cfg.nz - 1, j, i) = Real(0.0);
                    for (int k = d12cfg.nz - 2; k >= 0; --k) {
                        const double dzm  = static_cast<double>(h_zs(k + 1, j, i) - h_zs(k, j, i));
                        const double thvm = 0.5 * (static_cast<double>(h_thv(k, j, i)) + static_cast<double>(h_thv(k + 1, j, i)));
                        const double thvp = 0.5 * (static_cast<double>(h_thp(0, k, j, i)) + static_cast<double>(h_thp(0, k + 1, j, i)));
                        const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                        h_pip(0, k, j, i) = static_cast<Real>(pipk);
                        h_piplbc(k, j, i) = static_cast<Real>(pipk);
                        pip_abv = pipk;
                    }
                }
                for (int i = 0; i < d12cfg.nx_tot() + 1; ++i) {
                    const int ic = std::min(i, d12cfg.nx_tot() - 1);
                    for (int k = 0; k < d12cfg.nz; ++k) {
                        const double z = static_cast<double>(h_zs(k, j, ic));
                        const Real uv  = static_cast<Real>(20.0 + 40.0 * std::min(1.0, z / 10000.0));
                        h_u(0, k, j, i) = uv;
                        h_ulbc(k, j, i) = uv;
                    }
                }
            }
            Kokkos::deep_copy(d12state.u, h_u);
            Kokkos::deep_copy(d12state.theta_p, h_thp);
            Kokkos::deep_copy(d12state.pi_p, h_pip);
            d12state.lbc.active = true;
            d12state.lbc.u_tgt.copy_from_host("p12.lbc_u", h_ulbc, 12);
            d12state.lbc.v_tgt.set_constant(Real(0.0));
            d12state.lbc.w_tgt.set_constant(Real(0.0));
            d12state.lbc.theta_p_tgt.copy_from_host("p12.lbc_thp", h_thlbc, 12);
            d12state.lbc.pi_p_tgt.copy_from_host("p12.lbc_pip", h_piplbc, 12);
            d12state.lbc.qv_tgt.copy_from("p12.lbc_qv", d12ref.qv_bar, 12);
        }

        Gale3DDycore d12dycore(d12grid, d12ref, d12mcfg, d12gs);
        d12dycore.set_diag_interval(30);
        d12dycore.import_from_state(d12state);
        d12dycore.advance(d12state, 150, d12mcfg.dt);
        Kokkos::fence();

        auto d12diag = echo::io::compute_diagnostics(d12grid, d12ref, d12state, 0);
        const auto& d12st = d12dycore.last_stats();
        ok_part12 = std::isfinite(d12diag.max_abs_w) && (d12diag.max_abs_w < 25.0) &&
                    std::isfinite(d12diag.max_abs_u) && (d12diag.max_abs_u < 100.0) &&
                    std::isfinite(d12st.helm_rel_res) && (d12st.helm_rel_res < 3.0e-4) &&
                    std::isfinite(d12st.dry_mass_rel_drift);
        std::cout << std::fixed << std::setprecision(2)
                  << "  Part 12 S-4/DYN-1 Coastal 2400m Davies Rim (150x60s): max|w|=" << d12diag.max_abs_w
                  << " m/s, max|u|=" << d12diag.max_abs_u
                  << " m/s, helm=" << std::scientific << std::setprecision(2) << d12st.helm_rel_res
                  << ", dry_drift=" << d12st.dry_mass_rel_drift << "\n";
    }

    // Part 13: DYN-3 Translating Diabatic Bubble Galilean Co-Location Check (U=0 vs U=20 m/s, 5x60s):
    //   - Supersaturated moist bubble triggers P3 latent heating + dphi_diab_ coupling at dt=60s.
    //   - Verifies Lagrangian dphi_diab_ advection maintains Galilean pi' parity & exact dry conservation.
    bool ok_part13 = false;
    {
        auto run_diab_bubble = [&](double u_bg, double& dry_drift_out, std::vector<double>& pip_mid_out) {
            GridConfig c13;
            c13.nx = 32;
            c13.ny = 12;
            c13.nz = 24;
            c13.dx = 2000.0;
            c13.dy = 2000.0;
            c13.z_top = 16000.0;
            c13.dz_stretch = 1.6;
            c13.bc_x = BoundaryType::Periodic;
            c13.bc_y = BoundaryType::Periodic;
            Grid g13(c13);
            ReferenceState ref13(g13);
            ref13.init_from_profile(
                g13,
                [](double z) { return 300.0 + 3.0e-3 * z; },
                [](double z) { return 0.014 * std::exp(-z / 2500.0); });

            ModelConfig mc13;
            mc13.dt = 60.0;
            mc13.enable_turbulence = true;
            mc13.smag_cs = 0.20;
            mc13.enable_microphysics = true;
            mc13.enable_pbl_tke = false;
            mc13.enable_surface = false;
            mc13.enable_radiation = false;

            GaleSettings gs13;
            gs13.alpha_si = 0.55;
            gs13.cheb_outer_iters = 8;
            gs13.n_fast_modes = 10;

            State st13(c13);
            st13.init_moisture_from_ref(ref13);
            Kokkos::deep_copy(st13.u, static_cast<Real>(u_bg));
            {
                auto h_thp = Kokkos::create_mirror_view(st13.theta_p);
                auto h_qv  = Kokkos::create_mirror_view(st13.qv);
                auto h_zs  = g13.host_z_s();
                Kokkos::deep_copy(h_qv, st13.qv);
                const double xc = 16.0 * c13.dx;
                for (int j = 0; j < c13.ny_tot(); ++j) {
                    for (int i = 0; i < c13.nx_tot(); ++i) {
                        const double x = (i - c13.ng + 0.5) * c13.dx;
                        double ddx = x - xc;
                        const double Lx = c13.nx * c13.dx;
                        if (ddx > 0.5 * Lx) ddx -= Lx;
                        if (ddx < -0.5 * Lx) ddx += Lx;
                        for (int k = 0; k < c13.nz; ++k) {
                            const double z = static_cast<double>(h_zs(k, j, i));
                            const double r2 = (ddx * ddx) / (6000.0 * 6000.0) +
                                              ((z - 3000.0) * (z - 3000.0)) / (1800.0 * 1800.0);
                            if (r2 < 4.0) {
                                const double env = std::exp(-r2);
                                h_thp(0, k, j, i) = static_cast<Real>(2.0 * env);
                                h_qv(0, k, j, i)  = static_cast<Real>(static_cast<double>(h_qv(0, k, j, i)) + 0.006 * env);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(st13.theta_p, h_thp);
                Kokkos::deep_copy(st13.qv, h_qv);
            }
            Gale3DDycore dyc13(g13, ref13, mc13, gs13);
            dyc13.set_diag_interval(1);
            dyc13.import_from_state(st13);
            dyc13.advance(st13, 5, mc13.dt);
            Kokkos::fence();
            dry_drift_out = dyc13.last_stats().dry_mass_rel_drift;

            auto h_pip = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st13.pi_p);
            pip_mid_out.resize(static_cast<size_t>(c13.nz) * static_cast<size_t>(c13.nx));
            const int j_mid = c13.ng + c13.ny / 2;
            for (int k = 0; k < c13.nz; ++k)
                for (int i = 0; i < c13.nx; ++i)
                    pip_mid_out[static_cast<size_t>(k) * c13.nx + i] = static_cast<double>(h_pip(0, k, j_mid, c13.ng + i));
        };

        double dd0 = 0.0, dd20 = 0.0;
        std::vector<double> pip0, pip20;
        // U = 20 m/s over 5 x 60 s = 6000 m = exact 3-cell shift (dx = 2000 m)!
        run_diab_bubble(0.0, dd0, pip0);
        run_diab_bubble(20.0, dd20, pip20);
        double num = 0.0, den = 0.0;
        constexpr int nx13 = 32, nz13 = 24, shift_i = 3;
        for (int k = 0; k < nz13; ++k) {
            for (int i = 0; i < nx13; ++i) {
                const int i_sh = (i + shift_i) % nx13;
                const double p0 = pip0[static_cast<size_t>(k) * nx13 + i];
                const double p1 = pip20[static_cast<size_t>(k) * nx13 + i_sh];
                const double df = p1 - p0;
                num += df * df;
                den += p0 * p0;
            }
        }
        const double gal_err = std::sqrt(num / std::max(1.0e-30, den));
        ok_part13 = std::isfinite(gal_err) && (gal_err < 0.25) &&
                    (dd0 < 1.0e-12) && (dd20 < 1.0e-12);
        std::cout << std::fixed << std::setprecision(4)
                  << "  Part 13 DYN-3 Translating Diabatic Bubble (U=0 vs 20 m/s, 5x60s): pi'_rel_err=" << gal_err
                  << ", dry_drift=" << std::scientific << std::setprecision(2) << std::max(dd0, dd20) << "\n";
    }

    // Part 14: Phase B1 Clean Post-Physics 2nd-Order AB2 Horizontal Trajectories
    //   - Translating balanced Lamb-Oseen cyclone (U_bg=20 m/s, V_max=20 m/s, R=14 km, alpha_si=0.50, T=480 s):
    //     proves AB2 reduces dt=60s trajectory error vs Euler, lifts temporal convergence order, preserves
    //     dry mass (<1e-12), auto-disables to 0 B when ab2_max_vram_gib=0.0 (bit-identical to OFF), and
    //     resets history cleanly in import_from_state().
    bool ok_part14 = false;
    {
        GridConfig c14;
        c14.nx = 48; c14.ny = 48; c14.nz = 4; c14.ng = 3; c14.n_ens = 1;
        c14.dx = 2000.0; c14.dy = 2000.0; c14.z_top = 4000.0;
        c14.bc_x = BoundaryType::Periodic; c14.bc_y = BoundaryType::Periodic;
        Grid g14(c14);
        ReferenceState ref14(g14);
        ref14.init_from_profile(g14, [](double) { return 300.0; }, [](double) { return 0.0; });

        auto init_cyclone = [&](State& st) {
            auto h_u   = Kokkos::create_mirror_view(st.u);
            auto h_v   = Kokkos::create_mirror_view(st.v);
            auto h_thp = Kokkos::create_mirror_view(st.theta_p);
            auto h_pip = Kokkos::create_mirror_view(st.pi_p);
            const double Lx = c14.nx * c14.dx, Ly = c14.ny * c14.dy;
            const double xc = 0.5 * Lx, yc = 0.5 * Ly;
            const double R  = 14000.0, Vmax = 20.0, Ubg = 20.0;
            auto wrap = [](double d, double L) {
                if (d > 0.5 * L) d -= L;
                if (d < -0.5 * L) d += L;
                return d;
            };
            for (int k = 0; k < c14.nz; ++k) {
                for (int j = 0; j < c14.ny_tot(); ++j) {
                    const double y = (j - c14.ng + 0.5) * c14.dy;
                    const double dy_c = wrap(y - yc, Ly);
                    for (int i = 0; i < c14.nx_tot(); ++i) {
                        const double x = (i - c14.ng + 0.5) * c14.dx;
                        const double dx_c = wrap(x - xc, Lx);
                        const double r2 = (dx_c * dx_c + dy_c * dy_c) / (R * R);
                        h_thp(0, k, j, i) = static_cast<Real>(4.0 * std::exp(-r2));
                        const double phi  = -0.5 * Vmax * Vmax * std::exp(1.0 - r2);
                        h_pip(0, k, j, i) = static_cast<Real>(phi / (phys::cp * 300.0));
                    }
                    for (int i = 0; i <= c14.nx_tot(); ++i) {
                        const double x = (i - c14.ng) * c14.dx;
                        const double dx_c = wrap(x - xc, Lx);
                        const double r2 = (dx_c * dx_c + dy_c * dy_c) / (R * R);
                        const double fac = (Vmax / R) * std::exp(0.5 * (1.0 - r2));
                        h_u(0, k, j, i) = static_cast<Real>(Ubg - dy_c * fac);
                    }
                }
                for (int j = 0; j <= c14.ny_tot(); ++j) {
                    const double y = (j - c14.ng) * c14.dy;
                    const double dy_c = wrap(y - yc, Ly);
                    for (int i = 0; i < c14.nx_tot(); ++i) {
                        const double x = (i - c14.ng + 0.5) * c14.dx;
                        const double dx_c = wrap(x - xc, Lx);
                        const double r2 = (dx_c * dx_c + dy_c * dy_c) / (R * R);
                        const double fac = (Vmax / R) * std::exp(0.5 * (1.0 - r2));
                        h_v(0, k, j, i) = static_cast<Real>(dx_c * fac);
                    }
                }
            }
            Kokkos::deep_copy(st.u, h_u);
            Kokkos::deep_copy(st.v, h_v);
            Kokkos::deep_copy(st.theta_p, h_thp);
            Kokkos::deep_copy(st.pi_p, h_pip);
        };

        auto run_cyc = [&](double dt_run, bool ab2_on, double vram_cap,
                           std::vector<double>& th_out, double& dry_drift,
                           bool& active_out, size_t& bytes_out, bool& reset_ok_out) {
            ModelConfig mc14;
            mc14.dt = dt_run;
            mc14.rayleigh_tau = 0.0;
            mc14.enable_turbulence = false;
            mc14.enable_microphysics = false;
            GaleSettings gs14;
            gs14.alpha_si = 0.50;
            gs14.cheb_outer_iters = 8;
            gs14.n_fast_modes = 4;
            gs14.enable_ab2_traj = ab2_on;
            gs14.ab2_max_vram_gib = vram_cap;

            State st(c14);
            init_cyclone(st);
            Gale3DDycore dyc(g14, ref14, mc14, gs14);
            dyc.set_diff_6th_factor(0.0);
            dyc.set_diag_interval(1000);
            dyc.import_from_state(st);
            const int n_steps = static_cast<int>(std::llround(480.0 / dt_run));
            dyc.advance(st, n_steps, dt_run);
            Kokkos::fence();

            active_out = dyc.ab2_traj_active();
            bytes_out  = dyc.ab2_history_bytes();
            const bool valid_after = dyc.ab2_history_valid();
            dyc.import_from_state(st);
            reset_ok_out = (active_out ? valid_after : !valid_after) && !dyc.ab2_history_valid();
            dry_drift = dyc.last_stats().dry_mass_rel_drift;

            auto h_th = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.theta_p);
            th_out.resize(static_cast<size_t>(c14.ny) * static_cast<size_t>(c14.nx));
            for (int j = 0; j < c14.ny; ++j)
                for (int i = 0; i < c14.nx; ++i)
                    th_out[static_cast<size_t>(j) * c14.nx + i] = static_cast<double>(h_th(0, 1, c14.ng + j, c14.ng + i));
        };

        std::vector<double> th_ref, th_e60, th_e30, th_a60, th_a30, th_cap0;
        double dd_ref = 0.0, dd_e60 = 0.0, dd_e30 = 0.0, dd_a60 = 0.0, dd_a30 = 0.0, dd_cap0 = 0.0;
        bool act_ref = false, act_e60 = false, act_e30 = false, act_a60 = false, act_a30 = false, act_cap0 = false;
        size_t b_ref = 0, b_e60 = 0, b_e30 = 0, b_a60 = 0, b_a30 = 0, b_cap0 = 0;
        bool rok_ref = false, rok_e60 = false, rok_e30 = false, rok_a60 = false, rok_a30 = false, rok_cap0 = false;

        run_cyc(10.0, true,  4.0, th_ref,  dd_ref,  act_ref,  b_ref,  rok_ref);
        run_cyc(60.0, false, 4.0, th_e60,  dd_e60,  act_e60,  b_e60,  rok_e60);
        run_cyc(30.0, false, 4.0, th_e30,  dd_e30,  act_e30,  b_e30,  rok_e30);
        run_cyc(60.0, true,  4.0, th_a60,  dd_a60,  act_a60,  b_a60,  rok_a60);
        run_cyc(30.0, true,  4.0, th_a30,  dd_a30,  act_a30,  b_a30,  rok_a30);
        run_cyc(60.0, true,  0.0, th_cap0, dd_cap0, act_cap0, b_cap0, rok_cap0);

        auto rel_l2 = [&](const std::vector<double>& a, const std::vector<double>& b) {
            double num = 0.0, den = 0.0;
            for (size_t q = 0; q < a.size(); ++q) {
                const double d = a[q] - b[q];
                num += d * d;
                den += b[q] * b[q];
            }
            return std::sqrt(num / std::max(1.0e-30, den));
        };
        double max_off_diff = 0.0;
        for (size_t q = 0; q < th_e60.size(); ++q) {
            max_off_diff = std::max(max_off_diff, std::abs(th_e60[q] - th_cap0[q]));
        }
        const double err_e60 = rel_l2(th_e60, th_ref);
        const double err_e30 = rel_l2(th_e30, th_ref);
        const double err_a60 = rel_l2(th_a60, th_ref);
        const double err_a30 = rel_l2(th_a30, th_ref);
        const double ord_eul = std::log2(std::max(1.0e-12, err_e60) / std::max(1.0e-12, err_e30));
        const double ord_ab2 = std::log2(std::max(1.0e-12, err_a60) / std::max(1.0e-12, err_a30));

        ok_part14 = act_a60 && (b_a60 > 0u) && !act_e60 && (b_e60 == 0u) &&
                    !act_cap0 && (b_cap0 == 0u) && (max_off_diff == 0.0) &&
                    rok_a60 && rok_e60 && rok_cap0 &&
                    (err_a60 < 0.70 * err_e60) && (ord_ab2 > ord_eul) &&
                    (dd_a60 < 1.0e-12) && (dd_a30 < 1.0e-12);
        std::cout << std::fixed << std::setprecision(4)
                  << "  Part 14 Phase-B1 AB2 Cyclone (480s): err60(Eul->AB2)=" << err_e60 << "->" << err_a60
                  << ", ord(Eul->AB2)=" << std::setprecision(2) << ord_eul << "->" << ord_ab2
                  << ", cap0_B=" << b_cap0 << ", off_diff=" << std::scientific << std::setprecision(1) << max_off_diff
                  << ", dry_drift=" << std::max(dd_a60, dd_a30) << "\n";
    }

    // -------------------------------------------------------------------------
    // Part 15: Phase C1b — 2-Category P3 Ice Full Gale3DDycore Wiring Gate
    //   Verifies:
    //   (a) enable_p3_2cat_ice=false -> 0 B VRAM (!has_p3_2cat()), bit2=0, 0-ULP bit-identity
    //   (b) Bimodal 3D FFSL + P3 coexistence: upper-level Cat-1 unrimed cirrus (8-10 km) +
    //       mid-level Cat-2 dense falling hail shaft (2-4.5 km) in dry sub-cloud air
    //   (c) BUG C1-1: Cat-2 hail shaft in clear sub-cloud air never skipped, sediments + advects,
    //       and activates 3-bit qcond_tile_mask_ bit2 (4u) on hail tile while clear tile stays 0
    //   (d) Exact dry-mass conservation (< 1e-12) and finite fields
    // -------------------------------------------------------------------------
    bool ok_part15 = false;
    {
        GridConfig c15;
        c15.nx = 32; c15.ny = 32; c15.nz = 24; c15.n_ens = 1; c15.ng = 3;
        c15.dx = 2000.0; c15.dy = 2000.0; c15.z_top = 14000.0;
        c15.bc_x = BoundaryType::Periodic;
        c15.bc_y = BoundaryType::Periodic;
        c15.enable_map_factors = false;

        Grid g15(c15);
        ReferenceState ref15(g15);
        ref15.init_constant_N(g15, 295.0, 0.011);
        auto h_zs15 = g15.host_z_s();

        auto init_bimodal = [&](State& st, bool seed_cat2) {
            st.zero();
            auto h_u   = Kokkos::create_mirror_view(st.u);
            auto h_qv  = Kokkos::create_mirror_view(st.qv);
            auto h_qi  = Kokkos::create_mirror_view(st.qi);
            auto h_ni  = Kokkos::create_mirror_view(st.ni);
            Kokkos::deep_copy(h_u, Real(10.0));
            Kokkos::deep_copy(h_qv, Real(0.0));  // Dry clear sub-cloud air (0% RH below 7.5 km)
            Kokkos::deep_copy(h_qi, StorageReal(0.0f));
            Kokkos::deep_copy(h_ni, StorageReal(0.0f));
            auto h_thb15 = ref15.host_theta_bar();
            auto h_pib15 = ref15.host_pi_bar();
            for (int k = 0; k < c15.nz; ++k) {
                const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                if (zk >= 7500.0) {
                    const Real pi_k = h_pib15(k, c15.ng, c15.ng);
                    const Real T_k  = h_thb15(k, c15.ng, c15.ng) * pi_k;
                    const Real p_k  = static_cast<Real>(phys::p0) * std::pow(pi_k, static_cast<Real>(phys::cp / phys::Rd));
                    const Real qsi  = echo::microphysics::qsat_from_es(echo::microphysics::esat_ice(T_k), p_k);
                    const Real qv_aloft = Real(0.85) * qsi;  // Subsaturated everywhere -> 0 new nucleation in clear tile!
                    for (int j = 0; j < c15.ny_tot(); ++j)
                        for (int i = 0; i < c15.nx_tot(); ++i)
                            h_qv(0, k, j, i) = qv_aloft;
                }
                if (zk >= 8000.0 && zk <= 10500.0) {
                    for (int j = 2; j <= 10; ++j) {
                        for (int i = 2; i <= 10; ++i) {
                            h_qi(0, k, c15.ng + j, c15.ng + i) = Real(3.0e-4);
                            h_ni(0, k, c15.ng + j, c15.ng + i) = Real(5.0e5);
                        }
                    }
                }
            }
            Kokkos::deep_copy(st.u, h_u);
            Kokkos::deep_copy(st.qv, h_qv);
            Kokkos::deep_copy(st.qi, h_qi);
            Kokkos::deep_copy(st.ni, h_ni);

            if (seed_cat2 && st.has_p3_2cat()) {
                auto h_qi2  = Kokkos::create_mirror_view(st.qi2);
                auto h_qir2 = Kokkos::create_mirror_view(st.qir2);
                auto h_bir2 = Kokkos::create_mirror_view(st.bir2);
                auto h_ni2  = Kokkos::create_mirror_view(st.ni2);
                Kokkos::deep_copy(h_qi2,  StorageReal(0.0f));
                Kokkos::deep_copy(h_qir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_bir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_ni2,  StorageReal(0.0f));
                for (int k = 0; k < c15.nz; ++k) {
                    const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                    if (zk >= 2500.0 && zk <= 4800.0) {
                        for (int j = 2; j <= 10; ++j) {
                            for (int i = 2; i <= 10; ++i) {
                                h_qi2(0, k, c15.ng + j, c15.ng + i)  = StorageReal(2.0e-3f);
                                h_qir2(0, k, c15.ng + j, c15.ng + i) = StorageReal(2.0e-3f);
                                h_bir2(0, k, c15.ng + j, c15.ng + i) = StorageReal(2.0e-3f / 850.0f);
                                h_ni2(0, k, c15.ng + j, c15.ng + i)  = StorageReal(10.0f);
                            }
                        }
                    }
                }
                Kokkos::deep_copy(st.qi2,  h_qi2);
                Kokkos::deep_copy(st.qir2, h_qir2);
                Kokkos::deep_copy(st.bir2, h_bir2);
                Kokkos::deep_copy(st.ni2,  h_ni2);
            }
        };

        auto make_mcfg15 = [&](bool use_2cat) {
            ModelConfig mc;
            mc.dt = 60.0;
            mc.rayleigh_tau = 0.0;
            mc.enable_turbulence = false;
            mc.enable_pbl_tke = false;
            mc.enable_surface = false;
            mc.enable_radiation = true;
            mc.enable_microphysics = true;
            mc.enable_p3_ice = true;
            mc.enable_p3_2cat_ice = use_2cat;
            return mc;
        };
        GaleSettings gs15;
        gs15.cheb_outer_iters = 8;
        gs15.n_fast_modes = 4;

        // 15a. OFF-mode 0 B VRAM & 0-ULP bit-identity check
        ModelConfig mc15_off = make_mcfg15(false);
        State st_off_a(c15, mc15_off), st_off_b(c15, mc15_off);
        init_bimodal(st_off_a, false);
        init_bimodal(st_off_b, false);
        Gale3DDycore dyc_off_a(g15, ref15, mc15_off, gs15);
        Gale3DDycore dyc_off_b(g15, ref15, mc15_off, gs15);
        dyc_off_a.set_diag_interval(100);
        dyc_off_b.set_diag_interval(100);
        dyc_off_a.import_from_state(st_off_a);
        dyc_off_b.import_from_state(st_off_b);
        dyc_off_a.advance(st_off_a, 2, 60.0);
        dyc_off_b.advance(st_off_b, 2, 60.0);
        Kokkos::fence();

        const bool off_zero_vram = (!st_off_a.has_p3_2cat()) && (st_off_a.qi2.size() == 0);
        auto h_th_oa = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_off_a.theta_p);
        auto h_th_ob = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_off_b.theta_p);
        auto h_qi_oa = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_off_a.qi);
        auto h_qi_ob = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_off_b.qi);
        double off_diff15 = 0.0;
        for (int k = 0; k < c15.nz; ++k) {
            for (int j = 0; j < c15.ny; ++j) {
                for (int i = 0; i < c15.nx; ++i) {
                    const int gj = c15.ng + j, gi = c15.ng + i;
                    off_diff15 = std::max(off_diff15, std::abs(double(h_th_oa(0, k, gj, gi)) - double(h_th_ob(0, k, gj, gi))));
                    off_diff15 = std::max(off_diff15, std::abs(double(h_qi_oa(0, k, gj, gi)) - double(h_qi_ob(0, k, gj, gi))));
                }
            }
        }
        auto h_qcm_off = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_off_a.qcond_tile_mask());
        bool off_bit2_zero = true;
        for (int ty = 0; ty < h_qcm_off.extent_int(0); ++ty)
            for (int tx = 0; tx < h_qcm_off.extent_int(1); ++tx)
                if ((h_qcm_off(ty, tx) & 4ULL) != 0ULL) off_bit2_zero = false;

        // 15b. ON-mode 2-Cat P3 bimodal advection + sedimentation + 3-bit mask check
        ModelConfig mc15_on = make_mcfg15(true);
        State st_on(c15, mc15_on);
        init_bimodal(st_on, true);
        auto calc_cm = [&](const auto& v) {
            auto hv = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
            double wsum = 0.0, zx = 0.0, xx = 0.0, vmax = 0.0;
            for (int k = 0; k < c15.nz; ++k) {
                const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                for (int j = 0; j < c15.ny; ++j) {
                    for (int i = 0; i < c15.nx; ++i) {
                        const double q = static_cast<double>(hv(0, k, c15.ng + j, c15.ng + i));
                        if (q > 0.0) {
                            wsum += q;
                            zx   += q * zk;
                            xx   += q * ((i + 0.5) * c15.dx);
                            vmax  = std::max(vmax, q);
                        }
                    }
                }
            }
            return std::tuple<double, double, double, double>{wsum, (wsum > 0.0 ? zx / wsum : 0.0), (wsum > 0.0 ? xx / wsum : 0.0), vmax};
        };
        const auto [w2_0, z2_0, x2_0, m2_0] = calc_cm(st_on.qi2);
        (void)w2_0; (void)m2_0;

        Gale3DDycore dyc_on(g15, ref15, mc15_on, gs15);
        dyc_on.set_diag_interval(1);
        dyc_on.import_from_state(st_on);
        dyc_on.advance(st_on, 4, 60.0);
        Kokkos::fence();

        const auto [w1_f, z1_f, x1_f, m1_f] = calc_cm(st_on.qi);
        const auto [w2_f, z2_f, x2_f, m2_f] = calc_cm(st_on.qi2);
        (void)w1_f; (void)x1_f; (void)w2_f; (void)m2_f;
        auto h_pr = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_on.precip_rain);
        auto h_pi = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_on.precip_ice);
        double max_sfc_p = 0.0;
        for (int j = 0; j < c15.ny; ++j)
            for (int i = 0; i < c15.nx; ++i)
                max_sfc_p = std::max(max_sfc_p, double(h_pr(0, c15.ng + j, c15.ng + i)) + double(h_pi(0, c15.ng + j, c15.ng + i)));

        auto h_qcm_on = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_on.qcond_tile_mask());
        const bool tile00_bit2 = ((h_qcm_on(0, 0) & 4ULL) != 0ULL);
        const bool tile11_clr  = ((h_qcm_on(1, 1) & 4ULL) == 0ULL);
        const double dd15 = dyc_on.last_stats().dry_mass_rel_drift;
        const bool hail_sed_ok = (max_sfc_p > 0.05) || (z2_f < z2_0 - 400.0);
        const bool hail_adv_ok = (w2_f <= 0.0) || (x2_f > x2_0 + 1000.0);
        const bool cirrus_ok   = (m1_f > 1.0e-4) && (z1_f > 7500.0);

        // 15c. 3M P3 (zi1, zi2) qcond_mask tile-skip check (has_smoke=false -> skips clear tile (1,1)
        //      via ice bits 6ULL while advecting active (zi1, zi2) identically!)
        ModelConfig mc15_3m = make_mcfg15(true);
        mc15_3m.enable_p3_3mom_ice = true;
        State st_3m(c15, mc15_3m);
        init_bimodal(st_3m, true);
        {
            auto h_zi1 = Kokkos::create_mirror_view(st_3m.zi1);
            auto h_zi2 = Kokkos::create_mirror_view(st_3m.zi2);
            Kokkos::deep_copy(h_zi1, StorageReal(0.0f));
            Kokkos::deep_copy(h_zi2, StorageReal(0.0f));
            for (int k = 0; k < c15.nz; ++k) {
                const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                if (zk >= 8000.0 && zk <= 10500.0) {
                    for (int j = 2; j <= 10; ++j)
                        for (int i = 2; i <= 10; ++i)
                            h_zi1(0, k, c15.ng + j, c15.ng + i) = StorageReal(1.0e-12f);
                }
                if (zk >= 2500.0 && zk <= 4800.0) {
                    for (int j = 2; j <= 10; ++j)
                        for (int i = 2; i <= 10; ++i)
                            h_zi2(0, k, c15.ng + j, c15.ng + i) = StorageReal(1.0e-9f);
                }
            }
            Kokkos::deep_copy(st_3m.zi1, h_zi1);
            Kokkos::deep_copy(st_3m.zi2, h_zi2);
        }
        const auto [wz1_0, zz1_0, xz1_0, mz1_0] = calc_cm(st_3m.zi1);
        const auto [wz2_0, zz2_0, xz2_0, mz2_0] = calc_cm(st_3m.zi2);
        (void)wz1_0; (void)zz1_0; (void)mz1_0; (void)wz2_0; (void)zz2_0; (void)mz2_0;
        Gale3DDycore dyc_3m(g15, ref15, mc15_3m, gs15);
        dyc_3m.set_diag_interval(1);
        dyc_3m.import_from_state(st_3m);
        dyc_3m.advance(st_3m, 4, 60.0);
        Kokkos::fence();
        const auto [wz1_f, zz1_f, xz1_f, mz1_f] = calc_cm(st_3m.zi1);
        const auto [wz2_f, zz2_f, xz2_f, mz2_f] = calc_cm(st_3m.zi2);
        (void)zz1_f; (void)zz2_f; (void)mz1_f; (void)mz2_f;
        auto h_qcm_3m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_3m.qcond_tile_mask());
        const bool ok_15c_3m = dyc_3m.qcond_mask_valid() &&
                               ((h_qcm_3m(0, 0) & 6ULL) == 6ULL) &&
                               ((h_qcm_3m(1, 1) & 6ULL) == 0ULL) &&
                               (wz1_f > 0.0) && (xz1_f > xz1_0 + 1000.0) &&
                               ((wz2_f <= 0.0) || (xz2_f > xz2_0 + 1000.0));

        // 15d. 3M P3 + Smoke in clear-air tile (1,1) (where qcond_mask(1,1) == 0ULL!):
        //      verifies has_smoke=true disables qcond_mask skip so clear-air smoke is NEVER skipped!
        ModelConfig mc15_smk = mc15_3m;
        mc15_smk.enable_smoke_tracer = true;
        State st_smk(c15, mc15_smk);
        init_bimodal(st_smk, true);
        {
            auto h_smk = Kokkos::create_mirror_view(st_smk.q_smoke);
            Kokkos::deep_copy(h_smk, StorageReal(0.0f));
            for (int k = 0; k < c15.nz; ++k) {
                const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                if (zk >= 2000.0 && zk <= 5000.0) {
                    for (int j = 20; j <= 24; ++j)
                        for (int i = 18; i <= 22; ++i)
                            h_smk(0, k, c15.ng + j, c15.ng + i) = StorageReal(1.0e-5f);
                }
            }
            Kokkos::deep_copy(st_smk.q_smoke, h_smk);
        }
        const auto [wsm_0, zsm_0, xsm_0, msm_0] = calc_cm(st_smk.q_smoke);
        (void)zsm_0; (void)msm_0;
        Gale3DDycore dyc_smk(g15, ref15, mc15_smk, gs15);
        dyc_smk.set_diag_interval(1);
        dyc_smk.import_from_state(st_smk);
        dyc_smk.advance(st_smk, 4, 60.0);
        Kokkos::fence();
        const auto [wsm_f, zsm_f, xsm_f, msm_f] = calc_cm(st_smk.q_smoke);
        (void)zsm_f; (void)msm_f;
        auto h_qcm_smk = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_smk.qcond_tile_mask());
        const bool ok_15d_smk = dyc_smk.qcond_mask_valid() &&
                                (h_qcm_smk(1, 1) == 0ULL) &&
                                (wsm_f > 0.5 * wsm_0) &&
                                (xsm_f > xsm_0 + 1000.0);

        // 15e. S6-4 / S6-2 / S6-3 Regression: sub-1e-10 BF16 dust in clear tile (1,1) must NOT
        //      saturate qcond_tile_mask_ while exact water mass conservation (wat_drift < 1e-7)
        //      holds across both odd (xy_first=true) and even (xy_first=false) steps!
        State st_dust(c15, mc15_3m);
        init_bimodal(st_dust, true);
        {
            auto h_v    = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.v);
            auto h_qv   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qv);
            auto h_qc   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qc);
            auto h_nc   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.nc);
            auto h_qr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qr);
            auto h_nr   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.nr);
            auto h_qi   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qi);
            auto h_ni   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.ni);
            auto h_qir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qir);
            auto h_bir  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.bir);
            auto h_qi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qi2);
            auto h_ni2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.ni2);
            auto h_qir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.qir2);
            auto h_bir2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.bir2);
            auto h_zi1  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.zi1);
            auto h_zi2  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_dust.zi2);
            // Mild meridional flow + subsaturated low-level qv so odd (X->Y) & even (Y->X) steps both exercise 2D advection
            Kokkos::deep_copy(h_v, Real(5.0));
            for (int k = 0; k < c15.nz; ++k) {
                const double zk = static_cast<double>(h_zs15(k, c15.ng, c15.ng));
                if (zk < 7500.0) {
                    for (int j = 0; j < c15.ny_tot(); ++j)
                        for (int i = 0; i < c15.nx_tot(); ++i)
                            h_qv(0, k, j, i) = std::max(h_qv(0, k, j, i), Real(1.0e-4));
                }
                for (int j = 16; j < c15.ny; ++j) {
                    for (int i = 16; i < c15.nx; ++i) {
                        const int gj = c15.ng + j, gi = c15.ng + i;
                        h_qc(0, k, gj, gi)   = StorageReal(5.0e-11f);
                        h_nc(0, k, gj, gi)   = StorageReal(1.0e3f);
                        h_qr(0, k, gj, gi)   = StorageReal(3.0e-11f);
                        h_nr(0, k, gj, gi)   = StorageReal(1.0e1f);
                        h_qi(0, k, gj, gi)   = StorageReal(4.0e-11f);
                        h_ni(0, k, gj, gi)   = StorageReal(1.0e2f);
                        h_qir(0, k, gj, gi)  = StorageReal(2.0e-11f);
                        h_bir(0, k, gj, gi)  = StorageReal(5.0e-14f);
                        h_qi2(0, k, gj, gi)  = StorageReal(2.0e-11f);
                        h_ni2(0, k, gj, gi)  = StorageReal(1.0e1f);
                        h_qir2(0, k, gj, gi) = StorageReal(1.0e-11f);
                        h_bir2(0, k, gj, gi) = StorageReal(2.0e-14f);
                        h_zi1(0, k, gj, gi)  = StorageReal(1.0e-18f);
                        h_zi2(0, k, gj, gi)  = StorageReal(1.0e-18f);
                    }
                }
            }
            Kokkos::deep_copy(st_dust.v, h_v);
            Kokkos::deep_copy(st_dust.qv, h_qv);
            Kokkos::deep_copy(st_dust.qc, h_qc);
            Kokkos::deep_copy(st_dust.nc, h_nc);
            Kokkos::deep_copy(st_dust.qr, h_qr);
            Kokkos::deep_copy(st_dust.nr, h_nr);
            Kokkos::deep_copy(st_dust.qi, h_qi);
            Kokkos::deep_copy(st_dust.ni, h_ni);
            Kokkos::deep_copy(st_dust.qir, h_qir);
            Kokkos::deep_copy(st_dust.bir, h_bir);
            Kokkos::deep_copy(st_dust.qi2, h_qi2);
            Kokkos::deep_copy(st_dust.ni2, h_ni2);
            Kokkos::deep_copy(st_dust.qir2, h_qir2);
            Kokkos::deep_copy(st_dust.bir2, h_bir2);
            Kokkos::deep_copy(st_dust.zi1, h_zi1);
            Kokkos::deep_copy(st_dust.zi2, h_zi2);
        }
        Gale3DDycore dyc_dust(g15, ref15, mc15_3m, gs15);
        dyc_dust.set_diag_interval(1);
        dyc_dust.import_from_state(st_dust);
        dyc_dust.reset_mass_baselines(st_dust);
        dyc_dust.advance(st_dust, 1, 60.0);  // Step 0 (xy_first=true)
        Kokkos::fence();
        const double wat_d1 = dyc_dust.last_stats().water_rel_drift;
        auto h_qcm_d1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_dust.qcond_tile_mask());
        dyc_dust.advance(st_dust, 1, 60.0);  // Step 1 (xy_first=false)
        Kokkos::fence();
        const double wat_d2 = dyc_dust.last_stats().water_rel_drift;
        auto h_qcm_d2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_dust.qcond_tile_mask());
        dyc_dust.advance(st_dust, 2, 60.0);  // Steps 2 & 3 (both parities)
        Kokkos::fence();
        const double wat_d4 = dyc_dust.last_stats().water_rel_drift;
        const double dry_d4 = dyc_dust.last_stats().dry_mass_rel_drift;
        auto h_qcm_d4 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc_dust.qcond_tile_mask());
        const bool ok_15e_dust = dyc_dust.qcond_mask_valid() &&
                                 (h_qcm_d1(1, 1) == 0ULL) &&
                                 (h_qcm_d2(1, 1) == 0ULL) &&
                                 (h_qcm_d4(1, 1) == 0ULL) &&
                                 ((h_qcm_d4(0, 0) & 6ULL) == 6ULL) &&
                                 (wat_d1 < 1.0e-7) && (wat_d2 < 1.0e-7) && (wat_d4 < 1.0e-7) &&
                                 (dry_d4 < 1.0e-12);

        ok_part15 = off_zero_vram && (off_diff15 == 0.0) && off_bit2_zero &&
                    st_on.has_p3_2cat() && dyc_on.qcond_mask_valid() &&
                    tile00_bit2 && tile11_clr &&
                    hail_sed_ok && hail_adv_ok && cirrus_ok &&
                    ok_15c_3m && ok_15d_smk && ok_15e_dust &&
                    (dd15 < 1.0e-12);
        std::cout << std::fixed << std::setprecision(1)
                  << "  Part 15 Phase-C1b 2-Cat P3 Gale3D (240s): z_ci1=" << z1_f << "m, z_hail2=" << z2_0 << "->" << z2_f
                  << "m, dx_hail2=" << (x2_f - x2_0) << "m, sfc_p=" << std::setprecision(3) << max_sfc_p
                  << "mm, mask(00/11)=" << h_qcm_on(0, 0) << "/" << h_qcm_on(1, 1)
                  << ", 3m_dx=" << std::setprecision(0) << (xz1_f - xz1_0)
                  << "m, smk_clr_dx=" << (xsm_f - xsm_0) << "m"
                  << ", dust15e(m11=" << h_qcm_d4(1, 1) << ",wd=" << std::scientific << std::setprecision(1)
                  << std::max({wat_d1, wat_d2, wat_d4}) << ")"
                  << ", off_diff=" << off_diff15
                  << ", dry_drift=" << dd15 << "\n";
    }

    // Part 16: W0.1 Full-Physics Continental Rockies + Coastal Davies + Convection Torture (dt=60s):
    //   - 16a: Closed periodic 4,991 m unsmoothed Rockies + 60 m/s jet + 45 K/km inversion + deep convection
    //          + 2-cat P3 + AB2 + moist EDMF-M + OGWD (sigma_h=250 m) + radiation + land/sliver/snow/water
    //          surface (20 x 60 s) -> verifies 0 NaNs, dry_drift < 1e-13, flat helm <= 2.5e-4.
    //   - 16b: Open Davies (w_dav=12) 4,991 m Rockies + 2,400 m coastal rim massif + spectral nudging
    //          + full 4-physics + 2-cat P3 + AB2 + OGWD + coastal land slivers (130 x 60 s, past Step 121!)
    //          -> verifies 0 NaNs/Infs in all 3D/surface fields and flat helm <= 2.5e-4.
    bool ok_part16 = false;
    {
        auto all_finite_4d = [](const auto& v, int e, int nz_c, int ny_c, int nx_c, int ng_c) {
            auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
            for (int k = 0; k < nz_c; ++k)
                for (int j = 0; j < ny_c; ++j)
                    for (int i = 0; i < nx_c; ++i)
                        if (!std::isfinite(static_cast<double>(h(e, k, ng_c + j, ng_c + i)))) return false;
            return true;
        };
        auto all_finite_3d = [](const auto& v, int e, int ny_c, int nx_c, int ng_c) {
            auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, v);
            for (int j = 0; j < ny_c; ++j)
                for (int i = 0; i < nx_c; ++i)
                    if (!std::isfinite(static_cast<double>(h(e, ng_c + j, ng_c + i)))) return false;
            return true;
        };
        auto check_all_state_finite = [&](const State& st, const GridConfig& c) {
            bool ok_f = all_finite_4d(st.u, 0, c.nz, c.ny, c.nx + 1, c.ng) &&
                        all_finite_4d(st.v, 0, c.nz, c.ny + 1, c.nx, c.ng) &&
                        all_finite_4d(st.w, 0, c.nz + 1, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.theta_p, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.pi_p, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.qv, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.qc, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.nc, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.qr, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.nr, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.qi, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.qir, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.bir, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.ni, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.tke, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.km, 0, c.nz, c.ny, c.nx, c.ng) &&
                        all_finite_3d(st.sfc.t_skin, 0, c.ny, c.nx, c.ng) &&
                        all_finite_3d(st.sfc.hfx, 0, c.ny, c.nx, c.ng) &&
                        all_finite_3d(st.sfc.lhfx, 0, c.ny, c.nx, c.ng) &&
                        all_finite_4d(st.sfc.t_soil, 0, SurfaceState::N_SOIL, c.ny, c.nx, c.ng);
            if (st.has_p3_2cat()) {
                ok_f = ok_f &&
                       all_finite_4d(st.qi2, 0, c.nz, c.ny, c.nx, c.ng) &&
                       all_finite_4d(st.qir2, 0, c.nz, c.ny, c.nx, c.ng) &&
                       all_finite_4d(st.bir2, 0, c.nz, c.ny, c.nx, c.ng) &&
                       all_finite_4d(st.ni2, 0, c.nz, c.ny, c.nx, c.ng);
            }
            return ok_f;
        };

        auto populate_continental_surface = [](const GridConfig& c, State& st) {
            auto h_lm   = Kokkos::create_mirror_view(st.sfc.land_mask);
            auto h_swe  = Kokkos::create_mirror_view(st.sfc.snow_swe);
            auto h_gvf  = Kokkos::create_mirror_view(st.sfc.gvf);
            auto h_styp = Kokkos::create_mirror_view(st.sfc.soil_type);
            auto h_sst  = Kokkos::create_mirror_view(st.sfc.sst);
            auto h_icef = Kokkos::create_mirror_view(st.sfc.ice_frac);
            auto h_ts   = Kokkos::create_mirror_view(st.sfc.t_skin);
            auto h_tso  = Kokkos::create_mirror_view(st.sfc.t_soil);
            Kokkos::deep_copy(h_lm, Real(1.0));
            Kokkos::deep_copy(h_swe, Real(0.0));
            Kokkos::deep_copy(h_gvf, Real(0.45));
            Kokkos::deep_copy(h_styp, 4);
            Kokkos::deep_copy(h_sst, Real(278.0));
            Kokkos::deep_copy(h_icef, Real(0.0));
            Kokkos::deep_copy(h_ts, Real(275.0));
            Kokkos::deep_copy(h_tso, Real(275.0));
            for (int j = 0; j < c.ny_tot(); ++j) {
                const int jl = j - c.ng;
                for (int i = 0; i < c.nx_tot(); ++i) {
                    const int il = i - c.ng;
                    if (il < 4) {
                        // Open ocean & fractional ice along western edge
                        h_lm(j, i)   = Real(0.0);
                        h_icef(j, i) = (jl > c.ny / 2) ? Real(0.4) : Real(0.0);
                        h_ts(0, j, i) = Real(278.0);
                    } else if (il == 4) {
                        // Coastal fractional land sliver with uninitialized t_soil = 0.0!
                        h_lm(j, i)    = Real(0.005);
                        h_ts(0, j, i) = Real(278.0);
                        for (int l = 0; l < SurfaceState::N_SOIL; ++l) h_tso(0, l, j, i) = Real(0.0);
                    } else if (il > c.nx / 2) {
                        // Mountain snowpack + varied USDA soil texture
                        h_swe(0, j, i) = Real(40.0);
                        h_styp(j, i)   = 1 + ((il + jl) & 11) % 12;
                        h_gvf(j, i)    = Real(0.20);
                        h_ts(0, j, i)  = Real(266.0);
                        for (int l = 0; l < SurfaceState::N_SOIL; ++l) h_tso(0, l, j, i) = Real(268.0);
                    }
                }
            }
            Kokkos::deep_copy(st.sfc.land_mask, h_lm);
            Kokkos::deep_copy(st.sfc.snow_swe, h_swe);
            Kokkos::deep_copy(st.sfc.gvf, h_gvf);
            Kokkos::deep_copy(st.sfc.soil_type, h_styp);
            Kokkos::deep_copy(st.sfc.sst, h_sst);
            Kokkos::deep_copy(st.sfc.ice_frac, h_icef);
            Kokkos::deep_copy(st.sfc.t_skin, h_ts);
            Kokkos::deep_copy(st.sfc.t_soil, h_tso);
        };

        auto make_full_mcfg = [](bool use_nudge) {
            ModelConfig mc;
            mc.dt = 60.0;
            mc.rayleigh_depth = 5000.0;
            mc.rayleigh_tau = 300.0;
            mc.davies_width = 12;
            mc.davies_tau = 180.0;
            mc.enable_spectral_nudging = use_nudge;
            mc.spectral_nudge_wavelength_m = 40000.0;
            mc.spectral_nudge_tau = 3600.0;
            mc.enable_turbulence = true;
            mc.smag_cs = 0.20;
            mc.enable_pbl_tke = true;
            mc.enable_surface = true;
            mc.enable_radiation = true;
            mc.rad_dt = 300.0;
            mc.start_day_of_year = 172;
            mc.start_utc_seconds = 61200.0;  // 17 UTC daytime solar heating
            mc.enable_microphysics = true;
            mc.enable_p3_ice = true;
            mc.enable_p3_2cat_ice = true;
            mc.gale.alpha_si = 0.55;
            mc.gale.cheb_outer_iters = 8;
            mc.gale.n_fast_modes = 15;
            mc.gale.enable_ab2_traj = true;
            return mc;
        };

        // 16a. Closed periodic 4,991 m unsmoothed Rockies + Full 4-Physics + 2-Cat P3 + OGWD + AB2 (20 x 60 s)
        bool ok_16a = false;
        double p16a_dd = 0.0, p16a_helm = 0.0, p16a_w = 0.0;
        {
            GridConfig c16a;
            c16a.nx = 32;
            c16a.ny = 32;
            c16a.nz = 40;
            c16a.dx = 2000.0;
            c16a.dy = 2000.0;
            c16a.z_top = 32000.0;
            c16a.dz_stretch = 2.2;
            c16a.sleve_s1 = 12000.0;
            c16a.sleve_s2 = 3500.0;
            c16a.bc_x = BoundaryType::Periodic;
            c16a.bc_y = BoundaryType::Periodic;
            c16a.enable_coriolis = true;
            c16a.enable_map_factors = true;
            c16a.ref_lat = 46.0;
            c16a.ref_lon = -97.0;
            c16a.truelat1 = 35.0;
            c16a.truelat2 = 57.0;
            Grid g16a(c16a);
            {
                auto h_top = Kokkos::create_mirror_view(g16a.h_topo);
                auto h_sh  = Kokkos::create_mirror_view(g16a.sigma_h);
                for (int j = 0; j < c16a.ny_tot(); ++j) {
                    const double dy_m = (j - c16a.ng - 16.0) * c16a.dy;
                    for (int i = 0; i < c16a.nx_tot(); ++i) {
                        const double dx_m = (i - c16a.ng - 16.0) * c16a.dx;
                        const double r2 = (dx_m * dx_m) / (14000.0 * 14000.0) + (dy_m * dy_m) / (18000.0 * 18000.0);
                        double h_m = 4991.0 / (1.0 + r2);
                        h_m = std::max(0.0, h_m + 250.0 * std::exp(-0.4 * r2) *
                                                      std::cos(2.0 * phys::pi_num * dx_m / 10000.0) *
                                                      std::cos(2.0 * phys::pi_num * dy_m / 14000.0));
                        h_top(j, i) = static_cast<Real>(h_m);
                        h_sh(j, i)  = static_cast<Real>(250.0 / (1.0 + 0.5 * r2));
                    }
                }
                Kokkos::deep_copy(g16a.sigma_h, h_sh);
                g16a.set_terrain(h_top);
            }
            ReferenceState ref16a(g16a);
            ref16a.init_from_profile(g16a, b8_th_ref, [](double z) { return 0.011 * std::exp(-z / 2600.0); });

            ModelConfig mc16a = make_full_mcfg(false);
            State st16a(c16a, mc16a);
            st16a.init_moisture_from_ref(ref16a);
            populate_continental_surface(c16a, st16a);
            {
                auto h_u   = Kokkos::create_mirror_view(st16a.u);
                auto h_thp = Kokkos::create_mirror_view(st16a.theta_p);
                auto h_pip = Kokkos::create_mirror_view(st16a.pi_p);
                auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st16a.qv);
                auto h_qc  = Kokkos::create_mirror_view(st16a.qc);
                auto h_nc  = Kokkos::create_mirror_view(st16a.nc);
                auto h_qi2 = Kokkos::create_mirror_view(st16a.qi2);
                auto h_qir2 = Kokkos::create_mirror_view(st16a.qir2);
                auto h_bir2 = Kokkos::create_mirror_view(st16a.bir2);
                auto h_ni2  = Kokkos::create_mirror_view(st16a.ni2);
                auto h_zs  = g16a.host_z_s();
                auto h_thv = ref16a.host_thetav_bar();
                Kokkos::deep_copy(h_thp, Real(0.0));
                Kokkos::deep_copy(h_pip, Real(0.0));
                Kokkos::deep_copy(h_qc, StorageReal(0.0f));
                Kokkos::deep_copy(h_nc, StorageReal(0.0f));
                Kokkos::deep_copy(h_qi2, StorageReal(0.0f));
                Kokkos::deep_copy(h_qir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_bir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_ni2, StorageReal(0.0f));
                for (int j = 0; j < c16a.ny_tot(); ++j) {
                    const int jl = j - c16a.ng;
                    for (int i = 0; i < c16a.nx_tot(); ++i) {
                        const int il = i - c16a.ng;
                        const double z0 = static_cast<double>(h_zs(0, j, i));
                        const double dx_c = (il - 10.0) * c16a.dx;
                        const double dy_c = (jl - 16.0) * c16a.dy;
                        const double r2_c = (dx_c * dx_c + dy_c * dy_c) / (6000.0 * 6000.0);
                        for (int k = 0; k < c16a.nz; ++k) {
                            const double z   = static_cast<double>(h_zs(k, j, i));
                            const double agl = std::max(0.0, z - z0);
                            // 45 K/km Arctic surface inversion + moist warm convective plume
                            double thp_k = -18.0 * std::exp(-agl / 400.0);
                            if (r2_c < 2.25 && z > 1200.0 && z < 7000.0) {
                                const double w_plume = std::exp(-r2_c);
                                thp_k += 3.5 * w_plume;
                                h_qv(0, k, j, i) = static_cast<Real>(std::min(0.018, double(h_qv(0, k, j, i)) + 0.005 * w_plume));
                                if (z > 2500.0 && z < 5000.0) {
                                    h_qc(0, k, j, i) = StorageReal(static_cast<float>(1.5e-3 * w_plume));
                                    h_nc(0, k, j, i) = StorageReal(static_cast<float>(1.0e8 * w_plume));
                                    h_qi2(0, k, j, i)  = StorageReal(static_cast<float>(1.2e-3 * w_plume));
                                    h_qir2(0, k, j, i) = StorageReal(static_cast<float>(1.0e-3 * w_plume));
                                    h_bir2(0, k, j, i) = StorageReal(static_cast<float>(1.0e-3 * w_plume / 800.0));
                                    h_ni2(0, k, j, i)  = StorageReal(static_cast<float>(20.0 * w_plume));
                                }
                            }
                            h_thp(0, k, j, i) = static_cast<Real>(thp_k);
                        }
                        double pip_abv = 0.0;
                        for (int k = c16a.nz - 2; k >= 0; --k) {
                            const double dzm  = static_cast<double>(h_zs(k + 1, j, i) - h_zs(k, j, i));
                            const double thvm = 0.5 * (static_cast<double>(h_thv(k, j, i)) + static_cast<double>(h_thv(k + 1, j, i)));
                            const double thvp = 0.5 * (static_cast<double>(h_thp(0, k, j, i)) + static_cast<double>(h_thp(0, k + 1, j, i)));
                            const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                            h_pip(0, k, j, i) = static_cast<Real>(pipk);
                            pip_abv = pipk;
                        }
                    }
                    for (int i = 0; i < c16a.nx_tot() + 1; ++i) {
                        const int ic = std::min(i, c16a.nx_tot() - 1);
                        for (int k = 0; k < c16a.nz; ++k) {
                            const double z = static_cast<double>(h_zs(k, j, ic));
                            h_u(0, k, j, i) = static_cast<Real>(12.0 + 48.0 * std::min(1.0, z / 10000.0));
                        }
                    }
                }
                Kokkos::deep_copy(st16a.u, h_u);
                Kokkos::deep_copy(st16a.theta_p, h_thp);
                Kokkos::deep_copy(st16a.pi_p, h_pip);
                Kokkos::deep_copy(st16a.qv, h_qv);
                Kokkos::deep_copy(st16a.qc, h_qc);
                Kokkos::deep_copy(st16a.nc, h_nc);
                Kokkos::deep_copy(st16a.qi2, h_qi2);
                Kokkos::deep_copy(st16a.qir2, h_qir2);
                Kokkos::deep_copy(st16a.bir2, h_bir2);
                Kokkos::deep_copy(st16a.ni2, h_ni2);
            }
            Gale3DDycore dyc16a(g16a, ref16a, mc16a, mc16a.gale);
            dyc16a.set_diag_interval(5);
            dyc16a.import_from_state(st16a);
            dyc16a.advance(st16a, 20, mc16a.dt);
            Kokkos::fence();

            auto d16a = echo::io::compute_diagnostics(g16a, ref16a, st16a, 0);
            const auto& s16a = dyc16a.last_stats();
            p16a_dd   = s16a.dry_mass_rel_drift;
            p16a_helm = s16a.helm_rel_res;
            p16a_w    = d16a.max_abs_w;
            ok_16a = check_all_state_finite(st16a, c16a) &&
                     std::isfinite(p16a_dd) && (p16a_dd < 1.0e-13) &&
                     std::isfinite(p16a_helm) && (p16a_helm <= 2.5e-4) &&
                     std::isfinite(p16a_w) && (p16a_w < 35.0) &&
                     std::isfinite(d16a.max_abs_u) && (d16a.max_abs_u < 120.0);
        }

        // 16b. Open Davies 130 x 60 s (+2.17 h, past Step 121!) Full-Physics Continental Rockies + Coastal Rim Torture
        bool ok_16b = false;
        double p16b_helm = 0.0, p16b_max_helm = 0.0, p16b_w = 0.0, p16b_u = 0.0;
        {
            GridConfig c16b;
            c16b.nx = 36;
            c16b.ny = 36;
            c16b.nz = 36;
            c16b.dx = 2000.0;
            c16b.dy = 2000.0;
            c16b.z_top = 32000.0;
            c16b.dz_stretch = 2.2;
            c16b.sleve_s1 = 12000.0;
            c16b.sleve_s2 = 3500.0;
            c16b.bc_x = BoundaryType::Davies;
            c16b.bc_y = BoundaryType::Davies;
            c16b.enable_coriolis = true;
            c16b.enable_map_factors = true;
            c16b.ref_lat = 46.0;
            c16b.ref_lon = -97.0;
            c16b.truelat1 = 35.0;
            c16b.truelat2 = 57.0;
            Grid g16b(c16b);
            {
                auto h_top = Kokkos::create_mirror_view(g16b.h_topo);
                auto h_sh  = Kokkos::create_mirror_view(g16b.sigma_h);
                for (int j = 0; j < c16b.ny_tot(); ++j) {
                    const int jl = j - c16b.ng;
                    for (int i = 0; i < c16b.nx_tot(); ++i) {
                        const int il = i - c16b.ng;
                        // 2,400 m coastal massif squarely inside dist_rim=4..11
                        const double dx_c = (il - 6.0) * c16b.dx;
                        const double dy_c = (jl - 18.0) * c16b.dy;
                        const double r2_c = (dx_c * dx_c) / (6000.0 * 6000.0) + (dy_c * dy_c) / (8000.0 * 8000.0);
                        const double h_coast = 2400.0 * std::exp(-r2_c);
                        // Unsmoothed 4,991 m interior Rockies peak with small-scale ridges
                        const double dx_i = (il - 21.0) * c16b.dx;
                        const double dy_i = (jl - 18.0) * c16b.dy;
                        const double r2_i = (dx_i * dx_i) / (14000.0 * 14000.0) + (dy_i * dy_i) / (18000.0 * 18000.0);
                        double h_int = 4991.0 / (1.0 + r2_i);
                        h_int = std::max(0.0, h_int + 250.0 * std::exp(-0.4 * r2_i) *
                                                          std::cos(2.0 * phys::pi_num * dx_i / 10000.0) *
                                                          std::cos(2.0 * phys::pi_num * dy_i / 14000.0));
                        h_top(j, i) = static_cast<Real>(std::min(4991.0, std::max(h_coast, h_int)));
                        h_sh(j, i)  = static_cast<Real>(std::min(250.0, 140.0 * std::exp(-0.5 * r2_c) + 250.0 / (1.0 + 0.5 * r2_i)));
                    }
                }
                Kokkos::deep_copy(g16b.sigma_h, h_sh);
                g16b.set_terrain(h_top);
            }
            ReferenceState ref16b(g16b);
            ref16b.init_from_profile(g16b, b8_th_ref, [](double z) { return 0.011 * std::exp(-z / 2600.0); });

            ModelConfig mc16b = make_full_mcfg(true);
            State st16b(c16b, mc16b);
            st16b.init_moisture_from_ref(ref16b);
            populate_continental_surface(c16b, st16b);
            {
                auto h_u      = Kokkos::create_mirror_view(st16b.u);
                auto h_thp    = Kokkos::create_mirror_view(st16b.theta_p);
                auto h_pip    = Kokkos::create_mirror_view(st16b.pi_p);
                auto h_qv     = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st16b.qv);
                auto h_qc     = Kokkos::create_mirror_view(st16b.qc);
                auto h_nc     = Kokkos::create_mirror_view(st16b.nc);
                auto h_qi2    = Kokkos::create_mirror_view(st16b.qi2);
                auto h_qir2   = Kokkos::create_mirror_view(st16b.qir2);
                auto h_bir2   = Kokkos::create_mirror_view(st16b.bir2);
                auto h_ni2    = Kokkos::create_mirror_view(st16b.ni2);
                HostView3D<Real> h_ulbc("p16b.ulbc", c16b.nz, c16b.ny_tot(), c16b.nx_tot() + 1);
                HostView3D<Real> h_thlbc("p16b.thlbc", c16b.nz, c16b.ny_tot(), c16b.nx_tot());
                HostView3D<Real> h_piplbc("p16b.piplbc", c16b.nz, c16b.ny_tot(), c16b.nx_tot());
                auto h_zs  = g16b.host_z_s();
                auto h_thv = ref16b.host_thetav_bar();
                Kokkos::deep_copy(h_qc, StorageReal(0.0f));
                Kokkos::deep_copy(h_nc, StorageReal(0.0f));
                Kokkos::deep_copy(h_qi2, StorageReal(0.0f));
                Kokkos::deep_copy(h_qir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_bir2, StorageReal(0.0f));
                Kokkos::deep_copy(h_ni2, StorageReal(0.0f));
                for (int j = 0; j < c16b.ny_tot(); ++j) {
                    const int jl = j - c16b.ng;
                    for (int i = 0; i < c16b.nx_tot(); ++i) {
                        const int il = i - c16b.ng;
                        const double z0 = static_cast<double>(h_zs(0, j, i));
                        const double dx_p = (il - 14.0) * c16b.dx;
                        const double dy_p = (jl - 18.0) * c16b.dy;
                        const double r2_p = (dx_p * dx_p + dy_p * dy_p) / (6000.0 * 6000.0);
                        for (int k = 0; k < c16b.nz; ++k) {
                            const double z   = static_cast<double>(h_zs(k, j, i));
                            const double agl = std::max(0.0, z - z0);
                            const Real thp_bg = static_cast<Real>(-18.0 * std::exp(-agl / 400.0));
                            double thp_k = static_cast<double>(thp_bg);
                            if (r2_p < 2.25 && z > 1200.0 && z < 7000.0) {
                                const double wp = std::exp(-r2_p);
                                thp_k += 3.0 * wp;
                                h_qv(0, k, j, i) = static_cast<Real>(std::min(0.018, double(h_qv(0, k, j, i)) + 0.005 * wp));
                                if (z > 2500.0 && z < 5000.0) {
                                    h_qc(0, k, j, i)   = StorageReal(static_cast<float>(1.5e-3 * wp));
                                    h_nc(0, k, j, i)   = StorageReal(static_cast<float>(1.0e8 * wp));
                                    h_qi2(0, k, j, i)  = StorageReal(static_cast<float>(1.2e-3 * wp));
                                    h_qir2(0, k, j, i) = StorageReal(static_cast<float>(1.0e-3 * wp));
                                    h_bir2(0, k, j, i) = StorageReal(static_cast<float>(1.0e-3 * wp / 800.0));
                                    h_ni2(0, k, j, i)  = StorageReal(static_cast<float>(20.0 * wp));
                                }
                            }
                            h_thp(0, k, j, i) = static_cast<Real>(thp_k);
                            h_thlbc(k, j, i)  = thp_bg;
                        }
                        double pip_abv = 0.0;
                        h_pip(0, c16b.nz - 1, j, i) = Real(0.0);
                        h_piplbc(c16b.nz - 1, j, i) = Real(0.0);
                        for (int k = c16b.nz - 2; k >= 0; --k) {
                            const double dzm  = static_cast<double>(h_zs(k + 1, j, i) - h_zs(k, j, i));
                            const double thvm = 0.5 * (static_cast<double>(h_thv(k, j, i)) + static_cast<double>(h_thv(k + 1, j, i)));
                            const double thvp = 0.5 * (static_cast<double>(h_thlbc(k, j, i)) + static_cast<double>(h_thlbc(k + 1, j, i)));
                            const double pipk = pip_abv - (phys::g * thvp / (thvm * thvm)) * dzm / phys::cp;
                            h_pip(0, k, j, i) = static_cast<Real>(pipk);
                            h_piplbc(k, j, i) = static_cast<Real>(pipk);
                            pip_abv = pipk;
                        }
                    }
                    for (int i = 0; i < c16b.nx_tot() + 1; ++i) {
                        const int ic = std::min(i, c16b.nx_tot() - 1);
                        for (int k = 0; k < c16b.nz; ++k) {
                            const double z = static_cast<double>(h_zs(k, j, ic));
                            const Real uv  = static_cast<Real>(18.0 + 42.0 * std::min(1.0, z / 10000.0));
                            h_u(0, k, j, i) = uv;
                            h_ulbc(k, j, i) = uv;
                        }
                    }
                }
                Kokkos::deep_copy(st16b.u, h_u);
                Kokkos::deep_copy(st16b.theta_p, h_thp);
                Kokkos::deep_copy(st16b.pi_p, h_pip);
                Kokkos::deep_copy(st16b.qv, h_qv);
                Kokkos::deep_copy(st16b.qc, h_qc);
                Kokkos::deep_copy(st16b.nc, h_nc);
                Kokkos::deep_copy(st16b.qi2, h_qi2);
                Kokkos::deep_copy(st16b.qir2, h_qir2);
                Kokkos::deep_copy(st16b.bir2, h_bir2);
                Kokkos::deep_copy(st16b.ni2, h_ni2);
                st16b.lbc.active = true;
                st16b.lbc.u_tgt.copy_from_host("p16b.lbc_u", h_ulbc, 12);
                st16b.lbc.v_tgt.set_constant(Real(0.0));
                st16b.lbc.w_tgt.set_constant(Real(0.0));
                st16b.lbc.theta_p_tgt.copy_from_host("p16b.lbc_thp", h_thlbc, 12);
                st16b.lbc.pi_p_tgt.copy_from_host("p16b.lbc_pip", h_piplbc, 12);
                st16b.lbc.qv_tgt.copy_from("p16b.lbc_qv", ref16b.qv_bar, 12);
            }
            Gale3DDycore dyc16b(g16b, ref16b, mc16b, mc16b.gale);
            dyc16b.set_diag_interval(26);
            dyc16b.import_from_state(st16b);
            dyc16b.advance(st16b, 130, mc16b.dt);
            Kokkos::fence();

            auto d16b = echo::io::compute_diagnostics(g16b, ref16b, st16b, 0);
            const auto& s16b = dyc16b.last_stats();
            p16b_helm     = s16b.helm_rel_res;
            p16b_max_helm = s16b.max_helm_rel_res;
            p16b_w        = d16b.max_abs_w;
            p16b_u        = d16b.max_abs_u;
            ok_16b = check_all_state_finite(st16b, c16b) &&
                     std::isfinite(p16b_helm) && (p16b_helm <= 2.5e-4) &&
                     std::isfinite(p16b_max_helm) && (p16b_max_helm <= 2.5e-4) &&
                     std::isfinite(p16b_w) && (p16b_w < 35.0) &&
                     std::isfinite(p16b_u) && (p16b_u < 120.0);
        }

        ok_part16 = ok_16a && ok_16b;
        std::cout << std::scientific << std::setprecision(2)
                  << "  Part 16 W0.1 Full-Phys Continental Torture: 16a(per 20x60s) helm=" << p16a_helm
                  << " dd=" << p16a_dd << " w=" << std::fixed << std::setprecision(2) << p16a_w
                  << " | 16b(dav 130x60s) helm=" << std::scientific << p16b_helm
                  << " max_helm=" << p16b_max_helm
                  << " w=" << std::fixed << std::setprecision(2) << p16b_w
                  << " u=" << p16b_u << " (" << (ok_part16 ? "OK" : "FAIL") << ")\n";
    }

    // Part 17: W0.1 Root-Cause NaN Regression Unit Checks:
    //   - 17a: Coastal land sliver (f_land=0.005, t_soil=0.0) in step_surface -> zero Inf/NaN in t_skin/t_soil/fluxes.
    //   - 17b: High-magnitude non-negative tracer (nc=3e19 -> sum_dq^2 > FLT_MAX) in CS08-PPM FP32 -> finite & dd < 1e-13.
    //   - 17c: Outermost Davies rim NaN scrub -> hard overwrite eliminates NaN*0=NaN and NaN+1*(tgt-NaN)=NaN.
    bool ok_part17 = false;
    {
        bool ok_17a = false, ok_17b = false, ok_17c = false;

        // 17a. Coastal land-sliver t_soil=0.0 NaN/Inf check
        {
            GridConfig c17;
            c17.nx = 8; c17.ny = 8; c17.nz = 12;
            c17.dx = 2000.0; c17.dy = 2000.0; c17.z_top = 12000.0;
            Grid g17(c17);
            ReferenceState r17(g17);
            r17.init_from_profile(g17, [](double z) { return 285.0 + 3.0e-3 * z; },
                                  [](double z) { return 0.008 * std::exp(-z / 2500.0); });
            ModelConfig mc17;
            mc17.dt = 60.0;
            mc17.enable_surface = true;
            mc17.enable_radiation = false;
            State st17(c17);
            st17.init_moisture_from_ref(r17);
            Kokkos::deep_copy(st17.u, Real(8.0));
            Kokkos::deep_copy(st17.sfc.land_mask, Real(0.005));
            Kokkos::deep_copy(st17.sfc.sst, Real(278.0));
            Kokkos::deep_copy(st17.sfc.t_skin, Real(278.0));
            Kokkos::deep_copy(st17.sfc.t_soil, Real(0.0));  // uninitialized ocean-sliver soil!
            echo::surface::step_surface(g17, r17, mc17, st17, 60.0);
            Kokkos::fence();
            auto h_ts  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17.sfc.t_skin);
            auto h_tso = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17.sfc.t_soil);
            auto h_hfx = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17.sfc.hfx);
            auto h_lh  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17.sfc.lhfx);
            ok_17a = true;
            for (int j = 0; j < c17.ny; ++j) {
                for (int i = 0; i < c17.nx; ++i) {
                    const int gj = c17.ng + j, gi = c17.ng + i;
                    const double ts = static_cast<double>(h_ts(0, gj, gi));
                    if (!std::isfinite(ts) || ts < 180.0 || ts > 350.0) ok_17a = false;
                    if (!std::isfinite(static_cast<double>(h_hfx(0, gj, gi))) ||
                        !std::isfinite(static_cast<double>(h_lh(0, gj, gi)))) ok_17a = false;
                    for (int l = 0; l < SurfaceState::N_SOIL; ++l) {
                        const double tl = static_cast<double>(h_tso(0, l, gj, gi));
                        if (!std::isfinite(tl) || tl < 180.0 || tl > 350.0) ok_17a = false;
                    }
                }
            }
        }

        // 17b. CS08-PPM FP32 overflow check (nc = 3e19 kg^-1 -> sum_dq*sum_dq > FLT_MAX!)
        {
            GridConfig c17b;
            c17b.nx = 16; c17b.ny = 16; c17b.nz = 16;
            c17b.dx = 2000.0; c17b.dy = 2000.0; c17b.z_top = 12000.0;
            Grid g17b(c17b);
            ReferenceState r17b(g17b);
            r17b.init_from_profile(g17b, [](double z) { return 300.0 + 3.0e-3 * z; },
                                   [](double z) { return 0.004 * std::exp(-z / 2500.0); });
            ModelConfig mc17b;
            mc17b.dt = 60.0;
            mc17b.enable_turbulence = false;
            mc17b.enable_microphysics = true;
            mc17b.enable_p3_ice = false;
            GaleSettings gs17b;
            gs17b.cheb_outer_iters = 6;
            gs17b.n_fast_modes = 4;
            State st17b(c17b);
            st17b.init_moisture_from_ref(r17b);
            Kokkos::deep_copy(st17b.u, Real(25.0));
            {
                auto h_nc = Kokkos::create_mirror_view(st17b.nc);
                Kokkos::deep_copy(h_nc, StorageReal(0.0f));
                for (int k = 4; k <= 8; ++k) {
                    for (int j = 5; j <= 10; ++j) {
                        h_nc(0, k, c17b.ng + j, c17b.ng + 6) = StorageReal(1.0e18f);
                        h_nc(0, k, c17b.ng + j, c17b.ng + 7) = StorageReal(3.0e19f);
                        h_nc(0, k, c17b.ng + j, c17b.ng + 8) = StorageReal(2.0e18f);
                    }
                }
                Kokkos::deep_copy(st17b.nc, h_nc);
            }
            Gale3DDycore dyc17b(g17b, r17b, mc17b, gs17b);
            dyc17b.set_diag_interval(1);
            dyc17b.import_from_state(st17b);
            dyc17b.advance(st17b, 2, 60.0);
            Kokkos::fence();
            auto h_nc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17b.nc);
            ok_17b = (dyc17b.last_stats().dry_mass_rel_drift < 1.0e-13);
            for (int k = 0; k < c17b.nz; ++k)
                for (int j = 0; j < c17b.ny; ++j)
                    for (int i = 0; i < c17b.nx; ++i)
                        if (!std::isfinite(static_cast<double>(h_nc(0, k, c17b.ng + j, c17b.ng + i)))) ok_17b = false;
        }

        // 17c. Davies outermost-rim NaN scrub check (NaN*0 and NaN+1*(tgt-NaN) must NOT survive rim overwrite)
        {
            GridConfig c17c;
            c17c.nx = 16; c17c.ny = 16; c17c.nz = 12;
            c17c.dx = 2000.0; c17c.dy = 2000.0; c17c.z_top = 12000.0;
            c17c.bc_x = BoundaryType::Davies;
            c17c.bc_y = BoundaryType::Davies;
            Grid g17c(c17c);
            ReferenceState r17c(g17c);
            r17c.init_from_profile(g17c, [](double z) { return 300.0 + 3.0e-3 * z; },
                                   [](double z) { return 0.005 * std::exp(-z / 2500.0); });
            ModelConfig mc17c;
            mc17c.dt = 60.0;
            mc17c.davies_width = 6;
            mc17c.davies_tau = 180.0;
            mc17c.enable_turbulence = false;
            mc17c.enable_microphysics = true;
            mc17c.enable_p3_ice = true;
            mc17c.enable_p3_2cat_ice = true;
            GaleSettings gs17c;
            gs17c.cheb_outer_iters = 6;
            gs17c.n_fast_modes = 4;
            State st17c(c17c, mc17c);
            st17c.init_moisture_from_ref(r17c);
            st17c.lbc.active = true;
            st17c.lbc.u_tgt.set_constant(Real(0.0));
            st17c.lbc.v_tgt.set_constant(Real(0.0));
            st17c.lbc.w_tgt.set_constant(Real(0.0));
            st17c.lbc.theta_p_tgt.set_constant(Real(0.0));
            st17c.lbc.pi_p_tgt.set_constant(Real(0.0));
            st17c.lbc.qv_tgt.copy_from("p17c.lbc_qv", r17c.qv_bar, 6);

            Gale3DDycore dyc17c(g17c, r17c, mc17c, gs17c);
            dyc17c.import_from_state(st17c);
            // Inject NaN strictly on the i=0 rim hydrometeors (step 0 has u=v=w=0 so dynamics won't spread them)
            const StorageReal qnan_s = StorageReal(std::numeric_limits<float>::quiet_NaN());
            auto h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qc);
            auto h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qi);
            auto h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qi2);
            h_qc(0, 4, c17c.ng + 8, c17c.ng)  = qnan_s;
            h_qi(0, 4, c17c.ng + 8, c17c.ng)  = qnan_s;
            h_qi2(0, 4, c17c.ng + 8, c17c.ng) = qnan_s;
            Kokkos::deep_copy(st17c.qc, h_qc);
            Kokkos::deep_copy(st17c.qi, h_qi);
            Kokkos::deep_copy(st17c.qi2, h_qi2);

            dyc17c.step(st17c, 60.0);
            Kokkos::fence();
            h_qc  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qc);
            h_qi  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qi);
            h_qi2 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st17c.qi2);
            ok_17c = std::isfinite(static_cast<double>(h_qc(0, 4, c17c.ng + 8, c17c.ng))) &&
                     (static_cast<double>(h_qc(0, 4, c17c.ng + 8, c17c.ng)) == 0.0) &&
                     std::isfinite(static_cast<double>(h_qi(0, 4, c17c.ng + 8, c17c.ng))) &&
                     (static_cast<double>(h_qi(0, 4, c17c.ng + 8, c17c.ng)) == 0.0) &&
                     std::isfinite(static_cast<double>(h_qi2(0, 4, c17c.ng + 8, c17c.ng))) &&
                     (static_cast<double>(h_qi2(0, 4, c17c.ng + 8, c17c.ng)) == 0.0);
        }

        ok_part17 = ok_17a && ok_17b && ok_17c;
        std::cout << "  Part 17 W0.1 NaN Regression Units: sliver_sfc=" << (ok_17a ? "OK" : "FAIL")
                  << ", ppm_f32_ovf=" << (ok_17b ? "OK" : "FAIL")
                  << ", davies_rim_scrub=" << (ok_17c ? "OK" : "FAIL") << "\n";
    }

    // Part 18: W2.4 Ensemble-Safe Spectral Nudging (n_ens=4 spread_ratio == 1.000) & spec_nudge_tau_s Calibration
    bool ok_part18 = false;
    {
        GridConfig c18;
        c18.nx = 32; c18.ny = 32; c18.nz = 24;
        c18.dx = 20000.0; c18.dy = 20000.0; c18.z_top = 16000.0;
        c18.n_ens = 4;
        c18.bc_x = BoundaryType::Davies;
        c18.bc_y = BoundaryType::Davies;
        Grid g18(c18);
        ReferenceState r18(g18);
        r18.init_from_profile(g18, [](double z) { return 300.0 + 3.5e-3 * z; },
                              [](double z) { return 0.008 * std::exp(-z / 2500.0); });
        ModelConfig mc18;
        mc18.dt = 60.0;
        mc18.enable_spectral_nudging = true;
        mc18.spectral_nudge_wavelength_m = 400000.0;
        mc18.spectral_nudge_tau = 10800.0;
        mc18.enable_microphysics = false;
        mc18.enable_turbulence = false;
        GaleSettings gs18;
        gs18.cheb_outer_iters = 6;
        gs18.n_fast_modes = 4;

        auto make_seeded_state = [&]() {
            State st(c18, mc18);
            st.lbc.active = true;
            st.lbc.u_tgt.set_constant(Real(0.0));
            st.lbc.v_tgt.set_constant(Real(0.0));
            st.lbc.w_tgt.set_constant(Real(0.0));
            st.lbc.theta_p_tgt.set_constant(Real(0.0));
            st.lbc.pi_p_tgt.set_constant(Real(0.0));
            auto h_th = Kokkos::create_mirror_view(st.theta_p);
            auto h_u  = Kokkos::create_mirror_view(st.u);
            auto h_v  = Kokkos::create_mirror_view(st.v);
            Kokkos::deep_copy(h_th, Real(0.0));
            Kokkos::deep_copy(h_u, Real(0.0));
            Kokkos::deep_copy(h_v, Real(0.0));
            const double member_amp[4] = {-1.5, -0.5, 0.5, 1.5};
            for (int e = 0; e < c18.n_ens; ++e) {
                for (int k = 0; k < c18.nz; ++k) {
                    for (int j = 0; j < c18.ny; ++j) {
                        const double cy = std::cos(phys::pi_num * (j + 0.5) / c18.ny);
                        for (int i = 0; i < c18.nx; ++i) {
                            const double cx = std::cos(phys::pi_num * (i + 0.5) / c18.nx);
                            const double syn = 0.5 + 0.5 * cx * cy;
                            const double pert = member_amp[e] * (0.4 + 0.6 * cx * cy);
                            h_th(e, k, c18.ng + j, c18.ng + i) = static_cast<Real>(4.0 * syn + 1.2 * pert);
                        }
                        for (int i = 0; i <= c18.nx; ++i) {
                            const double cx = std::cos(phys::pi_num * static_cast<double>(i) / c18.nx);
                            const double syn = 0.5 + 0.5 * cx * cy;
                            const double pert = member_amp[e] * (0.4 + 0.6 * cx * cy);
                            h_u(e, k, c18.ng + j, c18.ng + i) = static_cast<Real>(6.0 * syn + 2.0 * pert);
                        }
                    }
                    for (int j = 0; j <= c18.ny; ++j) {
                        const double cy = std::cos(phys::pi_num * static_cast<double>(j) / c18.ny);
                        for (int i = 0; i < c18.nx; ++i) {
                            const double cx = std::cos(phys::pi_num * (i + 0.5) / c18.nx);
                            const double syn = 0.5 + 0.5 * cx * cy;
                            const double pert = member_amp[e] * (0.4 + 0.6 * cx * cy);
                            h_v(e, k, c18.ng + j, c18.ng + i) = static_cast<Real>(-4.0 * syn + 1.5 * pert);
                        }
                    }
                }
            }
            Kokkos::deep_copy(st.theta_p, h_th);
            Kokkos::deep_copy(st.u, h_u);
            Kokkos::deep_copy(st.v, h_v);
            return st;
        };

        auto h_zs18 = g18.host_z_s();
        auto measure_spread_and_bias = [&](const State& st,
                                           double& spr_th, double& spr_u, double& spr_v,
                                           double& bias_th, double& bias_u, double& bias_v) {
            auto h_th = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.theta_p);
            auto h_u  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.u);
            auto h_v  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st.v);
            double v_th = 0.0, v_u = 0.0, v_v = 0.0;
            double b_th = 0.0, b_u = 0.0, b_v = 0.0;
            int cnt = 0;
            for (int k = 0; k < c18.nz; ++k) {
                if (static_cast<double>(h_zs18(k, c18.ng, c18.ng)) <= 3500.0) continue;
                for (int j = 0; j < c18.ny; ++j) {
                    for (int i = 0; i < c18.nx; ++i) {
                        const int gj = c18.ng + j, gi = c18.ng + i;
                        double m_th = 0.0, m_u = 0.0, m_v = 0.0;
                        for (int e = 0; e < c18.n_ens; ++e) {
                            m_th += static_cast<double>(h_th(e, k, gj, gi));
                            m_u  += static_cast<double>(h_u(e, k, gj, gi));
                            m_v  += static_cast<double>(h_v(e, k, gj, gi));
                        }
                        m_th /= c18.n_ens; m_u /= c18.n_ens; m_v /= c18.n_ens;
                        b_th += m_th * m_th; b_u += m_u * m_u; b_v += m_v * m_v;
                        for (int e = 0; e < c18.n_ens; ++e) {
                            const double dth = static_cast<double>(h_th(e, k, gj, gi)) - m_th;
                            const double du  = static_cast<double>(h_u(e, k, gj, gi)) - m_u;
                            const double dv  = static_cast<double>(h_v(e, k, gj, gi)) - m_v;
                            v_th += dth * dth; v_u += du * du; v_v += dv * dv;
                        }
                        ++cnt;
                    }
                }
            }
            const double denom = std::max(1, cnt);
            spr_th  = std::sqrt(v_th / (denom * c18.n_ens));
            spr_u   = std::sqrt(v_u  / (denom * c18.n_ens));
            spr_v   = std::sqrt(v_v  / (denom * c18.n_ens));
            bias_th = std::sqrt(b_th / denom);
            bias_u  = std::sqrt(b_u  / denom);
            bias_v  = std::sqrt(b_v  / denom);
        };

        // 18a. Ensemble-mean nudging at tau = 10800 s (4-day calibration): spread_ratio == 1.000 & PBL untouched
        State st18_ref = make_seeded_state();
        double s0_th = 0.0, s0_u = 0.0, s0_v = 0.0, b0_th = 0.0, b0_u = 0.0, b0_v = 0.0;
        measure_spread_and_bias(st18_ref, s0_th, s0_u, s0_v, b0_th, b0_u, b0_v);
        auto h_th_pbl0 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st18_ref.theta_p);

        State st18_10800 = make_seeded_state();
        Gale3DDycore dyc18(g18, r18, mc18, gs18);
        dyc18.set_spec_nudge_tau_s(10800.0);
        dyc18.set_spec_nudge_per_member_lbc(false);
        dyc18.apply_spectral_nudging(st18_10800, 600.0);
        Kokkos::fence();
        double s1_th = 0.0, s1_u = 0.0, s1_v = 0.0, b1_th = 0.0, b1_u = 0.0, b1_v = 0.0;
        measure_spread_and_bias(st18_10800, s1_th, s1_u, s1_v, b1_th, b1_u, b1_v);

        auto h_th_pbl1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st18_10800.theta_p);
        double max_pbl_diff = 0.0;
        for (int e = 0; e < c18.n_ens; ++e) {
            for (int k = 0; k < c18.nz; ++k) {
                if (static_cast<double>(h_zs18(k, c18.ng, c18.ng)) > 1499.0) continue;
                for (int j = 0; j < c18.ny; ++j)
                    for (int i = 0; i < c18.nx; ++i)
                        max_pbl_diff = std::max(max_pbl_diff,
                            std::abs(static_cast<double>(h_th_pbl1(e, k, c18.ng + j, c18.ng + i)) -
                                     static_cast<double>(h_th_pbl0(e, k, c18.ng + j, c18.ng + i))));
            }
        }

        // 18b. Stronger relaxation at tau = 3600 s (still 100% spread preserved!)
        State st18_3600 = make_seeded_state();
        dyc18.set_spec_nudge_tau_s(3600.0);
        dyc18.apply_spectral_nudging(st18_3600, 600.0);
        Kokkos::fence();
        double s2_th = 0.0, s2_u = 0.0, s2_v = 0.0, b2_th = 0.0, b2_u = 0.0, b2_v = 0.0;
        measure_spread_and_bias(st18_3600, s2_th, s2_u, s2_v, b2_th, b2_u, b2_v);

        // 18c. Per-member LBC mode toggle: explicitly damps member spread (< 0.95)
        State st18_pm = make_seeded_state();
        dyc18.set_spec_nudge_per_member_lbc(true);
        dyc18.apply_spectral_nudging(st18_pm, 600.0);
        Kokkos::fence();
        double spm_th = 0.0, spm_u = 0.0, spm_v = 0.0, bpm_th = 0.0, bpm_u = 0.0, bpm_v = 0.0;
        measure_spread_and_bias(st18_pm, spm_th, spm_u, spm_v, bpm_th, bpm_u, bpm_v);

        const double sr_th  = s1_th / std::max(1.0e-12, s0_th);
        const double sr_u   = s1_u  / std::max(1.0e-12, s0_u);
        const double sr_v   = s1_v  / std::max(1.0e-12, s0_v);
        const double sr2_th = s2_th / std::max(1.0e-12, s0_th);
        const double sr_pm  = spm_th / std::max(1.0e-12, s0_th);

        ok_part18 = (dyc18.spec_nudge_tau_s() == 3600.0) &&
                    (std::abs(sr_th - 1.0) < 1.0e-5) &&
                    (std::abs(sr_u  - 1.0) < 1.0e-5) &&
                    (std::abs(sr_v  - 1.0) < 1.0e-5) &&
                    (std::abs(sr2_th - 1.0) < 1.0e-5) &&
                    (b1_th < b0_th) && (b1_u < b0_u) && (b1_v < b0_v) &&
                    (b2_th < b1_th) && (b2_u < b1_u) && (b2_v < b1_v) &&
                    (max_pbl_diff == 0.0) &&
                    (sr_pm < 0.95);
        std::cout << std::fixed << std::setprecision(6)
                  << "  Part 18 W2.4 Ensemble-Safe Spectral Nudging (n_ens=4): spread_ratio(th/u/v)="
                  << sr_th << "/" << sr_u << "/" << sr_v
                  << ", bias(0/10800s/3600s)=" << std::setprecision(3) << b0_th << "/" << b1_th << "/" << b2_th
                  << " K, per_mem_sr=" << sr_pm << ", pbl_diff=" << std::scientific << std::setprecision(1) << max_pbl_diff
                  << " (" << (ok_part18 ? "OK" : "FAIL") << ")\n";
    }

    // Part 19: W2.4 Global DCT-II 2x2 Tile-Sum Exactness (< 1e-12) + W4.3 MPI Halo BF16/km/2-Cat Parity
    bool ok_part19 = false;
    {
        constexpr int Gnx = 32, Gny = 24, Gnz = 20;
        GridConfig c19;
        c19.nx = Gnx; c19.ny = Gny; c19.nz = Gnz;
        c19.dx = 20000.0; c19.dy = 20000.0; c19.z_top = 16000.0;
        c19.bc_x = BoundaryType::Davies;
        c19.bc_y = BoundaryType::Davies;
        Grid g19(c19);
        ReferenceState r19(g19);
        r19.init_from_profile(g19, [](double z) { return 300.0 + 3.5e-3 * z; },
                              [](double z) { return 0.008 * std::exp(-z / 2500.0); });
        ModelConfig mc19;
        mc19.dt = 60.0;
        mc19.enable_spectral_nudging = true;
        mc19.spectral_nudge_wavelength_m = 320000.0;
        mc19.spectral_nudge_tau = 3600.0;
        mc19.enable_microphysics = true;
        mc19.enable_p3_ice = true;
        mc19.enable_p3_2cat_ice = true;
        mc19.enable_turbulence = true;
        GaleSettings gs19;
        gs19.cheb_outer_iters = 6;
        gs19.n_fast_modes = 4;

        auto eval_th = [&](int k, int jg, int ig) {
            return 2.5 * std::cos(phys::pi_num * (ig + 0.5) / Gnx) * std::cos(phys::pi_num * (jg + 0.5) / Gny) +
                   1.1 * std::sin(2.0 * phys::pi_num * (ig + 0.5) / Gnx) + 0.05 * k - 0.7;
        };
        auto eval_u = [&](int k, int jg, int ig) {
            return 8.0 * std::cos(phys::pi_num * static_cast<double>(ig) / Gnx) +
                   2.2 * std::cos(2.0 * phys::pi_num * (jg + 0.5) / Gny) + 0.1 * k;
        };
        auto eval_v = [&](int k, int jg, int ig) {
            return -5.0 * std::cos(phys::pi_num * static_cast<double>(jg) / Gny) +
                   1.7 * std::sin(phys::pi_num * (ig + 0.5) / Gnx) - 0.08 * k;
        };

        auto fill_domain = [&](State& st, const GridConfig& cfg, int is0, int js0) {
            st.lbc.active = true;
            st.lbc.u_tgt.set_constant(Real(0.0));
            st.lbc.v_tgt.set_constant(Real(0.0));
            st.lbc.w_tgt.set_constant(Real(0.0));
            st.lbc.theta_p_tgt.set_constant(Real(0.0));
            st.lbc.pi_p_tgt.set_constant(Real(0.0));
            auto h_th = Kokkos::create_mirror_view(st.theta_p);
            auto h_u  = Kokkos::create_mirror_view(st.u);
            auto h_v  = Kokkos::create_mirror_view(st.v);
            Kokkos::deep_copy(h_th, Real(0.0));
            Kokkos::deep_copy(h_u, Real(0.0));
            Kokkos::deep_copy(h_v, Real(0.0));
            for (int k = 0; k < cfg.nz; ++k) {
                for (int j = 0; j < cfg.ny; ++j) {
                    for (int i = 0; i < cfg.nx; ++i) {
                        h_th(0, k, cfg.ng + j, cfg.ng + i) = static_cast<Real>(eval_th(k, js0 + j, is0 + i));
                    }
                    for (int i = 0; i <= cfg.nx; ++i) {
                        h_u(0, k, cfg.ng + j, cfg.ng + i) = static_cast<Real>(eval_u(k, js0 + j, is0 + i));
                    }
                }
                for (int j = 0; j <= cfg.ny; ++j) {
                    for (int i = 0; i < cfg.nx; ++i) {
                        h_v(0, k, cfg.ng + j, cfg.ng + i) = static_cast<Real>(eval_v(k, js0 + j, is0 + i));
                    }
                }
            }
            Kokkos::deep_copy(st.theta_p, h_th);
            Kokkos::deep_copy(st.u, h_u);
            Kokkos::deep_copy(st.v, h_v);
        };

        // 19a. Single-rank global DCT-II reference
        State st19_glob(c19, mc19);
        fill_domain(st19_glob, c19, 0, 0);
        Gale3DDycore dyc19_glob(g19, r19, mc19, gs19);
        dyc19_glob.apply_spectral_nudging(st19_glob, 600.0);
        Kokkos::fence();

        const int k_st = dyc19_glob.nudge_k_start();
        const int nmx  = dyc19_glob.nudge_nmx();
        const int nmy  = dyc19_glob.nudge_nmy();
        auto h_c_glob  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dyc19_glob.last_dct_coeff());

        // 19b. 2x2 distributed tile sum decomposition (mirrors exact multi-GPU MPI_Allreduce!)
        std::vector<double> c_sum(static_cast<size_t>(3 * Gnz * nmy * nmx), 0.0);
        auto c_idx = [&](int f, int k, int my, int mx) -> size_t {
            return ((static_cast<size_t>(f) * Gnz + k) * nmy + my) * nmx + mx;
        };

        bool ok_tiles_dims = true;
        for (int cy = 0; cy < 2; ++cy) {
            int lny = 0, js0 = 0;
            echo::mpi::DomainDecomp::partition_1d(Gny, 2, cy, lny, js0);
            for (int cx = 0; cx < 2; ++cx) {
                int lnx = 0, is0 = 0;
                echo::mpi::DomainDecomp::partition_1d(Gnx, 2, cx, lnx, is0);
                GridConfig cloc = c19;
                cloc.nx = lnx; cloc.ny = lny;
                Grid gloc(cloc);
                ReferenceState rloc(gloc);
                rloc.init_from_profile(gloc, [](double z) { return 300.0 + 3.5e-3 * z; },
                                       [](double z) { return 0.008 * std::exp(-z / 2500.0); });
                State stloc(cloc, mc19);
                fill_domain(stloc, cloc, is0, js0);
                Gale3DDycore dycloc(gloc, rloc, mc19, gs19);
                dycloc.set_global_dct_domain(Gnx, Gny, is0, js0);
                dycloc.apply_spectral_nudging(stloc, 600.0);
                Kokkos::fence();
                if (dycloc.nudge_nmx() != nmx || dycloc.nudge_nmy() != nmy || dycloc.nudge_k_start() != k_st) {
                    ok_tiles_dims = false;
                }
                auto h_c_loc = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, dycloc.last_dct_coeff());
                for (int f = 0; f < 3; ++f)
                    for (int k = k_st; k < Gnz; ++k)
                        for (int my = 0; my < nmy; ++my)
                            for (int mx = 0; mx < nmx; ++mx)
                                c_sum[c_idx(f, k, my, mx)] += h_c_loc(f, k, my, mx);
            }
        }

        double max_abs_diff = 0.0, max_ref_mag = 0.0;
        for (int f = 0; f < 3; ++f) {
            for (int k = k_st; k < Gnz; ++k) {
                for (int my = 0; my < nmy; ++my) {
                    for (int mx = 0; mx < nmx; ++mx) {
                        const double ref_v = h_c_glob(f, k, my, mx);
                        const double sum_v = c_sum[c_idx(f, k, my, mx)];
                        max_ref_mag  = std::max(max_ref_mag, std::abs(ref_v));
                        max_abs_diff = std::max(max_abs_diff, std::abs(sum_v - ref_v));
                    }
                }
            }
        }
        const double dct_rel_err = max_abs_diff / std::max(1.0e-30, max_ref_mag);

        // 19c. W4.3 GaleMpiHalo API + BF16/StorageReal/km/tke/2-cat P3 + allreduce_sum_array check
        GaleMpiHalo mpi_h;
        const GridConfig loc_cfg = mpi_h.init(c19);
        State st_mpi(loc_cfg, mc19);
        Kokkos::deep_copy(st_mpi.qc, StorageReal(1.25e-3f));
        Kokkos::deep_copy(st_mpi.qi2, StorageReal(2.5e-4f));
        Kokkos::deep_copy(st_mpi.km, StorageReal(12.5f));
        Kokkos::deep_copy(st_mpi.tke, Real(0.5));
        mpi_h.exchange_state_halos(st_mpi, true, 3);
        mpi_h.exchange_field_4d(st_mpi.qc, 3);
        mpi_h.exchange_field_4d(st_mpi.km, 3);
        double red_arr[4] = {1.5, -2.25, 3.75, 4.0};
        mpi_h.allreduce_sum_array(red_arr, 4);
        auto h_qc_m  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_mpi.qc);
        auto h_km_m  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_mpi.km);
        auto h_qi2_m = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st_mpi.qi2);
        const bool ok_mpi_api = (mpi_h.global_nx() == Gnx) && (mpi_h.global_ny() == Gny) &&
                                (std::abs(red_arr[0] - 1.5) < 1.0e-14) &&
                                (std::abs(red_arr[2] - 3.75) < 1.0e-14) &&
                                (static_cast<double>(h_qc_m(0, 4, loc_cfg.ng + 2, loc_cfg.ng + 2)) > 1.0e-3) &&
                                (static_cast<double>(h_qi2_m(0, 4, loc_cfg.ng + 2, loc_cfg.ng + 2)) > 2.0e-4) &&
                                (static_cast<double>(h_km_m(0, 4, loc_cfg.ng + 2, loc_cfg.ng + 2)) > 10.0);

        ok_part19 = ok_tiles_dims && (nmx >= 2) && (nmy >= 2) && (max_ref_mag > 1.0) &&
                    (dct_rel_err < 1.0e-12) && ok_mpi_api;
        std::cout << std::scientific << std::setprecision(2)
                  << "  Part 19 W2.4/W4.3 Global DCT-II 2x2 Tile-Sum & MPI Halo: modes=" << nmx << "x" << nmy
                  << ", rel_err=" << dct_rel_err << " (<1e-12), mpi_halo_api=" << (ok_mpi_api ? "OK" : "FAIL")
                  << " (" << (ok_part19 ? "OK" : "FAIL") << ")\n";
    }

    // Part 20: W4.3 1.0 km (dx=1000 m, dt=30 s) Explicit Storm-Scale Steep-Terrain + Moist Convection Stability Gate
    bool ok_part20 = false;
    {
        GridConfig c20;
        c20.nx = 32; c20.ny = 32; c20.nz = 50;
        c20.dx = 1000.0; c20.dy = 1000.0;
        c20.z_top = 20000.0;
        c20.dz_stretch = 2.0;
        c20.sleve_s1 = 10000.0;
        c20.sleve_s2 = 3000.0;
        c20.bc_x = BoundaryType::Periodic;
        c20.bc_y = BoundaryType::Periodic;
        Grid g20(c20);
        {
            // Sharp 1.0 km storm-scale steep mountain ridge (1800 m peak, ~28% max slope)
            auto h_top = Kokkos::create_mirror_view(g20.h_topo);
            for (int j = 0; j < c20.ny_tot(); ++j) {
                const double dy_m = (j - c20.ng - 16.0) * c20.dy;
                for (int i = 0; i < c20.nx_tot(); ++i) {
                    const double dx_m = (i - c20.ng - 16.0) * c20.dx;
                    const double r2 = (dx_m * dx_m) / (4500.0 * 4500.0) + (dy_m * dy_m) / (6500.0 * 6500.0);
                    h_top(j, i) = static_cast<Real>(1800.0 / (1.0 + r2));
                }
            }
            g20.set_terrain(h_top);
        }
        ReferenceState r20(g20);
        r20.init_from_profile(g20,
                              [](double z) {
                                  if (z <= 12000.0) return 300.0 + 3.2e-3 * z;
                                  return 338.4 + 1.4e-2 * (z - 12000.0);
                              },
                              [](double z) { return 0.013 * std::exp(-z / 2600.0); });

        ModelConfig mc20;
        mc20.dt = 30.0;
        mc20.rayleigh_depth = 4500.0;
        mc20.rayleigh_tau = 240.0;
        mc20.enable_turbulence = true;
        mc20.smag_cs = 0.20;
        mc20.enable_pbl_tke = false;
        mc20.enable_surface = false;
        mc20.enable_radiation = false;
        mc20.enable_microphysics = true;
        mc20.enable_p3_ice = true;
        mc20.enable_p3_2cat_ice = true;
        mc20.gale.alpha_si = 0.55;
        mc20.gale.cheb_outer_iters = 8;
        mc20.gale.n_fast_modes = 12;
        mc20.gale.enable_ab2_traj = true;

        State st20(c20, mc20);
        st20.init_moisture_from_ref(r20);
        {
            auto h_u   = Kokkos::create_mirror_view(st20.u);
            auto h_thp = Kokkos::create_mirror_view(st20.theta_p);
            auto h_qv  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.qv);
            auto h_qc  = Kokkos::create_mirror_view(st20.qc);
            auto h_nc  = Kokkos::create_mirror_view(st20.nc);
            auto h_zs  = g20.host_z_s();
            Kokkos::deep_copy(h_u, Real(12.0));
            Kokkos::deep_copy(h_thp, Real(0.0));
            Kokkos::deep_copy(h_qc, StorageReal(0.0f));
            Kokkos::deep_copy(h_nc, StorageReal(0.0f));
            for (int j = 0; j < c20.ny_tot(); ++j) {
                const double dy_b = (j - c20.ng - 16.0) * c20.dy;
                for (int i = 0; i < c20.nx_tot(); ++i) {
                    const double dx_b = (i - c20.ng - 10.0) * c20.dx;
                    for (int k = 0; k < c20.nz; ++k) {
                        const double z = static_cast<double>(h_zs(k, j, i));
                        const double dz_b = z - 2800.0;
                        const double r2 = (dx_b * dx_b + dy_b * dy_b) / (3200.0 * 3200.0) +
                                          (dz_b * dz_b) / (1500.0 * 1500.0);
                        if (r2 < 1.0) {
                            const double c = std::cos(0.5 * phys::pi_num * std::sqrt(r2));
                            const double env = c * c;
                            h_thp(0, k, j, i) = static_cast<Real>(3.0 * env);
                            h_qv(0, k, j, i)  = static_cast<Real>(static_cast<double>(h_qv(0, k, j, i)) + 0.0025 * env);
                            h_qc(0, k, j, i)  = StorageReal(static_cast<float>(0.0012 * env));
                            h_nc(0, k, j, i)  = StorageReal(static_cast<float>(2.0e8 * env));
                        }
                    }
                }
            }
            Kokkos::deep_copy(st20.u, h_u);
            Kokkos::deep_copy(st20.theta_p, h_thp);
            Kokkos::deep_copy(st20.qv, h_qv);
            Kokkos::deep_copy(st20.qc, h_qc);
            Kokkos::deep_copy(st20.nc, h_nc);
        }

        Gale3DDycore dyc20(g20, r20, mc20, mc20.gale);
        dyc20.set_diag_interval(1);
        dyc20.import_from_state(st20);
        double max_helm20 = 0.0;
        for (int s = 0; s < 20; ++s) {
            dyc20.step(st20, 30.0);
            max_helm20 = std::max(max_helm20, dyc20.last_stats().helm_rel_res);
        }
        Kokkos::fence();

        auto h_u20   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.u);
        auto h_w20   = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.w);
        auto h_th20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.theta_p);
        auto h_pi20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.pi_p);
        auto h_qv20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.qv);
        auto h_qc20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.qc);
        auto h_qr20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.qr);
        auto h_qi20  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, st20.qi);
        bool all_fin = true;
        double max_w20 = 0.0, max_hydro20 = 0.0;
        for (int k = 0; k < c20.nz; ++k) {
            for (int j = 0; j < c20.ny; ++j) {
                for (int i = 0; i < c20.nx; ++i) {
                    const int gj = c20.ng + j, gi = c20.ng + i;
                    const double uu = static_cast<double>(h_u20(0, k, gj, gi));
                    const double ww = static_cast<double>(h_w20(0, k, gj, gi));
                    const double th = static_cast<double>(h_th20(0, k, gj, gi));
                    const double pp = static_cast<double>(h_pi20(0, k, gj, gi));
                    const double qv = static_cast<double>(h_qv20(0, k, gj, gi));
                    const double qc = static_cast<double>(h_qc20(0, k, gj, gi));
                    const double qr = static_cast<double>(h_qr20(0, k, gj, gi));
                    const double qi = static_cast<double>(h_qi20(0, k, gj, gi));
                    if (!std::isfinite(uu) || !std::isfinite(ww) || !std::isfinite(th) ||
                        !std::isfinite(pp) || !std::isfinite(qv) || !std::isfinite(qc) ||
                        !std::isfinite(qr) || !std::isfinite(qi)) {
                        all_fin = false;
                    }
                    max_w20     = std::max(max_w20, std::abs(ww));
                    max_hydro20 = std::max(max_hydro20, qc + qr + qi);
                }
            }
        }
        const auto& st20_stats = dyc20.last_stats();
        ok_part20 = all_fin &&
                    (st20_stats.dry_mass_rel_drift < 1.0e-13) &&
                    (max_helm20 <= 2.5e-4) &&
                    (st20_stats.water_rel_drift < 1.0e-6) &&
                    (max_w20 > 1.0 && max_w20 < 45.0) &&
                    (max_hydro20 > 1.0e-5);
        std::cout << std::scientific << std::setprecision(2)
                  << "  Part 20 W4.3 1.0km Storm-Scale Steep+Moist (20x30s): dd=" << st20_stats.dry_mass_rel_drift
                  << ", max_helm=" << max_helm20
                  << ", wat_drift=" << st20_stats.water_rel_drift
                  << ", max|w|=" << std::fixed << std::setprecision(2) << max_w20
                  << " m/s, max_qhyd=" << std::scientific << max_hydro20
                  << " (" << (ok_part20 ? "OK" : "FAIL") << ")\n";
    }

    const bool ok = ok_part1 && ok_part2 && ok_part3 && ok_part4 && ok_part5 && ok_part6 && ok_part7 &&
                    ok_part8 && ok_part9 && ok_part10 && ok_part11 && ok_part12 && ok_part13 && ok_part14 &&
                    ok_part15 && ok_part16 && ok_part17 && ok_part18 && ok_part19 && ok_part20;
    std::cout << (ok ? "  [PASS] Gate 1F verified!\n" : "  [FAIL] Gate 1F failed!\n");
    return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        const auto t_start = std::chrono::steady_clock::now();
        std::cout << "=====================================================================\n";
        std::cout << "  ECHO-GALE Gate 1 3D Crucible Verification Suite (bench_gale_3d)\n";
        std::cout << "=====================================================================\n";

        const bool ok_a = run_gate_1a();
        const bool ok_b = run_gate_1b();
        const bool ok_c = run_gate_1c();
        const bool ok_d = run_gate_1d();
        const bool ok_e = run_gate_1e();
        const bool ok_f = run_gate_1f();

        const auto t_end = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(t_end - t_start).count();

        std::cout << "\n---------------------------------------------------------------------\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "Total Gate 1 suite wall time: " << total_s << " s\n";
        if (ok_a && ok_b && ok_c && ok_d && ok_e && ok_f) {
            std::cout << "[ALL PASS] ECHO-GALE Gate 1 (1A-1F) passed all verification criteria!\n";
        } else {
            std::cerr << "[FAIL] One or more Gate 1 checks failed ("
                      << "1A=" << ok_a << " 1B=" << ok_b << " 1C=" << ok_c
                      << " 1D=" << ok_d << " 1E=" << ok_e << " 1F=" << ok_f << ")\n";
            ret = 1;
        }
    }
    Kokkos::finalize();
    return ret;
}
