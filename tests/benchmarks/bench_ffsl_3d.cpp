#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_helmholtz_3d.hpp"
#include "dynamics/ffsl/ffsl_qdeim.hpp"
#include "dynamics/ffsl/ffsl_tucker.hpp"
#include "dynamics/ffsl/ffsl_types.hpp"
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
using namespace echo::ffsl;

// =============================================================================
// 3-Slab Lossless Integer-Shift Tucker + Pinned-Constant Q-DEIM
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
// 3D Resting Steep SLEVE Mountain Hydrostatic Balance (10 steps, dt=60s)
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

    FfslSettings gs;
    gs.cheb_outer_iters = 8;

    State state(gcfg);
    Ffsl3DDycore dycore(grid, ref, mcfg, gs);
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
// 3D 45-deg-Rotated Supercell (Wet-Cell P3 + 2D Smag + 6th-Order + d(pi'))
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

    FfslSettings gs;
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

    Ffsl3DDycore dycore(grid, ref, mcfg, gs);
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
// 3D Great Lakes Lake-Effect Snowband (Full 4-Physics + Q-DEIM + RH Guard)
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

    FfslSettings gs;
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

    Ffsl3DDycore dycore(grid, ref, mcfg, gs);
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
// Open-Boundary 40 m/s Winter Jet Stream Stability (Davies LBC + P3 + Smag)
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

    FfslSettings gs;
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

    Ffsl3DDycore dycore(grid, ref, mcfg, gs);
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

    FfslSettings fgs = gs;
    fgs.cheb_outer_iters = 5;  // Match operational config (mg_vcycles = 1, 5 outer Cheb iters)

    Ffsl3DDycore fdycore(fgrid, fref, mcfg, fgs);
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

}  // namespace

bool run_ffsl_3d_stress_suite();

int main(int argc, char* argv[]) {
    int ret = 0;
    Kokkos::initialize(argc, argv);
    {
        const auto t_start = std::chrono::steady_clock::now();
        std::cout << "=====================================================================\n";
        std::cout << "  ECHO FFSL Gate 1 3D Crucible Verification Suite (bench_ffsl_3d)\n";
        std::cout << "=====================================================================\n";

        const bool ok_a = run_gate_1a();
        const bool ok_b = run_gate_1b();
        const bool ok_c = run_gate_1c();
        const bool ok_d = run_gate_1d();
        const bool ok_e = run_gate_1e();
        const bool ok_f = run_ffsl_3d_stress_suite();

        const auto t_end = std::chrono::steady_clock::now();
        const double total_s = std::chrono::duration<double>(t_end - t_start).count();

        std::cout << "\n---------------------------------------------------------------------\n";
        std::cout << std::fixed << std::setprecision(2)
                  << "Total Gate 1 suite wall time: " << total_s << " s\n";
        if (ok_a && ok_b && ok_c && ok_d && ok_e && ok_f) {
            std::cout << "[ALL PASS] ECHO FFSL Gate 1 (1A-1F) passed all verification criteria!\n";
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
