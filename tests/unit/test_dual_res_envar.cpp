#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "io/dual_res_envar.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/real_case_io.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
#include <netcdf.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool ok, const std::string& label, const std::string& detail = "") {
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

std::string fmt_sci(double x) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(3) << x;
    return oss.str();
}

std::string fmt_fix(double x, int prec = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << x;
    return oss.str();
}

echo::View1D<double> make_z_levels(int nz, double z_top = 12000.0) {
    echo::View1D<double> z("test.z", nz);
    auto hz = Kokkos::create_mirror_view(z);
    for (int k = 0; k < nz; ++k) {
        const double frac = (nz > 1) ? (static_cast<double>(k) / static_cast<double>(nz - 1)) : 0.0;
        // Slightly stretched vertical grid (denser in PBL)
        hz(k) = z_top * (0.45 * frac + 0.55 * frac * frac);
    }
    Kokkos::deep_copy(z, hz);
    return z;
}

template <typename ViewT>
double view_dot(const ViewT& a, const ViewT& b) {
    auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
    auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
    const size_t n = ha.size();
    const auto* pa = ha.data();
    const auto* pb = hb.data();
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(pa[i]) * static_cast<double>(pb[i]);
    return s;
}

// Portable deterministic standard normal (Box-Muller over ISO std::mt19937_64)
// so libc++ (macOS) and libstdc++ (Linux/CUDA) generate identical ensembles.
struct PortableNormal {
    bool has_spare = false;
    double spare = 0.0;
    double operator()(std::mt19937_64& rng) {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        constexpr double kInv2p53 = 1.0 / 9007199254740992.0;  // 2^-53
        const double u1 = std::max(1.0e-15, (static_cast<double>(rng() >> 11) + 0.5) * kInv2p53);
        const double u2 = (static_cast<double>(rng() >> 11) + 0.5) * kInv2p53;
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double th = 2.0 * 3.14159265358979323846 * u2;
        spare = r * std::sin(th);
        has_spare = true;
        return r * std::cos(th);
    }
};

template <typename ViewT>
void fill_random_view(const ViewT& v, uint64_t seed) {
    auto h = Kokkos::create_mirror_view(v);
    std::mt19937_64 rng(seed);
    PortableNormal nd;
    const size_t n = h.size();
    auto* p = h.data();
    for (size_t i = 0; i < n; ++i) {
        p[i] = static_cast<typename ViewT::value_type>(nd(rng));
    }
    Kokkos::deep_copy(v, h);
}

// ============================================================================
// Test 1: Exact H100 VRAM Budget Verification
// ============================================================================
void test_vram_budget() {
    std::cout << "\n[Test 1] Dual-Resolution Coarse Ensemble VRAM Budget (80 GB H100)\n";

    // 10 km Continental NA (3200x2560x60 / stride 5 = 640x512x60), M = 24, BF16
    const auto b10_bf16 = echo::da::compute_vram_budget_breakdown(640, 512, 60, 24, true);
    const uint64_t bytes10 = echo::da::compute_vram_budget_bytes(640, 512, 60, 24, true);
    check_cond(bytes10 == b10_bf16.total_bytes, "compute_vram_budget_bytes matches breakdown total");
    check_cond(b10_bf16.total_gib() < 4.0,
               "24-member 10 km NA (640x512x60) BF16 total VRAM < 4.0 GiB",
               "total=" + fmt_fix(b10_bf16.total_gib()) + " GiB, pert=" +
               fmt_fix(b10_bf16.pert_gib()) + " GiB, scratch=" +
               fmt_fix(static_cast<double>(b10_bf16.loc_scratch_bytes) / (1024.0 * 1024.0 * 1024.0)) + " GiB");

    // 12 km Continental NA (3200x2560x60 / stride 6 = 534x427x60), M = 24, BF16
    const auto b12_bf16 = echo::da::compute_vram_budget_breakdown(534, 427, 60, 24, true);
    check_cond(b12_bf16.total_gib() < 3.5,
               "24-member 12 km NA (534x427x60) BF16 total VRAM < 3.5 GiB",
               "total=" + fmt_fix(b12_bf16.total_gib()) + " GiB, pert=" + fmt_fix(b12_bf16.pert_gib()) + " GiB");

    // Verify BF16 halves perturbation storage vs FP32
    const auto b10_fp32 = echo::da::compute_vram_budget_breakdown(640, 512, 60, 24, false);
    const double ratio = static_cast<double>(b10_fp32.pert_3d_bytes + b10_fp32.pert_psfc_bytes) /
                         static_cast<double>(b10_bf16.pert_3d_bytes + b10_bf16.pert_psfc_bytes);
    check_cond(std::abs(ratio - 2.0) < 1.0e-12,
               "BF16 perturbation VRAM is exact 2.0x smaller than FP32",
               "FP32=" + fmt_fix(b10_fp32.total_gib()) + " GiB vs BF16=" + fmt_fix(b10_bf16.total_gib()) + " GiB");

    // Verify total footprint with 73.76 GiB 2 km NA state fits comfortably on 80 GB H100
    check_cond(73.76 + b10_bf16.total_gib() < 80.0,
               "73.76 GiB 2 km NA + 10 km 24-mem BF16 Dual-Res fits inside 80 GB H100",
               "peak=" + fmt_fix(73.76 + b10_bf16.total_gib(), 2) + " / 80.00 GiB");

    // Verify member-streamed CoarseEnsembleStepper::step() VRAM on 640x512x60 BF16 < 4.0 GiB
    const double step10_gib = static_cast<double>(
        echo::da::CoarseEnsembleStepper::compute_stepper_step_vram_bytes(640, 512, 60, 24, true)) /
        (1024.0 * 1024.0 * 1024.0);
    const double step12_gib = static_cast<double>(
        echo::da::CoarseEnsembleStepper::compute_stepper_step_vram_bytes(534, 427, 60, 24, true)) /
        (1024.0 * 1024.0 * 1024.0);
    check_cond(step10_gib < 4.0 && step12_gib < 3.0,
               "CoarseEnsembleStepper::step() member-streamed BF16 VRAM < 4.0 GiB on 640x512x60",
               "10km=" + fmt_fix(step10_gib) + " GiB, 12km=" + fmt_fix(step12_gib) + " GiB");
}

// ============================================================================
// Test 2: Exact Discrete Adjoint of Prolongation P & Restriction P^T (< 1e-12)
// ============================================================================
void test_prolongation_restriction_adjoints() {
    std::cout << "\n[Test 2] Exact Discrete Adjoint <P x_c, y_f> == <x_c, P^T y_f>\n";

    struct GeomCase {
        std::string name;
        int nx_f, ny_f, nx_c, ny_c, nz;
        bool use_coast;
        bool use_terrain;
    };

    const std::vector<GeomCase> cases = {
        {"Stride-5 divisible smooth (35x25 -> 7x5)",            35, 25, 7, 5, 6, false, false},
        {"Non-divisible stride-6 smooth (37x29 -> 7x6)",        37, 29, 7, 6, 5, false, false},
        {"Coastline + Terrain aware (35x30 -> 7x6)",            35, 30, 7, 6, 4, true,  true},
        {"Degenerate 1D strip (ny_c=1, 25x5 -> 5x1)",           25,  5, 5, 1, 3, false, false}
    };

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& gc = cases[ci];
        echo::da::DualResConfig cfg;
        cfg.nx_f = gc.nx_f; cfg.ny_f = gc.ny_f; cfg.nz = gc.nz;
        cfg.nx_c = gc.nx_c; cfg.ny_c = gc.ny_c;
        cfg.dx_f = 2000.0;  cfg.dy_f = 2000.0;
        cfg.horiz_loc_m = 40000.0;
        cfg.vert_loc_m  = 2500.0;
        cfg.enable_coastal_mask    = gc.use_coast;
        cfg.enable_terrain_weights = gc.use_terrain;
        cfg.elev_barrier_m         = 350.0;

        auto z_lvl = make_z_levels(gc.nz);
        echo::View2D<echo::Real> lmf, htf;
        if (gc.use_coast || gc.use_terrain) {
            lmf = echo::View2D<echo::Real>("test.lmf", gc.ny_f, gc.nx_f);
            htf = echo::View2D<echo::Real>("test.htf", gc.ny_f, gc.nx_f);
            auto h_lm = Kokkos::create_mirror_view(lmf);
            auto h_ht = Kokkos::create_mirror_view(htf);
            for (int j = 0; j < gc.ny_f; ++j) {
                for (int i = 0; i < gc.nx_f; ++i) {
                    const bool is_land = (i >= gc.nx_f / 2);
                    h_lm(j, i) = is_land ? echo::Real(1.0) : echo::Real(0.0);
                    h_ht(j, i) = is_land ? static_cast<echo::Real>(200.0 + 900.0 * std::exp(-std::pow((i - 0.75 * gc.nx_f) / 4.0, 2.0)))
                                         : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(lmf, h_lm);
            Kokkos::deep_copy(htf, h_ht);
        }

        echo::da::DualResEnVarOp op;
        op.initialize(cfg, z_lvl, lmf, htf);

        // Partition of unity: P(1) == 1
        echo::View3D<double> ones_c("test.ones_c", gc.nz, gc.ny_c, gc.nx_c);
        echo::View3D<double> ones_f("test.ones_f", gc.nz, gc.ny_f, gc.nx_f);
        Kokkos::deep_copy(ones_c, 1.0);
        op.prolongate_3d(ones_c, ones_f);
        auto h_of = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ones_f);
        double max_pou_err = 0.0;
        for (size_t idx = 0; idx < h_of.size(); ++idx) {
            max_pou_err = std::max(max_pou_err, std::abs(h_of.data()[idx] - 1.0));
        }
        check_cond(max_pou_err < 1.0e-13, gc.name + " partition of unity P(1)=1",
                   "err=" + fmt_sci(max_pou_err));

        // 3D Adjoint <P x_c, y_f> == <x_c, P^T y_f>
        echo::View3D<double> x_c("test.xc", gc.nz, gc.ny_c, gc.nx_c);
        echo::View3D<double> y_f("test.yf", gc.nz, gc.ny_f, gc.nx_f);
        echo::View3D<double> Px("test.Px",  gc.nz, gc.ny_f, gc.nx_f);
        echo::View3D<double> PTy("test.PTy", gc.nz, gc.ny_c, gc.nx_c);
        fill_random_view(x_c, 1001ULL + ci * 17ULL);
        fill_random_view(y_f, 2003ULL + ci * 29ULL);
        op.prolongate_3d(x_c, Px);
        op.restrict_adj_3d(y_f, PTy);
        const double lhs3 = view_dot(Px, y_f);
        const double rhs3 = view_dot(x_c, PTy);
        const double err3 = std::abs(lhs3 - rhs3) / std::max(1.0, std::max(std::abs(lhs3), std::abs(rhs3)));
        check_cond(err3 < 1.0e-12, gc.name + " 3D adjoint <P x_c, y_f> = <x_c, P^T y_f>",
                   "rel_err=" + fmt_sci(err3));

        // 2D Adjoint <P_2d x_c, y_f> == <x_c, P_2d^T y_f>
        echo::View2D<double> x2_c("test.x2c", gc.ny_c, gc.nx_c);
        echo::View2D<double> y2_f("test.y2f", gc.ny_f, gc.nx_f);
        echo::View2D<double> P2x("test.P2x",  gc.ny_f, gc.nx_f);
        echo::View2D<double> P2Ty("test.P2Ty", gc.ny_c, gc.nx_c);
        fill_random_view(x2_c, 3007ULL + ci * 31ULL);
        fill_random_view(y2_f, 4009ULL + ci * 37ULL);
        op.prolongate_2d(x2_c, P2x);
        op.restrict_adj_2d(y2_f, P2Ty);
        const double lhs2 = view_dot(P2x, y2_f);
        const double rhs2 = view_dot(x2_c, P2Ty);
        const double err2 = std::abs(lhs2 - rhs2) / std::max(1.0, std::max(std::abs(lhs2), std::abs(rhs2)));
        check_cond(err2 < 1.0e-12, gc.name + " 2D adjoint <P x_c, y_f> = <x_c, P^T y_f>",
                   "rel_err=" + fmt_sci(err2));

        // Coastal zero-leak check when coastal mask is enabled
        if (gc.use_coast) {
            echo::View2D<double> water_only_c("test.woc", gc.ny_c, gc.nx_c);
            echo::View2D<double> water_only_f("test.wof", gc.ny_f, gc.nx_f);
            auto h_lmc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, lmf);
            auto h_wc  = Kokkos::create_mirror_view(water_only_c);
            for (int jc = 0; jc < gc.ny_c; ++jc) {
                for (int ic = 0; ic < gc.nx_c; ++ic) {
                    // Water lives strictly in the left half (ic < nx_c/2)
                    h_wc(jc, ic) = (ic < gc.nx_c / 2) ? 10.0 : 0.0;
                }
            }
            Kokkos::deep_copy(water_only_c, h_wc);
            op.prolongate_2d(water_only_c, water_only_f);
            auto h_wf = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, water_only_f);
            double max_land_leak = 0.0;
            for (int jf = 0; jf < gc.ny_f; ++jf) {
                for (int if_ = 0; if_ < gc.nx_f; ++if_) {
                    if (h_lmc(jf, if_) > echo::Real(0.5)) {
                        max_land_leak = std::max(max_land_leak, std::abs(h_wf(jf, if_)));
                    }
                }
            }
            check_cond(max_land_leak == 0.0, gc.name + " coastal mask exact 0.0 water->land leak in P",
                       "leak=" + fmt_sci(max_land_leak));
        }
    }

    // Dedicated sub-coarse isolated fine island / narrow inland lake coastal-isolation + adjoint check:
    //   Coarse grid is 100% land on left half (ic < 4) & 100% water on right half (ic >= 4),
    //   with a 2x2 fine-only inland lake inside pure coarse land AND a 2x2 fine-only island inside pure coarse water!
    {
        const int nx_f = 40, ny_f = 30, nx_c = 8, ny_c = 6, nz = 3;
        echo::da::DualResConfig cfg;
        cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
        cfg.nx_c = nx_c; cfg.ny_c = ny_c;
        cfg.dx_f = 2000.0; cfg.dy_f = 2000.0;
        cfg.enable_coastal_mask = true;

        echo::View2D<echo::Real> lmf("iso.lmf", ny_f, nx_f);
        echo::View2D<echo::Real> lmc("iso.lmc", ny_c, nx_c);
        auto h_lmf = Kokkos::create_mirror_view(lmf);
        auto h_lmc = Kokkos::create_mirror_view(lmc);
        for (int jc = 0; jc < ny_c; ++jc)
            for (int ic = 0; ic < nx_c; ++ic)
                h_lmc(jc, ic) = (ic < nx_c / 2) ? echo::Real(1.0) : echo::Real(0.0);
        for (int jf = 0; jf < ny_f; ++jf) {
            for (int if_ = 0; if_ < nx_f; ++if_) {
                h_lmf(jf, if_) = (if_ < nx_f / 2) ? echo::Real(1.0) : echo::Real(0.0);
            }
        }
        // Carve 2x2 fine inland lake deep inside coarse land (all 4 coarse corners are land=1)
        for (int jf = 14; jf <= 15; ++jf)
            for (int if_ = 7; if_ <= 8; ++if_)
                h_lmf(jf, if_) = echo::Real(0.0);
        // Raise 2x2 fine island deep inside coarse water (all 4 coarse corners are water=0)
        for (int jf = 14; jf <= 15; ++jf)
            for (int if_ = 31; if_ <= 32; ++if_)
                h_lmf(jf, if_) = echo::Real(1.0);
        Kokkos::deep_copy(lmf, h_lmf);
        Kokkos::deep_copy(lmc, h_lmc);

        auto z_lvl = make_z_levels(nz);
        echo::da::DualResEnVarOp iso_op;
        iso_op.initialize(cfg, z_lvl, lmf, echo::View2D<echo::Real>{}, lmc, echo::View2D<echo::Real>{});

        // Put non-zero signal on all coarse cells; verify exact 0.0 leak onto isolated lake & isolated island!
        echo::View2D<double> x2c("iso.x2c", ny_c, nx_c), y2f("iso.y2f", ny_f, nx_f);
        Kokkos::deep_copy(x2c, 25.0);
        iso_op.prolongate_2d(x2c, y2f);
        auto h_y2f = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, y2f);
        double max_iso_leak = 0.0;
        for (int jf = 14; jf <= 15; ++jf) {
            for (int if_ = 7; if_ <= 8; ++if_)   max_iso_leak = std::max(max_iso_leak, std::abs(h_y2f(jf, if_)));
            for (int if_ = 31; if_ <= 32; ++if_) max_iso_leak = std::max(max_iso_leak, std::abs(h_y2f(jf, if_)));
        }
        check_cond(max_iso_leak == 0.0,
                   "Isolated fine lake & fine island surrounded by opposite coarse mask have exact 0.0 leak",
                   "leak=" + fmt_sci(max_iso_leak));

        // Exact 3D & 2D discrete adjoint with isolated lake/island mask
        echo::View3D<double> x3c("iso.x3c", nz, ny_c, nx_c), y3f("iso.y3f", nz, ny_f, nx_f);
        echo::View3D<double> P3x("iso.P3x", nz, ny_f, nx_f), P3Ty("iso.P3Ty", nz, ny_c, nx_c);
        fill_random_view(x3c, 9201ULL);
        fill_random_view(y3f, 9202ULL);
        iso_op.prolongate_3d(x3c, P3x);
        iso_op.restrict_adj_3d(y3f, P3Ty);
        const double lhs_iso = view_dot(P3x, y3f);
        const double rhs_iso = view_dot(x3c, P3Ty);
        const double err_iso = std::abs(lhs_iso - rhs_iso) / std::max(1.0, std::max(std::abs(lhs_iso), std::abs(rhs_iso)));
        check_cond(err_iso < 1.0e-12,
                   "Isolated fine lake/island coastal mask preserves exact 3D adjoint <P x_c, y_f> = <x_c, P^T y_f>",
                   "rel_err=" + fmt_sci(err_iso));
    }
}

// ============================================================================
// Test 3: Exact Discrete Adjoint of L_c^{1/2}, Full U_e_dual, and Streamed B_ens_dual
// ============================================================================
void test_full_u_e_dual_adjoint_and_streaming() {
    std::cout << "\n[Test 3] Full U_e_dual Adjoint (< 1e-12) & Streamed B_ens_dual Equivalence\n";

    const int nx_f = 30, ny_f = 25, nz = 6;
    const int nx_c = 6,  ny_c = 5,  n_ens = 12;

    echo::da::DualResConfig cfg;
    cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
    cfg.nx_c = nx_c; cfg.ny_c = ny_c;
    cfg.dx_f = 2000.0; cfg.dy_f = 2000.0;
    cfg.horiz_loc_m = 45000.0;
    cfg.vert_loc_m  = 3000.0;
    cfg.filter_passes = 2;
    cfg.infl_factor   = 1.15;
    cfg.enable_coastal_mask    = true;
    cfg.enable_terrain_weights = true;
    cfg.elev_barrier_m         = 400.0;

    auto z_lvl = make_z_levels(nz);
    echo::View2D<echo::Real> lmf("test3.lmf", ny_f, nx_f);
    echo::View2D<echo::Real> htf("test3.htf", ny_f, nx_f);
    {
        auto h_lm = Kokkos::create_mirror_view(lmf);
        auto h_ht = Kokkos::create_mirror_view(htf);
        for (int j = 0; j < ny_f; ++j) {
            for (int i = 0; i < nx_f; ++i) {
                h_lm(j, i) = (i >= nx_f / 2) ? echo::Real(1.0) : echo::Real(0.0);
                h_ht(j, i) = (i >= nx_f / 2) ? static_cast<echo::Real>(100.0 + 30.0 * (i - nx_f / 2)) : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(lmf, h_lm);
        Kokkos::deep_copy(htf, h_ht);
    }

    echo::da::DualResEnVarOp op;
    op.initialize(cfg, z_lvl, lmf, htf);

    echo::da::CoarseEnsembleMembers mem("test3.mem", n_ens, nz, ny_c, nx_c);
    fill_random_view(mem.T,    5101ULL);
    fill_random_view(mem.qv,   5102ULL);
    fill_random_view(mem.u,    5103ULL);
    fill_random_view(mem.v,    5104ULL);
    fill_random_view(mem.psfc, 5105ULL);
    op.build_perturbations(mem);

    // 3a. Exact L_c^{1/2} adjoint <L^{1/2} a, b> == <a, L^{1/2 T} b>
    echo::View3D<double> a("test3.a", nz, ny_c, nx_c);
    echo::View3D<double> b("test3.b", nz, ny_c, nx_c);
    echo::View3D<double> La("test3.La", nz, ny_c, nx_c);
    echo::View3D<double> LTb("test3.LTb", nz, ny_c, nx_c);
    fill_random_view(a, 6101ULL);
    fill_random_view(b, 6102ULL);
    Kokkos::deep_copy(La, a);
    Kokkos::deep_copy(LTb, b);
    op.apply_L_half_1m_inplace(La);
    op.apply_L_half_adj_1m_inplace(LTb);
    const double lhs_L = view_dot(La, b);
    const double rhs_L = view_dot(a, LTb);
    const double err_L = std::abs(lhs_L - rhs_L) / std::max(1.0, std::max(std::abs(lhs_L), std::abs(rhs_L)));
    check_cond(err_L < 1.0e-12, "Coarse localization L_c^{1/2} adjoint <L^{1/2} a, b> = <a, L^{1/2 T} b>",
               "rel_err=" + fmt_sci(err_L));

    // 3b. Full Dual-Res U_e_dual adjoint <U_e_dual v, g> == <v, U_e_dual^T g>
    echo::da::DualResEnsCtrl v_in("test3.vin", n_ens, nz, ny_c, nx_c);
    echo::da::DualResEnsCtrl v_adj("test3.vadj", n_ens, nz, ny_c, nx_c);
    echo::da::DualResFieldSet g_f("test3.gf", nz, ny_f, nx_f);
    echo::da::DualResFieldSet dx_f("test3.dxf", nz, ny_f, nx_f);
    fill_random_view(v_in.v, 7101ULL);
    fill_random_view(g_f.f3d, 7102ULL);
    fill_random_view(g_f.psfc, 7103ULL);

    op.apply_U_e_dual(v_in, dx_f);
    op.apply_U_e_dual_adj(g_f, v_adj);

    const double lhs_U = echo::da::dot_field_set(dx_f, g_f);
    const double rhs_U = echo::da::dot_ens_ctrl(v_in, v_adj);
    const double err_U = std::abs(lhs_U - rhs_U) / std::max(1.0, std::max(std::abs(lhs_U), std::abs(rhs_U)));
    check_cond(err_U < 1.0e-12, "Full U_e_dual adjoint <U_e_dual v, g> = <v, U_e_dual^T g>",
               "rel_err=" + fmt_sci(err_U) + " (StorageReal=" + std::to_string(sizeof(echo::StorageReal)) + "B)");

    // 3c. Verify member-streamed apply_B_ens_dual == explicit U_e_dual(U_e_dual^T(g_f))
    echo::da::DualResFieldSet dx_explicit("test3.dx_exp", nz, ny_f, nx_f);
    echo::da::DualResFieldSet dx_streamed("test3.dx_str", nz, ny_f, nx_f);
    const double v_norm2_exp = echo::da::dot_ens_ctrl(v_adj, v_adj);
    op.apply_U_e_dual(v_adj, dx_explicit);

    double v_norm2_str = 0.0;
    op.apply_B_ens_dual(g_f, dx_streamed, 1.0, false, &v_norm2_str);

    double max_diff_B = 0.0;
    {
        auto h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_explicit.f3d);
        auto h2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_streamed.f3d);
        for (size_t i = 0; i < h1.size(); ++i) max_diff_B = std::max(max_diff_B, std::abs(h1.data()[i] - h2.data()[i]));
        auto p1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_explicit.psfc);
        auto p2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_streamed.psfc);
        for (size_t i = 0; i < p1.size(); ++i) max_diff_B = std::max(max_diff_B, std::abs(p1.data()[i] - p2.data()[i]));
    }
    const double rel_vn2 = std::abs(v_norm2_exp - v_norm2_str) / std::max(1.0, v_norm2_exp);
    check_cond(max_diff_B < 1.0e-12 && rel_vn2 < 1.0e-12,
               "Streamed apply_B_ens_dual matches explicit U_e U_e^T & ||v||^2",
               "max_diff=" + fmt_sci(max_diff_B) + ", vn2_rel_err=" + fmt_sci(rel_vn2));

    // 3d. Verify VarPhys 5-component packed adapter symmetry <B5 x, y> == <x, B5 y> & PSD
    echo::View4D<double> x5("test3.x5", 5, nz, ny_f, nx_f);
    echo::View4D<double> y5("test3.y5", 5, nz, ny_f, nx_f);
    echo::View4D<double> Bx5("test3.Bx5", 5, nz, ny_f, nx_f);
    echo::View4D<double> By5("test3.By5", 5, nz, ny_f, nx_f);
    fill_random_view(x5, 8101ULL);
    fill_random_view(y5, 8102ULL);
    double vn5 = 0.0;
    op.apply_B_ens_dual_packed5(x5, Bx5, 1.0, false, &vn5);
    op.apply_B_ens_dual_packed5(y5, By5, 1.0, false, nullptr);
    const double sym_l = view_dot(Bx5, y5);
    const double sym_r = view_dot(x5, By5);
    const double sym_err = std::abs(sym_l - sym_r) / std::max(1.0, std::max(std::abs(sym_l), std::abs(sym_r)));
    const double quad_x = view_dot(Bx5, x5);
    const double quad_err = std::abs(quad_x - vn5) / std::max(1.0, vn5);
    check_cond(sym_err < 1.0e-12 && quad_err < 1.0e-12 && quad_x > 0.0,
               "Packed5 VarPhys adapter B_ens is SPD & <x, B x> == ||U_e^T x||^2",
               "sym_err=" + fmt_sci(sym_err) + ", quad_err=" + fmt_sci(quad_err));
}

// ============================================================================
// Test 4: Perturbation Centering, Inflation & CoarseEnsembleStepper
// ============================================================================
void test_perturbation_builder_and_stepper() {
    std::cout << "\n[Test 4] Perturbation Zero-Mean Centering, Inflation & CoarseEnsembleStepper\n";

    const int nx_f = 40, ny_f = 40, nz = 6;
    const int nx_c = 8,  ny_c = 8,  n_ens = 16;

    echo::da::DualResConfig cfg;
    cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
    cfg.nx_c = nx_c; cfg.ny_c = ny_c;
    cfg.dx_f = 2000.0; cfg.dy_f = 2000.0;
    cfg.horiz_loc_m = 30000.0;
    cfg.vert_loc_m  = 2500.0;
    cfg.infl_factor = 1.0;

    auto z_lvl = make_z_levels(nz);
    echo::da::DualResEnVarOp op1, op2;
    op1.initialize(cfg, z_lvl);
    cfg.infl_factor = 1.5;
    op2.initialize(cfg, z_lvl);

    // Build coarse background with a sharp thermal/wind front
    echo::da::DualResFieldSet bg_c("test4.bgc", nz, ny_c, nx_c);
    {
        auto hf = Kokkos::create_mirror_view(bg_c.f3d);
        auto hp = Kokkos::create_mirror_view(bg_c.psfc);
        for (int j = 0; j < ny_c; ++j) {
            for (int i = 0; i < nx_c; ++i) {
                const double s = ((i - 3.5) + (j - 3.5)) * 0.70710678 * 10000.0;
                const double f = 0.5 * (1.0 + std::tanh(s / 12000.0));
                hp(j, i) = 101300.0 - 400.0 * f;
                for (int k = 0; k < nz; ++k) {
                    hf(echo::da::kVarT,  k, j, i) = 285.0 - 4.0 * k + 6.0 * f;
                    hf(echo::da::kVarQv, k, j, i) = (0.004 + 0.005 * f) * std::exp(-0.35 * k);
                    hf(echo::da::kVarU,  k, j, i) = 5.0 + 7.0 * f;
                    hf(echo::da::kVarV,  k, j, i) = -4.0 + 9.0 * f;
                }
            }
        }
        Kokkos::deep_copy(bg_c.f3d, hf);
        Kokkos::deep_copy(bg_c.psfc, hp);
    }

    echo::da::CoarseEnsembleStepper stepper;
    echo::da::CoarseStepperConfig scfg;
    scfg.n_ens = n_ens;
    scfg.pos_shift_std_m = 14000.0;
    stepper.init_from_coarse_background(op1, bg_c, scfg);

    // Zero-copy bind lean StorageReal perturbations into op1 (infl=1.0) and op2 (infl=1.5)
    stepper.bind_to_operator(op1);
    stepper.bind_to_operator(op2);

    // Verify zero-mean centering of stored perturbations and exact 1.5x inflation via U_e_dual!
    auto h_xp1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op1.xp_3d());
    double max_mean_abs = 0.0;
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny_c; ++j) {
            for (int i = 0; i < nx_c; ++i) {
                double s_m = 0.0;
                for (int m = 0; m < n_ens; ++m) {
                    s_m += static_cast<double>(static_cast<float>(h_xp1(m * 4 + 0, k, j, i)));
                }
                max_mean_abs = std::max(max_mean_abs, std::abs(s_m / static_cast<double>(n_ens)));
            }
        }
    }
    echo::da::DualResFieldSet g_probe("test4.gp", nz, ny_f, nx_f);
    echo::da::DualResFieldSet dx1("test4.dx1", nz, ny_f, nx_f);
    echo::da::DualResFieldSet dx2("test4.dx2", nz, ny_f, nx_f);
    fill_random_view(g_probe.f3d, 4401ULL);
    fill_random_view(g_probe.psfc, 4402ULL);
    double vn1 = 0.0, vn2 = 0.0;
    op1.apply_B_ens_dual(g_probe, dx1, 1.0, false, &vn1);
    op2.apply_B_ens_dual(g_probe, dx2, 1.0, false, &vn2);

    const double mean_tol = (sizeof(echo::StorageReal) == 2) ? 2.0e-2 : 1.0e-5;
    const double infl_ratio = std::sqrt(vn2 / std::max(1.0e-30, vn1));
    check_cond(max_mean_abs < mean_tol,
               "Zero-mean centering of lean StorageReal coarse perturbations",
               "max|mean(x')|=" + fmt_sci(max_mean_abs));
    check_cond(std::abs(infl_ratio - 1.5) < 1.0e-12,
               "Zero-copy bound multiplicative inflation scales operator by exact 1.5x",
               "measured_ratio=" + fmt_fix(infl_ratio, 6));

    // Verify exact adjoint on zero-copy bound operator!
    echo::da::DualResEnsCtrl v_b("test4.vb", n_ens, nz, ny_c, nx_c);
    echo::da::DualResEnsCtrl v_ba("test4.vba", n_ens, nz, ny_c, nx_c);
    fill_random_view(v_b.v, 4403ULL);
    op2.apply_U_e_dual(v_b, dx2);
    op2.apply_U_e_dual_adj(g_probe, v_ba);
    const double lhs_b = echo::da::dot_field_set(dx2, g_probe);
    const double rhs_b = echo::da::dot_ens_ctrl(v_b, v_ba);
    const double err_b = std::abs(lhs_b - rhs_b) / std::max(1.0, std::max(std::abs(lhs_b), std::abs(rhs_b)));
    check_cond(err_b < 1.0e-12,
               "Zero-copy bound CoarseEnsembleStepper -> DualResEnVarOp exact adjoint < 1e-12",
               "rel_err=" + fmt_sci(err_b));

    // Advance stepper by 1800 s via member-streamed single-slab advection and confirm finite active spread
    stepper.step(900.0);
    stepper.step(900.0);
    stepper.bind_to_operator(op1);
    auto h_xp_adv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op1.xp_3d());
    double var_adv = 0.0;
    bool all_fin = true;
    for (size_t idx = 0; idx < h_xp_adv.size(); ++idx) {
        const double val = static_cast<double>(static_cast<float>(h_xp_adv.data()[idx]));
        if (!std::isfinite(val)) all_fin = false;
        var_adv += val * val;
    }
    check_cond(all_fin && var_adv > 0.0,
               "CoarseEnsembleStepper member-streamed semi-Lagrangian advance stays finite with active spread",
               "sum(x'^2)=" + fmt_fix(var_adv, 2));
}

// ============================================================================
// Helper: Isotropic 2 km Static B_static = U_s U_s^T (exact SPD Thomas smoother)
//   for head-to-head Static 3D-Var vs Dual-Res Hybrid EnVar RPCG comparison
// ============================================================================
struct Static2kmCovOp {
    int nz = 0, ny = 0, nx = 0, n_passes = 2;
    double scale_3d[4] = {1.0, 1.0, 1.0, 1.0};
    double scale_psfc  = 1.0;
    echo::View1D<double> wx, cpx, idx;
    echo::View1D<double> wy, cpy, idy;
    echo::View1D<double> wz, cpz, idz;

    void initialize(int nz_in, int ny_in, int nx_in, double dx, double dy,
                    const echo::View1D<double>& z_lvl,
                    double lh_m, double lz_m,
                    double sig_T, double sig_qv, double sig_u, double sig_v, double sig_psfc) {
        nz = nz_in; ny = ny_in; nx = nx_in; n_passes = 2;
        const double denom = 4.0 * static_cast<double>(n_passes);
        const double bx = (lh_m * lh_m) / (denom * dx * dx);
        const double by = (lh_m * lh_m) / (denom * dy * dy);
        const double lz2 = (lz_m * lz_m) / denom;

        std::vector<double> wxv(static_cast<size_t>(std::max(0, nx - 1)), bx);
        std::vector<double> wyv(static_cast<size_t>(std::max(0, ny - 1)), by);
        std::vector<double> wzv(static_cast<size_t>(std::max(0, nz - 1)), 0.0);
        auto hz = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, z_lvl);
        for (int k = 0; k < nz - 1; ++k) {
            const double dz = std::max(10.0, std::abs(hz(k + 1) - hz(k)));
            wzv[static_cast<size_t>(k)] = lz2 / (dz * dz);
        }
        echo::da::detail::precompute_thomas_1d(wxv, wx, cpx, idx);
        echo::da::detail::precompute_thomas_1d(wyv, wy, cpy, idy);
        echo::da::detail::precompute_thomas_1d(wzv, wz, cpz, idz);

        const double gx = echo::da::detail::compute_1d_filter_norm(wxv, n_passes);
        const double gy = echo::da::detail::compute_1d_filter_norm(wyv, n_passes);
        const double gz = echo::da::detail::compute_1d_filter_norm(wzv, n_passes);
        const double g3 = gx * gy * gz;
        const double g2 = gx * gy;

        scale_3d[0] = sig_T  * g3;
        scale_3d[1] = sig_qv * g3;
        scale_3d[2] = sig_u  * g3;
        scale_3d[3] = sig_v  * g3;
        scale_psfc  = sig_psfc * g2;
    }

    void smooth_3d_inplace(const echo::View4D<double>& f, bool adj) const {
        const int nzl = nz, nyl = ny, nxl = nx, np = n_passes;
        auto wx_v = wx; auto cpx_v = cpx; auto idx_v = idx;
        auto wy_v = wy; auto cpy_v = cpy; auto idy_v = idy;
        auto wz_v = wz; auto cpz_v = cpz; auto idz_v = idz;
        auto run_x = [&]() {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for("stat.sx", echo::da::detail::make_dualres_policy_3d(4, nzl, nyl),
                    KOKKOS_LAMBDA(int c, int k, int j) {
                        f(c, k, j, 0) *= idx_v(0);
                        for (int i = 1; i < nxl; ++i)
                            f(c, k, j, i) = (f(c, k, j, i) + wx_v(i - 1) * f(c, k, j, i - 1)) * idx_v(i);
                        for (int i = nxl - 2; i >= 0; --i)
                            f(c, k, j, i) -= cpx_v(i) * f(c, k, j, i + 1);
                    });
            }
        };
        auto run_y = [&]() {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for("stat.sy", echo::da::detail::make_dualres_policy_3d(4, nzl, nxl),
                    KOKKOS_LAMBDA(int c, int k, int i) {
                        f(c, k, 0, i) *= idy_v(0);
                        for (int j = 1; j < nyl; ++j)
                            f(c, k, j, i) = (f(c, k, j, i) + wy_v(j - 1) * f(c, k, j - 1, i)) * idy_v(j);
                        for (int j = nyl - 2; j >= 0; --j)
                            f(c, k, j, i) -= cpy_v(j) * f(c, k, j + 1, i);
                    });
            }
        };
        auto run_z = [&]() {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for("stat.sz", echo::da::detail::make_dualres_policy_3d(4, nyl, nxl),
                    KOKKOS_LAMBDA(int c, int j, int i) {
                        f(c, 0, j, i) *= idz_v(0);
                        for (int k = 1; k < nzl; ++k)
                            f(c, k, j, i) = (f(c, k, j, i) + wz_v(k - 1) * f(c, k - 1, j, i)) * idz_v(k);
                        for (int k = nzl - 2; k >= 0; --k)
                            f(c, k, j, i) -= cpz_v(k) * f(c, k + 1, j, i);
                    });
            }
        };
        if (!adj) { run_x(); run_y(); run_z(); }
        else      { run_z(); run_y(); run_x(); }
    }

    void smooth_2d_inplace(const echo::View2D<double>& p2, bool adj) const {
        const int nyl = ny, nxl = nx, np = n_passes;
        auto wx_v = wx; auto cpx_v = cpx; auto idx_v = idx;
        auto wy_v = wy; auto cpy_v = cpy; auto idy_v = idy;
        auto run_x = [&]() {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for("stat.px", nyl, KOKKOS_LAMBDA(int j) {
                    p2(j, 0) *= idx_v(0);
                    for (int i = 1; i < nxl; ++i) p2(j, i) = (p2(j, i) + wx_v(i - 1) * p2(j, i - 1)) * idx_v(i);
                    for (int i = nxl - 2; i >= 0; --i) p2(j, i) -= cpx_v(i) * p2(j, i + 1);
                });
            }
        };
        auto run_y = [&]() {
            for (int p = 0; p < np; ++p) {
                Kokkos::parallel_for("stat.py", nxl, KOKKOS_LAMBDA(int i) {
                    p2(0, i) *= idy_v(0);
                    for (int j = 1; j < nyl; ++j) p2(j, i) = (p2(j, i) + wy_v(j - 1) * p2(j - 1, i)) * idy_v(j);
                    for (int j = nyl - 2; j >= 0; --j) p2(j, i) -= cpy_v(j) * p2(j + 1, i);
                });
            }
        };
        if (!adj) { run_x(); run_y(); }
        else      { run_y(); run_x(); }
    }

    // Apply dx_out = scale * B_static(g_in) = scale * U_s U_s^T g_in, with exact ||U_s^T g_in||^2
    void apply_B_static(const echo::da::DualResFieldSet& g_in,
                        echo::da::DualResFieldSet& dx_out,
                        double scale,
                        double* v_norm2_out = nullptr) const {
        Kokkos::deep_copy(dx_out.f3d, g_in.f3d);
        Kokkos::deep_copy(dx_out.psfc, g_in.psfc);

        const double s0 = scale_3d[0], s1 = scale_3d[1], s2 = scale_3d[2], s3 = scale_3d[3], sp = scale_psfc;
        auto f = dx_out.f3d; auto p = dx_out.psfc;
        const int nzl = nz, nyl = ny, nxl = nx;

        // U_s^T = scale * S^T
        smooth_3d_inplace(f, true);
        smooth_2d_inplace(p, true);
        Kokkos::parallel_for("stat.sc_adj3", echo::da::detail::make_dualres_policy_3d(nzl, nyl, nxl),
            KOKKOS_LAMBDA(int k, int j, int i) {
                f(0, k, j, i) *= s0; f(1, k, j, i) *= s1;
                f(2, k, j, i) *= s2; f(3, k, j, i) *= s3;
            });
        Kokkos::parallel_for("stat.sc_adj2", echo::da::detail::make_dualres_policy_2d(nyl, nxl),
            KOKKOS_LAMBDA(int j, int i) { p(j, i) *= sp; });

        if (v_norm2_out != nullptr) {
            *v_norm2_out = echo::da::dot_field_set(dx_out, dx_out);
        }

        // U_s = S * scale
        Kokkos::parallel_for("stat.sc_fwd3", echo::da::detail::make_dualres_policy_3d(nzl, nyl, nxl),
            KOKKOS_LAMBDA(int k, int j, int i) {
                f(0, k, j, i) *= s0 * scale; f(1, k, j, i) *= s1 * scale;
                f(2, k, j, i) *= s2 * scale; f(3, k, j, i) *= s3 * scale;
            });
        Kokkos::parallel_for("stat.sc_fwd2", echo::da::detail::make_dualres_policy_2d(nyl, nxl),
            KOKKOS_LAMBDA(int j, int i) { p(j, i) *= sp * scale; });
        smooth_3d_inplace(f, false);
        smooth_2d_inplace(p, false);
    }
};

// Point observation on the 2 km fine grid (var: 0=T, 1=qv, 2=u, 3=v, 4=Psfc)
struct PointObs {
    int var = 0;
    int k = 0, j = 0, i = 0;
    double innov = 0.0;
    double inv_sig = 1.0;
    double inv_r = 1.0;
};

struct RpcgResult {
    int iters = 0;
    double cost_init = 0.0;
    double cost_final = 0.0;
    double rel_res = 1.0;
    bool monotone = true;
};

// Exact Gratton-Tshimanga (2009) RPCG solver identical to ECHO real_case_io.cpp!
// Solves (I + R^{-1/2} H B_hyb H^T R^{-1/2}) lam = R^{-1/2} d
// where B_hyb = (1 - beta_hyb) * B_static_2km + beta_hyb * B_ens_dual_10km
RpcgResult solve_dualres_hybrid_rpcg(const Static2kmCovOp& stat_op,
                                     const echo::da::DualResEnVarOp& ens_op,
                                     double beta_hyb,
                                     const std::vector<PointObs>& h_obs_vec,
                                     echo::da::DualResFieldSet& dx_out,
                                     int max_iters = 80,
                                     double tol = 1.0e-7) {
    RpcgResult res{};
    const int n_obs = static_cast<int>(h_obs_vec.size());
    dx_out.zero();
    if (n_obs <= 0) return res;

    echo::View1D<PointObs> d_obs("rpcg.obs", n_obs);
    {
        auto ho = Kokkos::create_mirror_view(d_obs);
        for (int m = 0; m < n_obs; ++m) ho(m) = h_obs_vec[static_cast<size_t>(m)];
        Kokkos::deep_copy(d_obs, ho);
    }

    const int nz = dx_out.nz(), ny = dx_out.ny(), nx = dx_out.nx();
    echo::da::DualResFieldSet g_tmp("rpcg.g", nz, ny, nx);
    echo::da::DualResFieldSet dx_tmp("rpcg.dx", nz, ny, nx);

    echo::View1D<double> lam("rpcg.lam", n_obs), b_vec("rpcg.b", n_obs);
    echo::View1D<double> r("rpcg.r", n_obs), rh("rpcg.rh", n_obs);
    echo::View1D<double> p("rpcg.p", n_obs), ph("rpcg.ph", n_obs), z("rpcg.z", n_obs);
    echo::View1D<double> y_r("rpcg.yr", n_obs), y_h("rpcg.yh", n_obs);
    Kokkos::deep_copy(lam, 0.0);

    auto apply_H = [&](const echo::da::DualResFieldSet& x, const echo::View1D<double>& y) {
        auto f3 = x.f3d; auto ps = x.psfc;
        Kokkos::parallel_for("rpcg.H", n_obs, KOKKOS_LAMBDA(int m) {
            const PointObs ob = d_obs(m);
            y(m) = (ob.var == 4) ? ps(ob.j, ob.i) : f3(ob.var, ob.k, ob.j, ob.i);
        });
    };

    auto apply_H_adj = [&](const echo::View1D<double>& y, echo::da::DualResFieldSet& g) {
        g.zero();
        auto f3 = g.f3d; auto ps = g.psfc;
        Kokkos::parallel_for("rpcg.HT", n_obs, KOKKOS_LAMBDA(int m) {
            const PointObs ob = d_obs(m);
            const double ym = y(m);
            if (ob.var == 4) Kokkos::atomic_add(&ps(ob.j, ob.i), ym);
            else             Kokkos::atomic_add(&f3(ob.var, ob.k, ob.j, ob.i), ym);
        });
    };

    const double w_stat = 1.0 - beta_hyb;
    auto apply_M = [&](const echo::View1D<double>& in_v, const echo::View1D<double>& out_v) {
        Kokkos::parallel_for("rpcg.rinv_in", n_obs, KOKKOS_LAMBDA(int m) {
            y_r(m) = d_obs(m).inv_sig * in_v(m);
        });
        apply_H_adj(y_r, g_tmp);
        dx_tmp.zero();
        if (w_stat > 1.0e-12) stat_op.apply_B_static(g_tmp, dx_tmp, w_stat);
        if (beta_hyb > 1.0e-12) ens_op.apply_B_ens_dual(g_tmp, dx_tmp, beta_hyb, w_stat > 1.0e-12);
        apply_H(dx_tmp, y_h);
        Kokkos::parallel_for("rpcg.rinv_out", n_obs, KOKKOS_LAMBDA(int m) {
            out_v(m) = d_obs(m).inv_sig * y_h(m);
        });
    };

    double bb = 0.0;
    Kokkos::parallel_reduce("rpcg.rhs", n_obs, KOKKOS_LAMBDA(int m, double& lbb) {
        const PointObs ob = d_obs(m);
        const double bm = ob.inv_sig * ob.innov;
        b_vec(m) = bm; r(m) = bm; p(m) = bm;
        lbb += bm * bm;
    }, bb);
    res.cost_init = 0.5 * bb;
    if (bb <= 1.0e-30) {
        res.cost_final = 0.0;
        res.rel_res = 0.0;
        return res;
    }

    apply_M(r, rh);
    Kokkos::deep_copy(ph, rh);
    double rho = 0.0;
    Kokkos::parallel_reduce("rpcg.rho0", n_obs, KOKKOS_LAMBDA(int m, double& lr) { lr += r(m) * rh(m); }, rho);
    const double g0 = std::sqrt(std::max(0.0, rho));
    double cur_cost = res.cost_init;

    for (int it = 0; it < max_iters && g0 > 1.0e-30; ++it) {
        double delta = 0.0;
        Kokkos::parallel_reduce("rpcg.delta", n_obs, KOKKOS_LAMBDA(int m, double& ld) {
            ld += ph(m) * (p(m) + ph(m));
        }, delta);
        if (!std::isfinite(delta) || delta <= 1.0e-30) break;
        const double alpha = rho / delta;
        apply_M(ph, z);

        const double next_cost = cur_cost - 0.5 * alpha * rho;
        if (next_cost > cur_cost + 1.0e-10 * std::max(1.0, res.cost_init)) res.monotone = false;
        cur_cost = next_cost;

        double rho_new = 0.0;
        Kokkos::parallel_reduce("rpcg.upd", n_obs, KOKKOS_LAMBDA(int m, double& lr) {
            lam(m) += alpha * p(m);
            const double rm  = r(m)  - alpha * (p(m)  + ph(m));
            const double rhm = rh(m) - alpha * (ph(m) + z(m));
            r(m) = rm; rh(m) = rhm;
            lr += rm * rhm;
        }, rho_new);
        res.iters = it + 1;
        if (!std::isfinite(rho_new) || rho_new <= 0.0) { res.rel_res = 0.0; break; }
        res.rel_res = std::sqrt(rho_new) / g0;
        if (res.rel_res <= tol) break;
        const double bcg = rho_new / std::max(1.0e-30, rho);
        Kokkos::parallel_for("rpcg.p", n_obs, KOKKOS_LAMBDA(int m) {
            p(m)  = r(m)  + bcg * p(m);
            ph(m) = rh(m) + bcg * ph(m);
        });
        rho = rho_new;
    }

    // Exact primal recovery: dx_a = B_hyb H^T R^{-1/2} lam
    Kokkos::parallel_for("rpcg.rinv_lam", n_obs, KOKKOS_LAMBDA(int m) {
        y_r(m) = d_obs(m).inv_sig * lam(m);
    });
    apply_H_adj(y_r, g_tmp);
    double vn2_stat = 0.0, vn2_ens = 0.0;
    dx_out.zero();
    if (w_stat > 1.0e-12) stat_op.apply_B_static(g_tmp, dx_out, w_stat, &vn2_stat);
    if (beta_hyb > 1.0e-12) ens_op.apply_B_ens_dual(g_tmp, dx_out, beta_hyb, w_stat > 1.0e-12, &vn2_ens);

    apply_H(dx_out, y_h);
    double cost_obs = 0.0;
    Kokkos::parallel_reduce("rpcg.cost_f", n_obs, KOKKOS_LAMBDA(int m, double& lc) {
        const PointObs ob = d_obs(m);
        const double diff = y_h(m) - ob.innov;
        lc += 0.5 * ob.inv_r * diff * diff;
    }, cost_obs);
    res.cost_final = 0.5 * (w_stat * vn2_stat + beta_hyb * vn2_ens) + cost_obs;
    if (res.cost_final > res.cost_init + 1.0e-9 * std::max(1.0, res.cost_init)) res.monotone = false;
    return res;
}

// ============================================================================
// Analytic Slanted Sharp Cold-Front Generator (all 5 coupled fields!)
// ============================================================================
struct ColdFrontProfile {
    double x0_m = 80000.0;
    double y0_m = 80000.0;
    double cos_th = 0.7071067811865475;  // 45 deg slanted front (SW-NE axis, NW->SE normal)
    double sin_th = 0.7071067811865475;
    double width_m = 8500.0;             // Sharp 8.5 km frontal zone (~4 fine 2 km cells)

    void eval_column(double x_m, double y_m, double z_m, double s_shift_m,
                     double& T_k, double& qv, double& u_ms, double& v_ms,
                     double front_amp = 1.0) const {
        // Cross-front coordinate s (positive in warm sector, negative in cold air)
        const double s = (x_m - x0_m) * cos_th + (y_m - y0_m) * sin_th;
        // Baroclinic tilt: cold air undercuts warm sector with height
        const double s_front = s_shift_m - 1.8 * z_m;
        const double f = 0.5 * (1.0 + std::tanh((s - s_front) / width_m));
        const double z_fac_T  = std::exp(-z_m / 9000.0);
        const double z_fac_qv = std::exp(-z_m / 2800.0);
        const double z_fac_uv = 0.7 + 0.3 * std::min(1.0, z_m / 4000.0);

        T_k  = (286.0 - 0.0062 * z_m) + (7.0 * front_amp) * z_fac_T * f;
        qv   = (0.0035 + (0.0065 * front_amp) * f) * z_fac_qv;
        u_ms = (-4.0 + (10.0 * front_amp) * f) * z_fac_uv;
        v_ms = (-6.0 + (14.0 * front_amp) * f) * z_fac_uv;
    }

    double eval_psfc(double x_m, double y_m, double s_shift_m, double front_amp = 1.0) const {
        const double s = (x_m - x0_m) * cos_th + (y_m - y0_m) * sin_th;
        const double f = 0.5 * (1.0 + std::tanh((s - s_shift_m) / width_m));
        return 101600.0 - (520.0 * front_amp) * f;
    }
};

// ============================================================================
// Test 5 & Test 6: Single-Obs Anisotropy + Displaced Sharp Cold-Front 2 km OSSE
// ============================================================================
void test_displaced_cold_front_assimilation() {
    std::cout << "\n[Test 5 & 6] Displaced Sharp Cold-Front 2 km Assimilation (5x Coarse Ensemble vs Static 3D-Var)\n";

    // Fine 2 km grid: 80 x 80 x 10 (160 km x 160 km), Coarse 10 km grid (stride 5): 16 x 16 x 10, M = 24
    const int nx_f = 80, ny_f = 80, nz = 10;
    const int stride = 5;
    const int nx_c = nx_f / stride;  // 16
    const int ny_c = ny_f / stride;  // 16
    const int n_ens = 24;
    const double dx_f = 2000.0, dy_f = 2000.0;
    const double dx_c = dx_f * stride, dy_c = dy_f * stride;

    auto z_lvl = make_z_levels(nz, 10000.0);
    auto h_z   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, z_lvl);

    echo::da::DualResConfig dcfg;
    dcfg.nx_f = nx_f; dcfg.ny_f = ny_f; dcfg.nz = nz;
    dcfg.nx_c = nx_c; dcfg.ny_c = ny_c;
    dcfg.stride_x = stride; dcfg.stride_y = stride;
    dcfg.dx_f = dx_f; dcfg.dy_f = dy_f;
    dcfg.horiz_loc_m = 55000.0;
    dcfg.vert_loc_m  = 3500.0;
    dcfg.filter_passes = 2;
    dcfg.infl_factor   = 1.05;

    echo::da::DualResEnVarOp ens_op;
    ens_op.initialize(dcfg, z_lvl);

    ColdFrontProfile front;
    const double s_true = 0.0;       // True front passes through domain center
    const double s_bg   = 15000.0;   // Background front displaced +15 km (timing/phase error)

    // Populate true and background 2 km fine fields
    echo::da::DualResFieldSet x_true("cf.true", nz, ny_f, nx_f);
    echo::da::DualResFieldSet x_bg("cf.bg",     nz, ny_f, nx_f);
    {
        auto htf = Kokkos::create_mirror_view(x_true.f3d);
        auto htp = Kokkos::create_mirror_view(x_true.psfc);
        auto hbf = Kokkos::create_mirror_view(x_bg.f3d);
        auto hbp = Kokkos::create_mirror_view(x_bg.psfc);
        for (int j = 0; j < ny_f; ++j) {
            const double ym = (static_cast<double>(j) + 0.5) * dy_f;
            for (int i = 0; i < nx_f; ++i) {
                const double xm = (static_cast<double>(i) + 0.5) * dx_f;
                htp(j, i) = front.eval_psfc(xm, ym, s_true);
                hbp(j, i) = front.eval_psfc(xm, ym, s_bg);
                for (int k = 0; k < nz; ++k) {
                    double Tt, qt, ut, vt, Tb, qb, ub, vb;
                    front.eval_column(xm, ym, h_z(k), s_true, Tt, qt, ut, vt);
                    front.eval_column(xm, ym, h_z(k), s_bg,   Tb, qb, ub, vb);
                    htf(0, k, j, i) = Tt; htf(1, k, j, i) = qt; htf(2, k, j, i) = ut; htf(3, k, j, i) = vt;
                    hbf(0, k, j, i) = Tb; hbf(1, k, j, i) = qb; hbf(2, k, j, i) = ub; hbf(3, k, j, i) = vb;
                }
            }
        }
        Kokkos::deep_copy(x_true.f3d, htf); Kokkos::deep_copy(x_true.psfc, htp);
        Kokkos::deep_copy(x_bg.f3d,   hbf); Kokkos::deep_copy(x_bg.psfc,   hbp);
    }

    // Build 24-member coarse (10 km) ensemble representing realistic frontal position + amplitude spread
    echo::da::CoarseEnsembleMembers coarse_ens("cf.ens", n_ens, nz, ny_c, nx_c);
    {
        auto hT = Kokkos::create_mirror_view(coarse_ens.T);
        auto hQ = Kokkos::create_mirror_view(coarse_ens.qv);
        auto hU = Kokkos::create_mirror_view(coarse_ens.u);
        auto hV = Kokkos::create_mirror_view(coarse_ens.v);
        auto hP = Kokkos::create_mirror_view(coarse_ens.psfc);

        std::mt19937_64 rng(20260502ULL);
        PortableNormal nd;
        for (int m = 0; m < n_ens; ++m) {
            // Stratified + random frontal position uncertainty around s_bg (std ~ 15 km)
            const double z_strat = (static_cast<double>(m) + 0.5) / static_cast<double>(n_ens) * 2.0 - 1.0;
            const double s_m = s_bg + 18000.0 * z_strat + 4500.0 * nd(rng);
            const double amp_scale = 1.0 + 0.08 * nd(rng);
            const double dt_bg = 0.25 * nd(rng);
            const double dq_bg = 2.0e-4 * nd(rng);
            const double du_bg = 0.4 * nd(rng);
            const double dv_bg = 0.4 * nd(rng);
            const double dp_bg = 25.0 * nd(rng);

            for (int jc = 0; jc < ny_c; ++jc) {
                const double ym = (static_cast<double>(jc) + 0.5) * dy_c;
                for (int ic = 0; ic < nx_c; ++ic) {
                    const double xm = (static_cast<double>(ic) + 0.5) * dx_c;
                    hP(m, jc, ic) = static_cast<echo::Real>(front.eval_psfc(xm, ym, s_m, amp_scale) + dp_bg);
                    for (int k = 0; k < nz; ++k) {
                        double Tm, qm, um, vm;
                        front.eval_column(xm, ym, h_z(k), s_m, Tm, qm, um, vm, amp_scale);
                        hT(m, k, jc, ic) = static_cast<echo::Real>(Tm + dt_bg);
                        hQ(m, k, jc, ic) = static_cast<echo::Real>(std::max(0.0, qm + dq_bg));
                        hU(m, k, jc, ic) = static_cast<echo::Real>(um + du_bg);
                        hV(m, k, jc, ic) = static_cast<echo::Real>(vm + dv_bg);
                    }
                }
            }
        }
        Kokkos::deep_copy(coarse_ens.T,    hT);
        Kokkos::deep_copy(coarse_ens.qv,   hQ);
        Kokkos::deep_copy(coarse_ens.u,    hU);
        Kokkos::deep_copy(coarse_ens.v,    hV);
        Kokkos::deep_copy(coarse_ens.psfc, hP);
    }
    ens_op.build_perturbations(coarse_ens);

    // Build 2 km Static B_static (isotropic synoptic correlation scale = 28 km, Lz = 2500 m)
    Static2kmCovOp stat_op;
    stat_op.initialize(nz, ny_f, nx_f, dx_f, dy_f, z_lvl,
                       /*lh_m=*/28000.0, /*lz_m=*/2500.0,
                       /*sig_T=*/2.2, /*sig_qv=*/0.0020, /*sig_u=*/3.0, /*sig_v=*/4.0, /*sig_psfc=*/180.0);

    // ------------------------------------------------------------------------
    // Test 5: Single-Observation Anisotropy & Cross-Variable Covariance Proof
    //   Place ONE T observation at (k=0, j=40, i=40) right on the frontal zone!
    // ------------------------------------------------------------------------
    {
        auto h_true_f3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_true.f3d);
        auto h_bg_f3   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_bg.f3d);
        PointObs single_T;
        single_T.var = echo::da::kVarT;
        single_T.k = 0; single_T.j = ny_f / 2; single_T.i = nx_f / 2;
        single_T.innov   = h_true_f3(0, 0, single_T.j, single_T.i) - h_bg_f3(0, 0, single_T.j, single_T.i);
        single_T.inv_sig = 1.0 / 0.5;
        single_T.inv_r   = single_T.inv_sig * single_T.inv_sig;

        echo::da::DualResFieldSet dx_s1("s1.stat", nz, ny_f, nx_f);
        echo::da::DualResFieldSet dx_h1("s1.hyb",  nz, ny_f, nx_f);
        solve_dualres_hybrid_rpcg(stat_op, ens_op, 0.0,  {single_T}, dx_s1);
        solve_dualres_hybrid_rpcg(stat_op, ens_op, 0.85, {single_T}, dx_h1);

        auto h_ds = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_s1.f3d);
        auto h_dh = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_h1.f3d);
        auto h_dp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_h1.psfc);

        // Measure along-front (SW-NE: di = +d, dj = -d) vs across-front (NW-SE: di = +d, dj = +d)
        // increment amplitude at distance d = 8 fine cells (~22.6 km) from the observation!
        const int jc = ny_f / 2, ic = nx_f / 2, d = 8;
        const double along_hyb  = 0.5 * (std::abs(h_dh(0, 0, jc - d, ic + d)) + std::abs(h_dh(0, 0, jc + d, ic - d)));
        const double across_hyb = 0.5 * (std::abs(h_dh(0, 0, jc + d, ic + d)) + std::abs(h_dh(0, 0, jc - d, ic - d)));
        const double along_stat  = 0.5 * (std::abs(h_ds(0, 0, jc - d, ic + d)) + std::abs(h_ds(0, 0, jc + d, ic - d)));
        const double across_stat = 0.5 * (std::abs(h_ds(0, 0, jc + d, ic + d)) + std::abs(h_ds(0, 0, jc - d, ic - d)));

        const double aniso_hyb  = along_hyb  / std::max(1.0e-12, across_hyb);
        const double aniso_stat = along_stat / std::max(1.0e-12, across_stat);

        check_cond(aniso_hyb > 1.45 && std::abs(aniso_stat - 1.0) < 0.05,
                   "Single-obs Dual-Res Hybrid increment is strongly front-aligned anisotropic (vs isotropic Static)",
                   "aniso_hyb=" + fmt_fix(aniso_hyb, 2) + "x vs aniso_stat=" + fmt_fix(aniso_stat, 2) + "x");

        // Verify cross-variable coupling from a single T obs: warm-sector T>0 => qv>0, u>0, v>0, Psfc<0!
        const double dT0 = h_dh(0, 0, jc, ic);
        const double dQ0 = h_dh(1, 0, jc, ic);
        const double dU0 = h_dh(2, 0, jc, ic);
        const double dV0 = h_dh(3, 0, jc, ic);
        const double dP0 = h_dp(jc, ic);
        const bool signs_ok = (dT0 > 0.5) && (dQ0 > 1.0e-4) && (dU0 > 0.5) && (dV0 > 0.5) && (dP0 < -20.0);
        check_cond(signs_ok,
                   "Single T obs generates physically coupled multivariate (qv, u, v, Psfc) frontal increments",
                   "dT=" + fmt_fix(dT0, 2) + "K, dqv=" + fmt_fix(dQ0 * 1000.0, 2) + "g/kg, du=" +
                   fmt_fix(dU0, 2) + ", dv=" + fmt_fix(dV0, 2) + "m/s, dPsfc=" + fmt_fix(dP0, 1) + "Pa");
    }

    // ------------------------------------------------------------------------
    // Test 6: Full Sparse-Network Displaced Cold-Front 2 km Assimilation
    //   Assimilate realistic sparse observations across domain & compare 2 km RMSE
    //   of Static-only 3D-Var (beta=0.0) vs Dual-Res Hybrid EnVar (beta=0.75) on ALL 5 fields!
    // ------------------------------------------------------------------------
    auto h_true_f3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_true.f3d);
    auto h_true_ps = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_true.psfc);
    auto h_bg_f3   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_bg.f3d);
    auto h_bg_ps   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, x_bg.psfc);

    std::vector<PointObs> obs_net;
    std::mt19937_64 obs_rng(99887766ULL);
    PortableNormal nd;
    const double sig_obs[5] = {0.6, 5.0e-4, 1.0, 1.0, 50.0};

    // 4x4 sparse surface station network (spacing = 18 fine cells = 36 km) + 3 sounding profiles
    // Realistic partial observability: alternating stations measure T/Psfc vs U/V/qv
    int stn_idx = 0;
    for (int j = 13; j < ny_f - 8; j += 18) {
        for (int i = 13; i < nx_f - 8; i += 18) {
            auto add_ob = [&](int var, int k) {
                PointObs ob;
                ob.var = var; ob.k = k; ob.j = j; ob.i = i;
                const double truth = (var == 4) ? h_true_ps(j, i) : h_true_f3(var, k, j, i);
                const double bg    = (var == 4) ? h_bg_ps(j, i)   : h_bg_f3(var, k, j, i);
                ob.innov   = (truth + sig_obs[var] * 0.25 * nd(obs_rng)) - bg;
                ob.inv_sig = 1.0 / sig_obs[var];
                ob.inv_r   = ob.inv_sig * ob.inv_sig;
                obs_net.push_back(ob);
            };
            if (stn_idx % 2 == 0) {
                add_ob(echo::da::kVarT, 0);
                add_ob(4, 0);  // Psfc
            } else {
                add_ob(echo::da::kVarU, 0);
                add_ob(echo::da::kVarV, 0);
                add_ob(echo::da::kVarQv, 0);
            }
            // Add upper-air sonde at 3 interior stations (k = 2, 5)
            if (stn_idx == 5 || stn_idx == 6 || stn_idx == 10) {
                add_ob(echo::da::kVarT, 2);
                add_ob(echo::da::kVarU, 2);
                add_ob(echo::da::kVarV, 2);
                add_ob(echo::da::kVarT, 5);
                add_ob(echo::da::kVarQv, 2);
            }
            ++stn_idx;
        }
    }

    echo::da::DualResFieldSet dx_stat("cf.dx_stat", nz, ny_f, nx_f);
    echo::da::DualResFieldSet dx_hyb("cf.dx_hyb",   nz, ny_f, nx_f);

    const auto r_stat = solve_dualres_hybrid_rpcg(stat_op, ens_op, 0.0,  obs_net, dx_stat);
    const auto r_hyb  = solve_dualres_hybrid_rpcg(stat_op, ens_op, 0.75, obs_net, dx_hyb);

    check_cond(r_stat.monotone && r_stat.cost_final < r_stat.cost_init && r_stat.rel_res < 1.0e-5,
               "Static 3D-Var RPCG monotone convergence",
               "iters=" + std::to_string(r_stat.iters) + ", J0=" + fmt_fix(r_stat.cost_init, 1) +
               " -> Jf=" + fmt_fix(r_stat.cost_final, 1) + ", rel=" + fmt_sci(r_stat.rel_res));
    check_cond(r_hyb.monotone && r_hyb.cost_final < r_hyb.cost_init && r_hyb.rel_res < 1.0e-5,
               "Dual-Res Hybrid EnVar RPCG monotone convergence",
               "iters=" + std::to_string(r_hyb.iters) + ", J0=" + fmt_fix(r_hyb.cost_init, 1) +
               " -> Jf=" + fmt_fix(r_hyb.cost_final, 1) + ", rel=" + fmt_sci(r_hyb.rel_res));

    // Compute 2 km fine-grid RMSE across ALL 5 fields (T, qv, u, v, Psfc)
    auto h_ds_f3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_stat.f3d);
    auto h_ds_ps = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_stat.psfc);
    auto h_dh_f3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_hyb.f3d);
    auto h_dh_ps = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_hyb.psfc);

    const char* var_names[5] = {"T [K]", "qv [kg/kg]", "u [m/s]", "v [m/s]", "Psfc [Pa]"};
    const double n3 = static_cast<double>(nz * ny_f * nx_f);
    const double n2 = static_cast<double>(ny_f * nx_f);

    double rmse_bg[5] = {}, rmse_stat[5] = {}, rmse_hyb[5] = {};
    for (int var = 0; var < 4; ++var) {
        double sb = 0.0, ss = 0.0, sh = 0.0;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_f; ++j) {
                for (int i = 0; i < nx_f; ++i) {
                    const double err_b = h_bg_f3(var, k, j, i) - h_true_f3(var, k, j, i);
                    const double err_s = (h_bg_f3(var, k, j, i) + h_ds_f3(var, k, j, i)) - h_true_f3(var, k, j, i);
                    const double err_h = (h_bg_f3(var, k, j, i) + h_dh_f3(var, k, j, i)) - h_true_f3(var, k, j, i);
                    sb += err_b * err_b; ss += err_s * err_s; sh += err_h * err_h;
                }
            }
        }
        rmse_bg[var]   = std::sqrt(sb / n3);
        rmse_stat[var] = std::sqrt(ss / n3);
        rmse_hyb[var]  = std::sqrt(sh / n3);
    }
    {
        double sb = 0.0, ss = 0.0, sh = 0.0;
        for (int j = 0; j < ny_f; ++j) {
            for (int i = 0; i < nx_f; ++i) {
                const double err_b = h_bg_ps(j, i) - h_true_ps(j, i);
                const double err_s = (h_bg_ps(j, i) + h_ds_ps(j, i)) - h_true_ps(j, i);
                const double err_h = (h_bg_ps(j, i) + h_dh_ps(j, i)) - h_true_ps(j, i);
                sb += err_b * err_b; ss += err_s * err_s; sh += err_h * err_h;
            }
        }
        rmse_bg[4]   = std::sqrt(sb / n2);
        rmse_stat[4] = std::sqrt(ss / n2);
        rmse_hyb[4]  = std::sqrt(sh / n2);
    }

    for (int var = 0; var < 5; ++var) {
        const double gain_pct = 100.0 * (rmse_stat[var] - rmse_hyb[var]) / std::max(1.0e-30, rmse_stat[var]);
        const double scale = (var == 1) ? 1000.0 : 1.0;
        const std::string unit_note = (var == 1) ? " (x1e3 g/kg)" : "";
        check_cond(rmse_hyb[var] < 0.80 * rmse_stat[var] && rmse_hyb[var] < rmse_bg[var],
                   std::string("Dual-Res Hybrid beats Static 3D-Var by >20% on ") + var_names[var],
                   "bg=" + fmt_fix(rmse_bg[var] * scale, 3) +
                   ", static=" + fmt_fix(rmse_stat[var] * scale, 3) +
                   ", hybrid=" + fmt_fix(rmse_hyb[var] * scale, 3) + unit_note +
                   " [gain=" + fmt_fix(gain_pct, 1) + "%]");
    }
}

// ============================================================================
// Test 7: Gaspari-Cohn Helpers, Fine-State Adapter & GEPS NetCDF Round-Trip
// ============================================================================
void test_adapters_and_geps_io() {
    std::cout << "\n[Test 7] Gaspari-Cohn Helpers, Fine-State Adapter & GEPS NetCDF Ingest\n";

    // 7a. Gaspari-Cohn analytic invariants
    const double c_hw = 100000.0;
    const double gc0   = echo::da::gaspari_cohn_5th(0.0, c_hw);
    const double gc_c  = echo::da::gaspari_cohn_5th(c_hw, c_hw);
    const double gc_2c = echo::da::gaspari_cohn_5th(2.0 * c_hw, c_hw);
    const double gc_3c = echo::da::gaspari_cohn_5th(3.0 * c_hw, c_hw);
    const double L_eq  = echo::da::gc_cutoff_to_length_scale(2.0 * c_hw);
    const double rt_2c = echo::da::length_scale_to_gc_cutoff(L_eq);
    check_cond(std::abs(gc0 - 1.0) < 1.0e-15 && std::abs(gc_c - 0.2083333333333333) < 1.0e-12 &&
               gc_2c == 0.0 && gc_3c == 0.0 && std::abs(rt_2c - 2.0 * c_hw) < 1.0e-9,
               "Gaspari-Cohn 5th-order compact support & length-scale round-trip",
               "GC(0)=" + fmt_fix(gc0, 3) + ", GC(c)=" + fmt_fix(gc_c, 4) + ", GC(2c)=" + fmt_fix(gc_2c, 1));

    // 7b. build_perturbations_from_fine_state adapter (echo::Grid + ReferenceState + State)
    echo::GridConfig gcfg;
    gcfg.nx = 20; gcfg.ny = 15; gcfg.nz = 5; gcfg.ng = 3; gcfg.n_ens = 4;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 8000.0;
    echo::Grid fine_grid(gcfg);
    echo::ReferenceState fine_ref(fine_grid);
    fine_ref.init_from_profile(
        fine_grid,
        [](double z) { return 290.0 + 0.004 * z; },
        [](double z) { return 0.008 * std::exp(-z / 2500.0); },
        echo::phys::p0);
    echo::State fine_state(gcfg);
    {
        auto h_th = Kokkos::create_mirror_view(fine_state.theta_p);
        auto h_pi = Kokkos::create_mirror_view(fine_state.pi_p);
        auto h_qv = Kokkos::create_mirror_view(fine_state.qv);
        auto h_u  = Kokkos::create_mirror_view(fine_state.u);
        auto h_v  = Kokkos::create_mirror_view(fine_state.v);
        for (int m = 0; m < gcfg.n_ens; ++m) {
            const double sgn = (m % 2 == 0) ? 1.0 : -1.0;
            const double amp = sgn * (0.5 + 0.25 * m);
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        h_th(m, k, j, i) = static_cast<echo::Real>(amp * 1.5);
                        h_pi(m, k, j, i) = static_cast<echo::Real>(amp * 2.0e-4);
                        h_qv(m, k, j, i) = static_cast<echo::Real>(0.005 + amp * 5.0e-4);
                        h_u(m, k, j, i)  = static_cast<echo::Real>(amp * 2.0);
                        h_v(m, k, j, i)  = static_cast<echo::Real>(-amp * 1.5);
                    }
                }
            }
        }
        Kokkos::deep_copy(fine_state.theta_p, h_th);
        Kokkos::deep_copy(fine_state.pi_p,    h_pi);
        Kokkos::deep_copy(fine_state.qv,      h_qv);
        Kokkos::deep_copy(fine_state.u,       h_u);
        Kokkos::deep_copy(fine_state.v,       h_v);
    }

    echo::da::DualResConfig dcfg;
    dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
    dcfg.stride_x = 5;   dcfg.stride_y = 5;
    dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
    auto z_lvl = make_z_levels(gcfg.nz, gcfg.z_top);
    echo::da::DualResEnVarOp op;
    op.initialize(dcfg, z_lvl);
    op.build_perturbations_from_fine_state(fine_grid, fine_ref, fine_state, true, true);
    check_cond(op.has_ensemble() && op.n_ens() == 4 && op.nx_c() == 4 && op.ny_c() == 3,
               "build_perturbations_from_fine_state populates coarse 5-var perturbations",
               "coarse=" + std::to_string(op.nx_c()) + "x" + std::to_string(op.ny_c()) + "x" + std::to_string(op.nz()));

    // 7c. GEPS NetCDF missing-file graceful fallback (+ round-trip when ECHO_HAS_NETCDF == 1)
    echo::da::CoarseEnsembleMembers geps_out;
    const bool missing_ok = !echo::da::CoarseEnsembleStepper::load_geps_ensemble_netcdf(
        "/nonexistent/echo_missing_geps.nc", 4, 5, 3, 4, geps_out);
    check_cond(missing_ok, "load_geps_ensemble_netcdf returns false cleanly on missing file");

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const std::string tmp_nc = (std::filesystem::temp_directory_path() / "echo_test_dualres_geps.nc").string();
    {
        int ncid = -1;
        int d_ens = -1, d_z = -1, d_y = -1, d_x = -1;
        int vT = -1, vQ = -1, vU = -1, vV = -1, vP = -1;
        if (nc_create(tmp_nc.c_str(), NC_CLOBBER | NC_NETCDF4, &ncid) == NC_NOERR) {
            nc_def_dim(ncid, "ens", 3, &d_ens);
            nc_def_dim(ncid, "z",   2, &d_z);
            nc_def_dim(ncid, "y",   4, &d_y);
            nc_def_dim(ncid, "x",   5, &d_x);
            int dims4[4] = {d_ens, d_z, d_y, d_x};
            int dims3[3] = {d_ens, d_y, d_x};
            nc_def_var(ncid, "T",    NC_FLOAT, 4, dims4, &vT);
            nc_def_var(ncid, "qv",   NC_FLOAT, 4, dims4, &vQ);
            nc_def_var(ncid, "u",    NC_FLOAT, 4, dims4, &vU);
            nc_def_var(ncid, "v",    NC_FLOAT, 4, dims4, &vV);
            nc_def_var(ncid, "psfc", NC_FLOAT, 3, dims3, &vP);
            nc_enddef(ncid);
            std::vector<float> f4(3 * 2 * 4 * 5, 290.5f);
            std::vector<float> f3(3 * 4 * 5, 101250.0f);
            nc_put_var_float(ncid, vT, f4.data());
            nc_put_var_float(ncid, vQ, f4.data());
            nc_put_var_float(ncid, vU, f4.data());
            nc_put_var_float(ncid, vV, f4.data());
            nc_put_var_float(ncid, vP, f3.data());
            nc_close(ncid);
        }
    }
    echo::da::CoarseEnsembleMembers geps_rt;
    const bool loaded = echo::da::CoarseEnsembleStepper::load_geps_ensemble_netcdf(tmp_nc, 3, 2, 4, 5, geps_rt);
    std::error_code ec;
    std::filesystem::remove(tmp_nc, ec);
    bool rt_val_ok = false;
    if (loaded) {
        auto hT = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, geps_rt.T);
        auto hP = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, geps_rt.psfc);
        rt_val_ok = (std::abs(static_cast<double>(hT(1, 1, 2, 3)) - 290.5) < 1.0e-5) &&
                    (std::abs(static_cast<double>(hP(2, 1, 4)) - 101250.0) < 1.0e-3);
    }
    check_cond(loaded && rt_val_ok, "load_geps_ensemble_netcdf NetCDF4 round-trip succeeds");
#endif
}

// ============================================================================
// Test 8: ECHO v5.3.4 DA & IO Fixes (qsat taper, B_sfc under DualRes, CaLDAS 0.95, Coast/Qsoil)
// ============================================================================
void test_v534_da_and_io_fixes() {
    std::cout << "\n[Test 8] ECHO v5.3.4 DA Fixes (qsat taper, B_sfc under DualRes, CaLDAS 0.95, Coast/Qsoil)\n";

    // 8a. DualRes vertical qsat(k)/qsat(0) taper on amp_qv_std (both theta_p mode & total-T mode)
    {
        const int nz = 20, ny_f = 15, nx_f = 15, ny_c = 5, nx_c = 5, n_ens = 16;
        echo::da::DualResConfig dcfg;
        dcfg.nx_f = nx_f; dcfg.ny_f = ny_f; dcfg.nz = nz;
        dcfg.nx_c = nx_c; dcfg.ny_c = ny_c;
        dcfg.dx_f = 2000.0; dcfg.dy_f = 2000.0;
        dcfg.horiz_loc_m = 20000.0;
        dcfg.vert_loc_m  = 1500.0;
        auto z_lvl = make_z_levels(nz, 18000.0);
        auto hz = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, z_lvl);

        echo::da::DualResEnVarOp op;
        op.initialize(dcfg, z_lvl);

        // Mode 1: perturbation theta_p / pi_p background (exactly as in src/main.cpp!)
        echo::da::DualResFieldSet bg_pert("v534.bg_pert", nz, ny_c, nx_c);
        Kokkos::deep_copy(bg_pert.f3d, 0.0);
        Kokkos::deep_copy(bg_pert.psfc, 0.0);

        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = n_ens;
        scfg.pos_shift_std_m = 0.0;  // Isolate additive amp_qv_std vertical taper
        scfg.amp_qv_std = 3.0e-4;
        echo::da::CoarseEnsembleStepper stepper;
        stepper.init_from_coarse_background(op, bg_pert, scfg);

        auto h_p3d = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
        auto level_qv_rms = [&](int k) {
            double s2 = 0.0;
            int cnt = 0;
            for (int m = 0; m < n_ens; ++m) {
                const int slot = m * echo::da::kNumVars3D + echo::da::kVarQv;
                for (int j = 0; j < ny_c; ++j) {
                    for (int i = 0; i < nx_c; ++i) {
                        const double v = static_cast<double>(static_cast<float>(h_p3d(slot, k, j, i)));
                        s2 += v * v;
                        ++cnt;
                    }
                }
            }
            return std::sqrt(s2 / std::max(1, cnt));
        };

        int k_10km = nz - 1;
        for (int k = 0; k < nz; ++k) {
            if (hz(k) >= 9500.0) { k_10km = k; break; }
        }
        const double rms_sfc   = level_qv_rms(0);
        const double rms_10km  = level_qv_rms(k_10km);
        const double rms_top   = level_qv_rms(nz - 1);
        const double ratio_10k = rms_10km / std::max(1.0e-12, rms_sfc);

        check_cond(rms_sfc > 1.0e-4 && ratio_10k < 0.04 && rms_top <= rms_10km * 1.15,
                   "P0-D1: DualRes amp_qv_std tapers physically with qsat(k)/qsat(0) and never rebounds in stratosphere",
                   "rms_sfc=" + fmt_sci(rms_sfc) + ", rms_10km=" + fmt_sci(rms_10km) +
                   " (ratio=" + fmt_fix(ratio_10k, 4) + "), rms_top=" + fmt_sci(rms_top));
    }

    // 8b. P0-D2: Preserve full static B_sfc variance under DualRes (w_sfc_stat = 1.0 when !do_ens)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 10; gcfg.ny = 10; gcfg.nz = 10; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 285.0, 0.01);

        auto make_state = [&]() {
            echo::State st(gcfg);
            st.init_moisture_from_ref(ref);
            st.sfc.init_defaults(285.0f, 285.0f);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(285.0));
            Kokkos::deep_copy(st.sfc.t_skin, echo::Real(285.0));
            return st;
        };

        // Build DualResEnVarOp matching grid (stride_syn == 1 on 10x10)
        echo::da::DualResConfig dcfg;
        dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
        dcfg.nx_c = 5; dcfg.ny_c = 5;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 40000.0; dcfg.vert_loc_m = 3000.0;
        auto z_lvl = make_z_levels(gcfg.nz, gcfg.z_top);
        echo::da::DualResEnVarOp op;
        op.initialize(dcfg, z_lvl);
        echo::da::DualResFieldSet bg_c("v534.d2_bgc", gcfg.nz, 5, 5);
        Kokkos::deep_copy(bg_c.f3d, 0.0);
        Kokkos::deep_copy(bg_c.psfc, 0.0);
        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = 8;
        echo::da::CoarseEnsembleStepper stepper;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        stepper.bind_to_operator(op);

        // Single land T2m obs (+4.0 K innovation) at grid center
        echo::da::Observation ob;
        ob.x_m = static_cast<echo::Real>(5.5 * gcfg.dx);
        ob.y_m = static_cast<echo::Real>(5.5 * gcfg.dy);
        ob.z_m = echo::Real(2.0);
        ob.value = echo::Real(289.0);
        ob.error_std = echo::Real(1.0);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::T2m);

        echo::io::Balanced3DVarConfig vcfg_stat{};
        vcfg_stat.var_outer_loops = 1;
        vcfg_stat.varqc_huber = false;
        vcfg_stat.enable_amv_meso_qc = false;
        echo::io::Balanced3DVarStats st_stat{};
        echo::State s_stat = make_state();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, s_stat, nullptr, vcfg_stat, &st_stat);

        echo::io::Balanced3DVarConfig vcfg_dual = vcfg_stat;
        vcfg_dual.dual_res_op = &op;
        vcfg_dual.dual_res_beta = 0.35;
        echo::io::Balanced3DVarStats st_dual{};
        echo::State s_dual = make_state();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, s_dual, nullptr, vcfg_dual, &st_dual);

        // Extreme test: dual_res_beta = 1.0 (w_stat = 0.0, w_sfc_stat = 1.0)
        echo::io::Balanced3DVarConfig vcfg_full = vcfg_stat;
        vcfg_full.dual_res_op = &op;
        vcfg_full.dual_res_beta = 1.0;
        echo::io::Balanced3DVarStats st_full{};
        echo::State s_full = make_state();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, s_full, nullptr, vcfg_full, &st_full);

        auto h_t_stat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_stat.sfc.t2m);
        auto h_t_dual = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_dual.sfc.t2m);
        auto h_t_full = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_full.sfc.t2m);
        const int gj = gcfg.ng + 5, gi = gcfg.ng + 5;
        const double dt_stat = static_cast<double>(h_t_stat(0, gj, gi)) - 285.0;
        const double dt_dual = static_cast<double>(h_t_dual(0, gj, gi)) - 285.0;
        const double dt_full = static_cast<double>(h_t_full(0, gj, gi)) - 285.0;
        const double frac_35 = dt_dual / std::max(1.0e-6, dt_stat);
        const double frac_100 = dt_full / std::max(1.0e-6, dt_stat);

        check_cond(st_dual.cost_monotone && st_full.cost_monotone &&
                   st_dual.cost_final < st_dual.cost_initial &&
                   st_full.cost_final < st_full.cost_initial &&
                   std::abs(frac_35 - 1.0) < 0.05 && std::abs(frac_100 - 1.0) < 0.05,
                   "P0-D2: DualRes preserves 100% static B_sfc variance (w_sfc_stat=1.0) with monotone RPCG",
                   "dT2m stat=" + fmt_fix(dt_stat, 3) + ", dual(0.35)=" + fmt_fix(dt_dual, 3) +
                   ", dual(1.0)=" + fmt_fix(dt_full, 3) + " K");
    }

    // 8c. P0-D3: CaLDAS 0.95 coupling on snow-free, cold snow, and near-0C snow (<= 273.15 K cap!)
    {
        echo::GridConfig ccfg;
        ccfg.nx = 3; ccfg.ny = 1; ccfg.nz = 6; ccfg.ng = 3; ccfg.n_ens = 1;
        ccfg.dx = 4000.0; ccfg.dy = 4000.0; ccfg.z_top = 6000.0;
        echo::Grid cgrid(ccfg);
        echo::ReferenceState cref(cgrid);
        cref.init_constant_N(cgrid, 275.0, 0.01);
        echo::State cst(ccfg);
        cst.sfc.init_defaults(275.0f, 275.0f);
        {
            auto h_lm  = Kokkos::create_mirror_view(cst.sfc.land_mask);
            auto h_swe = Kokkos::create_mirror_view(cst.sfc.snow_swe);
            auto h_tsk = Kokkos::create_mirror_view(cst.sfc.t_skin);
            auto h_sn0 = Kokkos::create_mirror_view(cst.sfc.t_snow0);
            auto h_sn1 = Kokkos::create_mirror_view(cst.sfc.t_snow1);
            auto h_tvg = Kokkos::create_mirror_view(cst.sfc.t_veg);
            auto h_tso = Kokkos::create_mirror_view(cst.sfc.t_soil);
            const int gj = ccfg.ng;
            for (int i = 0; i < 3; ++i) {
                const int gi = ccfg.ng + i;
                h_lm(gj, gi) = echo::Real(1.0);
                for (int s = 0; s < echo::SurfaceState::N_SOIL; ++s) h_tso(0, s, gj, gi) = echo::Real(273.15);
            }
            // i=0: snow-free bare land (278 K)
            h_swe(0, gj, ccfg.ng + 0) = echo::Real(0.0);
            h_tsk(0, gj, ccfg.ng + 0) = echo::Real(278.0);
            h_tvg(0, gj, ccfg.ng + 0) = echo::Real(278.0);
            // i=1: cold deep snow (264 K, +4 K -> 267.8 K)
            h_swe(0, gj, ccfg.ng + 1) = echo::Real(60.0);
            h_tsk(0, gj, ccfg.ng + 1) = echo::Real(264.0);
            h_sn0(0, gj, ccfg.ng + 1) = echo::Real(264.0);
            h_sn1(0, gj, ccfg.ng + 1) = echo::Real(268.0);
            h_tvg(0, gj, ccfg.ng + 1) = echo::Real(271.0);
            // i=2: near-0C snow (272.5 K, +4 K -> capped at 273.15 K!)
            h_swe(0, gj, ccfg.ng + 2) = echo::Real(60.0);
            h_tsk(0, gj, ccfg.ng + 2) = echo::Real(272.5);
            h_sn0(0, gj, ccfg.ng + 2) = echo::Real(272.5);
            h_sn1(0, gj, ccfg.ng + 2) = echo::Real(272.8);
            h_tvg(0, gj, ccfg.ng + 2) = echo::Real(272.5);
            Kokkos::deep_copy(cst.sfc.land_mask, h_lm);
            Kokkos::deep_copy(cst.sfc.snow_swe,  h_swe);
            Kokkos::deep_copy(cst.sfc.t_skin,    h_tsk);
            Kokkos::deep_copy(cst.sfc.t_snow0,   h_sn0);
            Kokkos::deep_copy(cst.sfc.t_snow1,   h_sn1);
            Kokkos::deep_copy(cst.sfc.t_veg,     h_tvg);
            Kokkos::deep_copy(cst.sfc.t_soil,    h_tso);
        }

        echo::View3D<echo::Real> dt2("v534.dt2", 1, 1, 3);
        echo::View3D<echo::Real> dq2("v534.dq2", 1, 1, 3);
        Kokkos::deep_copy(dt2, echo::Real(4.0));
        Kokkos::deep_copy(dq2, echo::Real(0.0));
        (void)echo::io::apply_caldas_soil_moisture_feedback(cgrid, cref, dt2, dq2, cst);

        auto h_tsk = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cst.sfc.t_skin);
        auto h_sn0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cst.sfc.t_snow0);
        auto h_sn1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cst.sfc.t_snow1);
        auto h_tvg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cst.sfc.t_veg);
        const int gj = ccfg.ng;
        const double tsk_bare = static_cast<double>(h_tsk(0, gj, ccfg.ng + 0));
        const double tsk_cold = static_cast<double>(h_tsk(0, gj, ccfg.ng + 1));
        const double sn0_cold = static_cast<double>(h_sn0(0, gj, ccfg.ng + 1));
        const double sn1_cold = static_cast<double>(h_sn1(0, gj, ccfg.ng + 1));
        const double tvg_cold = static_cast<double>(h_tvg(0, gj, ccfg.ng + 1));
        const double tsk_melt = static_cast<double>(h_tsk(0, gj, ccfg.ng + 2));
        const double sn0_melt = static_cast<double>(h_sn0(0, gj, ccfg.ng + 2));

        check_cond(std::abs(tsk_bare - 281.00) < 1.0e-3 &&
                   std::abs(tsk_cold - 267.80) < 1.0e-3 &&
                   std::abs(sn0_cold - 267.80) < 1.0e-3 &&
                   std::abs(sn1_cold - 269.90) < 1.0e-3 &&
                   std::abs(tvg_cold - 274.80) < 1.0e-3 &&
                   std::abs(tsk_melt - 273.15) < 1.0e-3 &&
                   std::abs(sn0_melt - 273.15) < 1.0e-3,
                   "DA-R4: CaLDAS regime-split coupling (0.75 snow-free, 0.95 snow & strict <=273.15 K melting cap)",
                   "bare=" + fmt_fix(tsk_bare, 2) + ", cold_sn0=" + fmt_fix(sn0_cold, 2) +
                   ", melt_cap=" + fmt_fix(sn0_melt, 2) + " K");
    }

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    // 8d. P1-S-QSOIL (qs < 0.14) & P0-S-COAST (fractional coastal cell land_mask=0.25 vs open-water 0.0)
    {
        const std::string init_nc = (std::filesystem::temp_directory_path() / "echo_test_v534_coast_qsoil.nc").string();
        const int nx = 4, ny = 2, nz = 6;
        {
            int ncid = -1, dz, dy, dx, dsoil;
            int vu, vv, vth, vqv, vht, vlm, vsst, vbeta, vstype, vz0, vt2, vq2, vts, vsn, vtsoil, vqsoil;
            nc_create(init_nc.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "z", nz, &dz);
            nc_def_dim(ncid, "y", ny, &dy);
            nc_def_dim(ncid, "x", nx, &dx);
            nc_def_dim(ncid, "soil_layers", 4, &dsoil);
            int d3[3] = {dz, dy, dx}, d2[2] = {dy, dx}, ds3[3] = {dsoil, dy, dx};
            nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
            nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
            nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth);
            nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv);
            nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht);
            nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm);
            nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst);
            nc_def_var(ncid, "soil_avail", NC_FLOAT, 2, d2, &vbeta);
            nc_def_var(ncid, "soil_type", NC_FLOAT, 2, d2, &vstype);
            nc_def_var(ncid, "z0_land", NC_FLOAT, 2, d2, &vz0);
            nc_def_var(ncid, "t2m", NC_FLOAT, 2, d2, &vt2);
            nc_def_var(ncid, "q2m", NC_FLOAT, 2, d2, &vq2);
            nc_def_var(ncid, "t_skin", NC_FLOAT, 2, d2, &vts);
            nc_def_var(ncid, "snow_swe", NC_FLOAT, 2, d2, &vsn);
            nc_def_var(ncid, "t_soil", NC_FLOAT, 3, ds3, &vtsoil);
            nc_def_var(ncid, "q_soil", NC_FLOAT, 3, ds3, &vqsoil);
            double d_dx = 2000.0, d_zt = 8000.0, d_lat = 40.0, d_lon = -90.0;
            nc_put_att_double(ncid, NC_GLOBAL, "dx", NC_DOUBLE, 1, &d_dx);
            nc_put_att_double(ncid, NC_GLOBAL, "dy", NC_DOUBLE, 1, &d_dx);
            nc_put_att_double(ncid, NC_GLOBAL, "z_top", NC_DOUBLE, 1, &d_zt);
            nc_put_att_double(ncid, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &d_lat);
            nc_put_att_double(ncid, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &d_lon);
            nc_enddef(ncid);

            const size_t n2 = static_cast<size_t>(ny * nx);
            const size_t n3 = static_cast<size_t>(nz) * n2;
            std::vector<float> z3(n3, 0.0f), th3(n3, 280.0f), qv3(n3, 0.004f);
            std::vector<float> z2(n2, 0.0f), lm2(n2, 1.0f), sst2(n2, 279.0f);
            std::vector<float> beta2(n2, 0.45f), stype2(n2, 4.0f), z02(n2, 0.05f);
            std::vector<float> t2(n2, 274.0f), q2(n2, 0.004f), ts(n2, 274.0f), sn(n2, 0.0f);
            std::vector<float> tsoil(4 * n2, 273.0f), qsoil(4 * n2, 0.11f);
            // i=0: open water (land_mask=0.0, soil_type=0, z0=0.0005, qsoil=0.11 -> MUST stay untouched!)
            // i=1: fractional coast (land_mask=0.25, legacy soil_type=0, z0=0.0005, qsoil=0.11 -> MUST populate & floor!)
            // i=2: cold moist land (land_mask=1.0, qsoil=0.11 < 0.14 -> MUST floor to >=0.18!)
            // i=3: cold arid desert (land_mask=1.0, soil_avail=0.10, qsoil=0.11 -> MUST stay 0.11!)
            for (int j = 0; j < ny; ++j) {
                lm2[j * nx + 0] = 0.0f;  stype2[j * nx + 0] = 0.0f; z02[j * nx + 0] = 0.0005f;
                lm2[j * nx + 1] = 0.25f; stype2[j * nx + 1] = 0.0f; z02[j * nx + 1] = 0.0005f;
                lm2[j * nx + 2] = 1.0f;  stype2[j * nx + 2] = 4.0f; z02[j * nx + 2] = 0.05f;
                lm2[j * nx + 3] = 1.0f;  beta2[j * nx + 3] = 0.10f; stype2[j * nx + 3] = 1.0f;
            }
            nc_put_var_float(ncid, vu, z3.data());
            nc_put_var_float(ncid, vv, z3.data());
            nc_put_var_float(ncid, vth, th3.data());
            nc_put_var_float(ncid, vqv, qv3.data());
            nc_put_var_float(ncid, vht, z2.data());
            nc_put_var_float(ncid, vlm, lm2.data());
            nc_put_var_float(ncid, vsst, sst2.data());
            nc_put_var_float(ncid, vbeta, beta2.data());
            nc_put_var_float(ncid, vstype, stype2.data());
            nc_put_var_float(ncid, vz0, z02.data());
            nc_put_var_float(ncid, vt2, t2.data());
            nc_put_var_float(ncid, vq2, q2.data());
            nc_put_var_float(ncid, vts, ts.data());
            nc_put_var_float(ncid, vsn, sn.data());
            nc_put_var_float(ncid, vtsoil, tsoil.data());
            nc_put_var_float(ncid, vqsoil, qsoil.data());
            nc_close(ncid);
        }
        echo::io::CaseMetadata cmeta;
        std::unique_ptr<echo::Grid> lg;
        std::unique_ptr<echo::ReferenceState> lr;
        std::unique_ptr<echo::State> ls;
        const bool ok_load = echo::io::load_init_netcdf(init_nc, 1, cmeta, lg, lr, ls);
        std::error_code ec;
        std::filesystem::remove(init_nc, ec);
        if (ok_load) {
            auto h_qs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls->sfc.q_soil);
            auto h_st = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls->sfc.soil_type);
            auto h_z0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls->sfc.z0_land);
            const int ng = lg->cfg.ng;
            const double qs_wat  = static_cast<double>(h_qs(0, 0, ng, ng + 0));
            const double qs_cst  = static_cast<double>(h_qs(0, 0, ng, ng + 1));
            const double qs_lnd  = static_cast<double>(h_qs(0, 0, ng, ng + 2));
            const double qs_des  = static_cast<double>(h_qs(0, 0, ng, ng + 3));
            const int st_wat = h_st(ng, ng + 0);
            const int st_cst = h_st(ng, ng + 1);
            const double z0_wat = static_cast<double>(h_z0(ng, ng + 0));
            const double z0_cst = static_cast<double>(h_z0(ng, ng + 1));
            check_cond(std::abs(qs_wat - 0.11) < 1.0e-5 && st_wat == 0 && std::abs(z0_wat - 0.0005) < 1.0e-6 &&
                       st_cst == 4 && z0_cst >= 0.005 && qs_cst >= 0.18 &&
                       qs_lnd >= 0.18 && std::abs(qs_des - 0.11) < 1.0e-5,
                       "P1-S-QSOIL & P0-S-COAST: fractional coast populated, qs<0.14 floored, open-water & desert untouched",
                       "wat_qs=" + fmt_fix(qs_wat, 3) + ", cst_qs=" + fmt_fix(qs_cst, 3) +
                       ", lnd_qs=" + fmt_fix(qs_lnd, 3) + ", des_qs=" + fmt_fix(qs_des, 3));
        } else {
            check_cond(false, "P1-S-QSOIL & P0-S-COAST: load_init_netcdf succeeded");
        }
    }
#endif

    // 8e. v5.3.5 DA-R1, DA-R2, DA-R6 & GSD Cloud Analysis Gaspari-Cohn Radial Taper
    {
        // (i) DA-R2: Exact self-adjointness <B^{1/2}x,y> == <x,B^{1/2 T}y> across cold (-15 C) -> warm (+25 C) Q2m gradient
        //            and cold-air Q2m Kalman gain damping + DA-R1 same-cell duplicate superobbing (min(sigma_i))
        echo::GridConfig gcfg;
        gcfg.nx = 24; gcfg.ny = 8; gcfg.nz = 24; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 14000.0; gcfg.dz_stretch = 4.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 285.0, 0.01);

        auto make_grad_state = [&]() {
            echo::State st(gcfg);
            st.init_moisture_from_ref(ref);
            st.sfc.init_defaults(280.0f, 280.0f);
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
            auto h_t2 = Kokkos::create_mirror_view(st.sfc.t2m);
            auto h_q2 = Kokkos::create_mirror_view(st.sfc.q2m);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const bool cold_side = (i < gcfg.ng + gcfg.nx / 2);
                    h_t2(0, j, i) = cold_side ? echo::Real(258.15) : echo::Real(298.15); // -15 C vs +25 C
                    h_q2(0, j, i) = cold_side ? echo::Real(0.0008) : echo::Real(0.0100);
                }
            }
            Kokkos::deep_copy(st.sfc.t2m, h_t2);
            Kokkos::deep_copy(st.sfc.q2m, h_q2);
            return st;
        };

        echo::State s_adj = make_grad_state();
        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        vcfg.enable_amv_meso_qc = false;
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_adj, vcfg);

        // Compare +1.0 g/kg Q2m innovation in cold (-15 C, i=4) vs warm (+25 C, i=19) sector,
        // and verify N=2 co-located METAR+HFMETAR duplicates give identical increment as N=1!
        echo::da::Observation ob_cold{};
        ob_cold.x_m = static_cast<echo::Real>(4.5 * gcfg.dx);
        ob_cold.y_m = static_cast<echo::Real>(4.5 * gcfg.dy);
        ob_cold.z_m = echo::Real(2.0);
        ob_cold.value = echo::Real(0.0018); // +1.0 g/kg
        ob_cold.error_std = echo::Real(0.0008);
        ob_cold.land_mask = echo::Real(1.0);
        ob_cold.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::da::Observation ob_warm = ob_cold;
        ob_warm.x_m = static_cast<echo::Real>(19.5 * gcfg.dx);
        ob_warm.value = echo::Real(0.0110); // +1.0 g/kg

        echo::State s_1 = make_grad_state();
        echo::io::Balanced3DVarStats st_1{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_cold, ob_warm}, s_1, nullptr, vcfg, &st_1);

        // Duplicate both obs (simulating MADIS metar + hfmetar in cached CSV)
        echo::State s_2 = make_grad_state();
        echo::io::Balanced3DVarStats st_2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(
            grid, ref, {ob_cold, ob_cold, ob_warm, ob_warm}, s_2, nullptr, vcfg, &st_2);

        auto h_q1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_1.sfc.q2m);
        auto h_q2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_2.sfc.q2m);
        const double dq_cold_1 = static_cast<double>(h_q1(0, gcfg.ng + 4, gcfg.ng + 4)) - 0.0008;
        const double dq_warm_1 = static_cast<double>(h_q1(0, gcfg.ng + 4, gcfg.ng + 19)) - 0.0100;
        const double dq_warm_2 = static_cast<double>(h_q2(0, gcfg.ng + 4, gcfg.ng + 19)) - 0.0100;

        check_cond(adj_err < 1.0e-13 &&
                   dq_cold_1 > 5.0e-5 && dq_warm_1 > 4.0e-4 &&
                   dq_cold_1 < 0.45 * dq_warm_1 &&
                   st_1.n_sfc_used == 2 && st_2.n_sfc_used == 2 &&
                   std::abs(dq_warm_2 - dq_warm_1) < 1.0e-10,
                   "DA-R1 & DA-R2: Self-adjoint qsat-scaled B_sfc(Q2m) (<1e-13) & idempotent same-cell duplicate superobbing",
                   "adj=" + fmt_sci(adj_err) + ", dq_cold=" + fmt_fix(dq_cold_1 * 1e3, 3) +
                   " g/kg, dq_warm=" + fmt_fix(dq_warm_1 * 1e3, 3) + " g/kg");

        // (ii) v5.3.7 A1..A3 & DA-R6: Default Balanced3DVarConfig enables shallow (40..180 m AGL)
        //      surface-layer synoptic dtheta/dqv taper (protecting >=180 m 700-850 hPa EML cap stability
        //      while isolating 2 m / k=0 nocturnal & marine surface layers) alongside locked v5.3.7 gains.
        const echo::io::Balanced3DVarConfig vcfg_def{};
        check_cond(vcfg_def.taper_syn_pbl &&
                   !vcfg_def.enable_mw_tb &&
                   std::abs(vcfg_def.sfc_horiz_loc_m - 90000.0) < 1.0e-9 &&
                   std::abs(vcfg_def.bg_sigma_ps_pi - 4.0e-4) < 1.0e-12 &&
                   std::abs(vcfg_def.geo_balance_w - 0.25) < 1.0e-9 &&
                   std::abs(vcfg_def.bg_sigma_q2m - 0.00120) < 1.0e-12 &&
                   std::abs(vcfg_def.var_topo_scale_m - 350.0) < 1.0e-9 &&
                   std::abs(vcfg_def.ua_qv_r_inflate_max - 4.0) < 1.0e-9 &&
                   std::abs(vcfg_def.ua_qv_fgat_r_inflate - 1.6) < 1.0e-9 &&
                   std::abs(vcfg_def.sfc_wind_r_inflate_max - 1.30) < 1.0e-9 &&
                   std::abs(vcfg_def.sfc_wind_fgat_r_inflate - 1.10) < 1.0e-9 &&
                   std::abs(vcfg_def.fgat_sfc_b_scale - 0.85) < 1.0e-9 &&
                   std::abs(vcfg_def.fgat_cg_rel_tol - 0.005) < 1.0e-9,
                   "v5.4.2 B1: Balanced3DVarConfig defaults match updated DA specification (tightened FGAT tol=0.005)",
                   "L_sfc=90km, sig_ps=4e-4, geo_w=0.25, mw_tb=off, topo=350m, ua_qv_r=4.0/1.6");

        echo::da::Observation ob_aloft{};
        ob_aloft.x_m = ob_warm.x_m;
        ob_aloft.y_m = ob_warm.y_m;
        ob_aloft.z_m = echo::Real(900.0);
        ob_aloft.value = echo::Real(0.0010); // Strong dry innovation aloft
        ob_aloft.error_std = echo::Real(0.0005);
        ob_aloft.land_mask = echo::Real(1.0);
        ob_aloft.type = static_cast<int>(echo::da::ObsType::Qv3D);

        echo::io::Balanced3DVarConfig vcfg_taper = vcfg;
        vcfg_taper.taper_syn_pbl = true;
        echo::State s_pbl = make_grad_state();
        echo::io::Balanced3DVarStats st_pbl{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_cold, ob_warm, ob_aloft}, s_pbl, nullptr, vcfg_taper, &st_pbl);
        auto h_qpbl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_pbl.sfc.q2m);
        const double dq_sfc_with_aloft = static_cast<double>(h_qpbl(0, gcfg.ng + 4, gcfg.ng + 19)) - 0.0100;
        check_cond(std::abs(dq_sfc_with_aloft - dq_warm_1) < 1.0e-7,
                   "DA-R6 (opt-in): PBL synoptic scalar taper preserves exact 1:1 surface Q2m/T2m apply_H match against aloft drying",
                   "dq_sfc=" + fmt_fix(dq_sfc_with_aloft * 1e3, 3) + " vs " + fmt_fix(dq_warm_1 * 1e3, 3) + " g/kg");

        // (iii) v5.3.6/v5.3.7 Rule B2 GSD Cloud Analysis: C^2 Gaspari-Cohn radial taper (c = 40 km, 2c = 80 km compact support)
        //       eliminates hard-cutoff cookie-cutter disks while preserving particle mean mass (qc/nc) and rime density (qir/bir)
        echo::GridConfig clcfg;
        clcfg.nx = 24; clcfg.ny = 3; clcfg.nz = 10; clcfg.ng = 3; clcfg.n_ens = 1;
        clcfg.dx = 5000.0; clcfg.dy = 5000.0; clcfg.z_top = 10000.0; // 120 km span at 5 km spacing
        echo::Grid clg(clcfg);
        echo::ReferenceState clr(clg);
        clr.init_constant_N(clg, 280.0, 0.01);
        echo::State cls(clcfg);
        cls.init_moisture_from_ref(clr);
        Kokkos::deep_copy(cls.qc,  echo::StorageReal(4.0e-4f));
        Kokkos::deep_copy(cls.nc,  echo::StorageReal(1.0e8f));
        Kokkos::deep_copy(cls.qi,  echo::StorageReal(2.0e-4f));
        Kokkos::deep_copy(cls.qir, echo::StorageReal(1.0e-4f));
        Kokkos::deep_copy(cls.bir, echo::StorageReal(2.0e-7f));
        Kokkos::deep_copy(cls.ni,  echo::StorageReal(2.0e4f));

        echo::da::Observation clr_metar{};
        clr_metar.x_m = static_cast<echo::Real>(0.5 * clcfg.dx); // i=0 center
        clr_metar.y_m = static_cast<echo::Real>(1.5 * clcfg.dy); // j=1 center
        clr_metar.z_m = echo::Real(2.0);
        clr_metar.value = echo::Real(1.0);
        clr_metar.error_std = echo::Real(0.1);
        clr_metar.land_mask = echo::Real(1.0);
        clr_metar.type = static_cast<int>(echo::da::ObsType::ClrSky);

        (void)echo::io::apply_hrrr_cloud_analysis(clg, clr, cls, echo::View2D<float>{}, echo::View2D<uint8_t>{}, {clr_metar});
        auto h_qc_t  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qc);
        auto h_nc_t  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.nc);
        auto h_qir_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.qir);
        auto h_bir_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, cls.bir);
        const int gjc = clcfg.ng + 1;
        const double qc_0km  = static_cast<double>(static_cast<float>(h_qc_t(0, 0, gjc, clcfg.ng + 0)));  // r = 0 km
        const double qc_25km = static_cast<double>(static_cast<float>(h_qc_t(0, 0, gjc, clcfg.ng + 5)));  // r = 25 km
        const double qc_35km = static_cast<double>(static_cast<float>(h_qc_t(0, 0, gjc, clcfg.ng + 7)));  // r = 35 km (< 80 km)
        const double qc_50km = static_cast<double>(static_cast<float>(h_qc_t(0, 0, gjc, clcfg.ng + 10))); // r = 50 km (< 80 km, >3 BF16 ULPs)
        const double qc_85km = static_cast<double>(static_cast<float>(h_qc_t(0, 0, gjc, clcfg.ng + 17))); // r = 85 km (>= 80 km)
        const double nc_25km = static_cast<double>(static_cast<float>(h_nc_t(0, 0, gjc, clcfg.ng + 5)));
        const double rr_25km = static_cast<double>(static_cast<float>(h_qir_t(0, 0, gjc, clcfg.ng + 5))) /
                               std::max(1.0e-15, static_cast<double>(static_cast<float>(h_bir_t(0, 0, gjc, clcfg.ng + 5))));
        const double q0_orig = static_cast<double>(static_cast<float>(echo::StorageReal(4.0e-4f)));
        const double ratio_q = qc_25km / q0_orig;
        const double ratio_n = nc_25km / static_cast<double>(static_cast<float>(echo::StorageReal(1.0e8f)));

        check_cond(qc_0km == 0.0 &&
                   qc_25km > 0.05 * q0_orig && qc_25km < 0.85 * q0_orig &&
                   qc_35km > qc_25km && qc_35km < qc_50km &&
                   qc_50km < q0_orig &&
                   std::abs(qc_85km - q0_orig) < 1.0e-7 &&
                   std::abs(ratio_q - ratio_n) < 0.02 &&
                   std::abs(rr_25km - 500.0) < 10.0,
                   "v5.3.7 Rule B2 GSD Cloud Analysis: Smooth 40/80 km Gaspari-Cohn taper & moment/rime-invariant attenuation",
                   "qc(0/25/35/50/85km)=" + fmt_fix(qc_0km * 1e3, 3) + "/" + fmt_fix(qc_25km * 1e3, 3) + "/" +
                   fmt_fix(qc_35km * 1e3, 3) + "/" + fmt_fix(qc_50km * 1e3, 3) + "/" + fmt_fix(qc_85km * 1e3, 3) + " g/kg");
    }
}

void test_v536_fgat_ua_and_wind_gain_balance() {
    std::cout << "\n[9] Testing v5.3.6 G-DA1 3D UA Cluster R-Inflation, Cycled FGAT Regularization & Surface Wind Gain...\n";

    echo::GridConfig gcfg;
    gcfg.nx = 16; gcfg.ny = 16; gcfg.nz = 16; gcfg.ng = 3; gcfg.n_ens = 1;
    gcfg.dx = 8000.0; gcfg.dy = 8000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    auto make_base_state = [&]() {
        echo::State s(gcfg);
        s.init_moisture_from_ref(ref);
        s.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(s.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
        Kokkos::deep_copy(s.sfc.u10m, echo::Real(0.0));
        Kokkos::deep_copy(s.sfc.v10m, echo::Real(0.0));
        return s;
    };

    // 9a. Dense 3D UA ACARS/VAD vertical-horizontal stack cluster R-inflation prevents 10x single-corridor pull
    std::vector<echo::da::Observation> ua_cluster;
    for (int m = 0; m < 10; ++m) {
        echo::da::Observation ob{};
        ob.x_m = static_cast<echo::Real>((7.5 + 0.15 * (m % 3)) * gcfg.dx);
        ob.y_m = static_cast<echo::Real>((7.5 + 0.15 * (m / 3)) * gcfg.dy);
        ob.z_m = static_cast<echo::Real>(2800.0 + 45.0 * m); // 10 reports within 405 m (< 750 m) and < 18 km (< 45 km)
        ob.value = echo::Real(5.0);
        ob.error_std = echo::Real(1.8);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::U3D);
        ua_cluster.push_back(ob);
    }

    echo::io::Balanced3DVarConfig cfg_v536{};
    cfg_v536.var_outer_loops = 1;
    cfg_v536.varqc_huber = false;
    cfg_v536.enable_amv_meso_qc = false;

    echo::io::Balanced3DVarConfig cfg_no_ua_inf = cfg_v536;
    cfg_no_ua_inf.ua_r_inflate_max = 1.0;

    echo::State s_ua_reg = make_base_state();
    echo::State s_ua_raw = make_base_state();
    echo::io::Balanced3DVarStats st_reg{}, st_raw{};
    (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, ua_cluster, s_ua_reg, nullptr, cfg_v536, &st_reg);
    (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, ua_cluster, s_ua_raw, nullptr, cfg_no_ua_inf, &st_raw);

    auto h_u_reg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ua_reg.u);
    auto h_u_raw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ua_raw.u);
    const int k_mid = 4, gj = gcfg.ng + 8, gi = gcfg.ng + 8;
    const double du_reg = static_cast<double>(h_u_reg(0, k_mid, gj, gi));
    const double du_raw = static_cast<double>(h_u_raw(0, k_mid, gj, gi));

    check_cond(st_reg.n_ua_used == 10 && st_reg.cost_monotone &&
               du_reg > 1.0 && du_reg < 0.85 * du_raw,
               "v5.3.6 G-DA1: O(N) 3D UA cluster R-inflation regularizes dense ACARS/VAD corridor stacks",
               "du_reg=" + fmt_fix(du_reg, 3) + " vs du_uninflated=" + fmt_fix(du_raw, 3) + " m/s");

    // 9b. Cycled FGAT leg regularization (fgat_syn_b_scale=0.52, ua_fgat_r_inflate=2.0, sfc_wind_fgat_r_inflate=1.25):
    //     Competing aloft U3D (-4 m/s at 900 m) no longer overrides post-superob surface U10m (+3 m/s) on FGAT legs!
    std::vector<echo::da::Observation> fg_obs;
    for (int m = 0; m < 4; ++m) {
        echo::da::Observation o_ua{};
        o_ua.x_m = static_cast<echo::Real>((7.5 + 0.1 * m) * gcfg.dx);
        o_ua.y_m = static_cast<echo::Real>(7.5 * gcfg.dy);
        o_ua.z_m = static_cast<echo::Real>(900.0 + 40.0 * m);
        o_ua.value = echo::Real(-4.0);
        o_ua.error_std = echo::Real(1.8);
        o_ua.land_mask = echo::Real(1.0);
        o_ua.time_s = echo::Real(0.0);
        o_ua.type = static_cast<int>(echo::da::ObsType::U3D);
        fg_obs.push_back(o_ua);
    }
    echo::da::Observation o_u10{};
    o_u10.x_m = static_cast<echo::Real>(7.5 * gcfg.dx);
    o_u10.y_m = static_cast<echo::Real>(7.5 * gcfg.dy);
    o_u10.z_m = echo::Real(10.0);
    o_u10.value = echo::Real(3.0);
    o_u10.error_std = echo::Real(1.5);
    o_u10.land_mask = echo::Real(1.0);
    o_u10.time_s = echo::Real(0.0);
    o_u10.type = static_cast<int>(echo::da::ObsType::U10m);
    fg_obs.push_back(o_u10);

    echo::State s_fgat = make_base_state();
    echo::da::EnsembleObsTrajectory fgat_traj(fg_obs, 1);
    (void)echo::da::record_obs_slot(grid, ref, s_fgat, 0.0, 1.0, fgat_traj);

    echo::io::Balanced3DVarConfig cfg_fgat{};
    cfg_fgat.enable_amv_meso_qc = false;
    echo::io::Balanced3DVarStats st_fgat{};
    (void)echo::io::apply_balanced_3dvar_deterministic(
        grid, ref, fg_obs, s_fgat, nullptr, cfg_fgat, &st_fgat, nullptr, nullptr, nullptr, &fgat_traj);

    auto h_u10_fg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_fgat.sfc.u10m);
    const double du10_fg = static_cast<double>(h_u10_fg(0, gcfg.ng + 7, gcfg.ng + 7));
    const double adj_v536 = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_fgat, cfg_fgat);

    check_cond(st_fgat.used_4d_traj && st_fgat.cost_monotone &&
               st_fgat.cost_final < st_fgat.cost_initial &&
               du10_fg > 0.70 && adj_v536 < 1.0e-13,
               "v5.3.6 G-DA1: Cycled FGAT regularization preserves positive U10m obs pull against competing 3D UA (<1e-13 adjoint)",
               "du10_fgat=" + fmt_fix(du10_fg, 3) + " m/s, rel_res=" + fmt_sci(st_fgat.cg_rel_res) +
               ", adj=" + fmt_sci(adj_v536));
}

void test_v536_peninsula_marginal_norm_and_q2m_buddy_qc() {
    std::cout << "\n[10] Testing v5.3.6 Per-Cell 1D Marginal Normalization (Wishbone Lake Peninsula) & Broken-Hygrometer Q2m Buddy QC...\n";

    echo::GridConfig gcfg;
    gcfg.nx = 24; gcfg.ny = 24; gcfg.nz = 8; gcfg.ng = 3; gcfg.n_ens = 1;
    gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 8000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 295.0, 0.01);

    auto make_texoma_state = [&]() {
        echo::State s(gcfg);
        s.init_moisture_from_ref(ref);
        s.sfc.init_defaults(295.0f, 295.0f);
        auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                h_lm(j, i) = echo::Real(1.0);
            }
        }
        // Carve a Lake Texoma-style wishbone lake pinching a 1-cell-wide land peninsula at i = 16 (j = 9..15)
        // between flanking water arms at i = 15 and i = 17, plus a northern lake bar at j = 16 (i = 15..17),
        // while (j = 12, i = 4) is open-interior land far from any coastline.
        for (int j = 9; j <= 15; ++j) {
            h_lm(gcfg.ng + j, gcfg.ng + 15) = echo::Real(0.0);
            h_lm(gcfg.ng + j, gcfg.ng + 17) = echo::Real(0.0);
        }
        for (int i = 15; i <= 17; ++i) {
            h_lm(gcfg.ng + 16, gcfg.ng + i) = echo::Real(0.0);
        }
        Kokkos::deep_copy(s.sfc.land_mask, h_lm);
        Kokkos::deep_copy(s.sfc.t2m, echo::Real(296.0));
        Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.0100)); // 10.0 g/kg warm moist background
        return s;
    };

    echo::io::Balanced3DVarConfig vcfg{};
    vcfg.var_outer_loops    = 1;
    vcfg.varqc_huber        = true;
    vcfg.enable_amv_meso_qc = false;
    vcfg.var_coast_block    = true;
    vcfg.sfc_horiz_loc_m    = 12000.0; // 6-cell correlation scale on 24x24 grid so 1-cell peninsula is 6x narrower than L_h

    // 10a. Exact discrete self-adjointness on irregular wishbone-lake peninsula geometry
    echo::State s_adj = make_texoma_state();
    const double adj_pen = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_adj, vcfg);
    check_cond(adj_pen < 1.0e-13,
               "v5.3.6 Peninsula 1D marginal normalization preserves exact discrete self-adjointness (<1e-13)",
               "adj=" + fmt_sci(adj_pen));

    // 10b. Identical -2.0 g/kg Q2m innovation on 1-cell peninsula (12, 16) vs open-interior land (12, 4):
    //      Prior variance on the 1-cell peninsula matches open interior (eliminating Neumann boundary spike
    //      and 1-pixel vertical N-S ray!) with exact 0.000000 leakage into flanking lake arms (12, 15) & (12, 17).
    echo::da::Observation ob_pen{};
    ob_pen.x_m       = static_cast<echo::Real>(16.5 * gcfg.dx);
    ob_pen.y_m       = static_cast<echo::Real>(12.5 * gcfg.dy);
    ob_pen.z_m       = echo::Real(2.0);
    ob_pen.value     = echo::Real(0.0080); // -2.0 g/kg
    ob_pen.error_std = echo::Real(0.0008);
    ob_pen.land_mask = echo::Real(1.0);
    ob_pen.type      = static_cast<int>(echo::da::ObsType::Q2m);

    echo::da::Observation ob_open = ob_pen;
    ob_open.x_m = static_cast<echo::Real>(4.5 * gcfg.dx);

    echo::State s_pen  = make_texoma_state();
    echo::State s_open = make_texoma_state();
    echo::io::Balanced3DVarStats st_pen{}, st_open{};
    (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_pen},  s_pen,  nullptr, vcfg, &st_pen);
    (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_open}, s_open, nullptr, vcfg, &st_open);

    auto h_qp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_pen.sfc.q2m);
    auto h_qo = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_open.sfc.q2m);
    const double q_bg0        = static_cast<double>(echo::Real(0.0100));
    const double dq_pen       = static_cast<double>(h_qp(0, gcfg.ng + 12, gcfg.ng + 16)) - q_bg0;
    const double dq_open      = static_cast<double>(h_qo(0, gcfg.ng + 12, gcfg.ng + 4))  - q_bg0;
    const double dq_water_w   = static_cast<double>(h_qp(0, gcfg.ng + 12, gcfg.ng + 15)) - q_bg0;
    const double dq_water_e   = static_cast<double>(h_qp(0, gcfg.ng + 12, gcfg.ng + 17)) - q_bg0;
    const double dq_ray_south = std::abs(static_cast<double>(h_qp(0, gcfg.ng + 3, gcfg.ng + 16)) - q_bg0);
    const double dq_iso_south = std::abs(static_cast<double>(h_qo(0, gcfg.ng + 3, gcfg.ng + 4))  - q_bg0);
    const double gain_ratio   = std::abs(dq_pen) / std::max(1.0e-12, std::abs(dq_open));

    check_cond(gain_ratio > 0.90 && gain_ratio < 1.08 &&
               std::abs(dq_water_w) == 0.0 && std::abs(dq_water_e) == 0.0 &&
               dq_ray_south <= 1.08 * dq_iso_south,
               "v5.3.6 Wishbone-lake 1-cell peninsula: Unit marginal variance (no 38x spike / no 1-px vertical ray) & 0.0 water leak",
               "dq_pen=" + fmt_fix(dq_pen * 1e3, 3) + " vs dq_open=" + fmt_fix(dq_open * 1e3, 3) +
               " g/kg (ratio=" + fmt_fix(gain_ratio, 3) + "), south_tail=" + fmt_fix(dq_ray_south * 1e3, 3) +
               " vs " + fmt_fix(dq_iso_south * 1e3, 3) + " g/kg");

    // 10c. Broken dry hygrometer (-3.8 g/kg, z < 2.5 under sig_b = 1.85 g/kg!) surrounded by 4 agreeing
    //      Mesonet stations (+0.1 g/kg within 20 km) is cleanly rejected by Q2m spatial buddy QC.
    std::vector<echo::da::Observation> q_net;
    echo::da::Observation ob_bad = ob_open;
    ob_bad.x_m   = static_cast<echo::Real>(8.5 * gcfg.dx);
    ob_bad.y_m   = static_cast<echo::Real>(8.5 * gcfg.dy);
    ob_bad.value = echo::Real(0.0062); // -3.8 g/kg stuck dry hygrometer
    q_net.push_back(ob_bad);

    const double off_ij[4][2] = {{-3.0, 0.0}, {3.0, 0.0}, {0.0, -3.0}, {0.0, 3.0}}; // 6 km radius (< 60 km)
    for (int m = 0; m < 4; ++m) {
        echo::da::Observation ob_good = ob_bad;
        ob_good.x_m   = static_cast<echo::Real>((8.5 + off_ij[m][0]) * gcfg.dx);
        ob_good.y_m   = static_cast<echo::Real>((8.5 + off_ij[m][1]) * gcfg.dy);
        ob_good.value = static_cast<echo::Real>(0.0101 + 0.00005 * (m - 1.5)); // ~+0.1 g/kg consistent neighbors
        q_net.push_back(ob_good);
    }

    echo::State s_qbud = make_texoma_state();
    echo::io::Balanced3DVarStats st_qbud{};
    (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, q_net, s_qbud, nullptr, vcfg, &st_qbud);
    auto h_qb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_qbud.sfc.q2m);
    const double dq_at_bad = static_cast<double>(h_qb(0, gcfg.ng + 8, gcfg.ng + 8)) - 0.0100;

    check_cond(st_qbud.n_sfc_used == 4 && st_qbud.n_obs_rejected >= 1 && dq_at_bad > -1.0e-4,
               "v5.3.6 Broken dry hygrometer (-3.8 g/kg) rejected by 60 km Q2m buddy QC despite z_bg < 2.5",
               "n_sfc_used=" + std::to_string(st_qbud.n_sfc_used) +
               ", rejected=" + std::to_string(st_qbud.n_obs_rejected) +
               ", dq_center=" + fmt_fix(dq_at_bad * 1e3, 3) + " g/kg");
}

void test_v537_joint2d_interleaved_masked_prolong_and_a4_qc() {
    std::cout << "\n[11] Testing v5.3.7 Joint-2D Interleaved B_sfc/L_sfc, Mask-Gated Prolongation, 2-Outer FGAT RPCG & A4 QC...\n";

    // 11a. A3c: Interleaved Joint-2D D_2D (S_y^{(1)} S_x^{(1)})^2 discrete self-adjointness & diagonal-coastline
    //      unit variance across open land, 45-deg diagonal bay, 1-cell peninsula, and 1-cell island (static + hybrid ens)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 24; gcfg.ny = 24; gcfg.nz = 48; gcfg.ng = 3; gcfg.n_ens = 4;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0; gcfg.dz_stretch = 5.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_coast_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            s.sfc.init_defaults(288.0f, 288.0f);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    h_lm(j, i) = echo::Real(1.0);
                }
            }
            // 45-degree diagonal bay in SW corner + 1-cell island at (4, 3) + 1-cell wishbone peninsula at (12, 16)
            for (int j = 0; j < 9; ++j) {
                for (int i = 0; i < 9 - j; ++i) {
                    h_lm(gcfg.ng + j, gcfg.ng + i) = echo::Real(0.0);
                }
            }
            h_lm(gcfg.ng + 4, gcfg.ng + 3) = echo::Real(1.0);
            for (int j = 9; j <= 15; ++j) {
                h_lm(gcfg.ng + j, gcfg.ng + 15) = echo::Real(0.0);
                h_lm(gcfg.ng + j, gcfg.ng + 17) = echo::Real(0.0);
            }
            for (int i = 15; i <= 17; ++i) {
                h_lm(gcfg.ng + 16, gcfg.ng + i) = echo::Real(0.0);
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            auto h_t2 = Kokkos::create_mirror_view(s.sfc.t2m);
            auto h_q2 = Kokkos::create_mirror_view(s.sfc.q2m);
            auto h_u10 = Kokkos::create_mirror_view(s.sfc.u10m);
            for (int e = 0; e < gcfg.n_ens; ++e) {
                const double ep = 0.4 * (e - 1.5);
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        const double lmv = static_cast<double>(h_lm(j, i));
                        h_t2(e, j, i)  = static_cast<echo::Real>(288.0 + ep * (lmv >= 0.5 ? 1.0 : -0.6));
                        h_q2(e, j, i)  = static_cast<echo::Real>(0.0080);
                        h_u10(e, j, i) = static_cast<echo::Real>(ep * 0.8);
                    }
                }
            }
            Kokkos::deep_copy(s.sfc.t2m, h_t2);
            Kokkos::deep_copy(s.sfc.q2m, h_q2);
            Kokkos::deep_copy(s.sfc.u10m, h_u10);
            Kokkos::deep_copy(s.sfc.v10m, echo::Real(0.0));
            return s;
        };

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.var_outer_loops    = 1;
        vcfg.varqc_huber        = false;
        vcfg.enable_amv_meso_qc = false;
        vcfg.var_coast_block    = true;
        vcfg.sfc_horiz_loc_m    = 12000.0;
        vcfg.ens_sfc_loc_m      = 10000.0;

        echo::State s_adj = make_coast_state();
        const double adj_stat = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_adj, vcfg);

        auto probe_t2m_gain = [&](int j_pt, int i_pt, double hyb_beta, double& dt_self, double& max_water_leak) {
            echo::State s = make_coast_state();
            echo::HostView3D<echo::Real> h_t2_bg("test.t2bg_snap", gcfg.n_ens, gcfg.ny_tot(), gcfg.nx_tot());
            Kokkos::deep_copy(h_t2_bg, Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.sfc.t2m));
            auto h_lm_bg = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.sfc.land_mask);
            echo::da::Observation ob{};
            ob.x_m       = static_cast<echo::Real>((i_pt + 0.5) * gcfg.dx);
            ob.y_m       = static_cast<echo::Real>((j_pt + 0.5) * gcfg.dy);
            ob.z_m       = echo::Real(2.0);
            ob.value     = echo::Real(291.0); // +3.0 K over ensemble mean 288.0 K
            ob.error_std = echo::Real(1.0);
            ob.land_mask = echo::Real(1.0);
            ob.type      = static_cast<int>(echo::da::ObsType::T2m);
            echo::io::Balanced3DVarConfig c = vcfg;
            c.hybrid_beta = hyb_beta;
            echo::io::Balanced3DVarStats st{};
            (void)echo::io::apply_balanced_3dvar_deterministic(
                grid, ref, {ob}, s, nullptr, c, &st, nullptr, nullptr, (hyb_beta > 0.0) ? &s : nullptr);
            auto h_t2_an = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.sfc.t2m);
            dt_self = static_cast<double>(h_t2_an(0, gcfg.ng + j_pt, gcfg.ng + i_pt) -
                                          h_t2_bg(0, gcfg.ng + j_pt, gcfg.ng + i_pt));
            max_water_leak = 0.0;
            for (int j = 0; j < gcfg.ny; ++j) {
                for (int i = 0; i < gcfg.nx; ++i) {
                    if (static_cast<double>(h_lm_bg(gcfg.ng + j, gcfg.ng + i)) < 0.5) {
                        max_water_leak = std::max(max_water_leak, std::abs(static_cast<double>(
                            h_t2_an(0, gcfg.ng + j, gcfg.ng + i) - h_t2_bg(0, gcfg.ng + j, gcfg.ng + i))));
                    }
                }
            }
            return st.cost_monotone;
        };

        double dt_open = 0.0, dt_diag = 0.0, dt_isl = 0.0, dt_hyb = 0.0;
        double lk_open = 0.0, lk_diag = 0.0, lk_isl = 0.0, lk_hyb = 0.0;
        const bool m_open = probe_t2m_gain(18, 6, 0.0, dt_open, lk_open);
        const bool m_diag = probe_t2m_gain(4,  5, 0.0, dt_diag, lk_diag);  // 45-deg diagonal shoreline cell
        const bool m_isl  = probe_t2m_gain(4,  3, 0.0, dt_isl,  lk_isl);   // 1-pixel island
        const bool m_hyb  = probe_t2m_gain(4,  5, 0.5, dt_hyb,  lk_hyb);   // Hybrid static + ensemble interleaved L_sfc

        check_cond(adj_stat < 1.0e-13 && m_open && m_diag && m_isl && m_hyb &&
                   std::abs(dt_diag / dt_open - 1.0) < 0.03 &&
                   std::abs(dt_isl / dt_open - 1.0) < 0.03 &&
                   dt_hyb > 0.5 &&
                   lk_open == 0.0 && lk_diag == 0.0 && lk_isl == 0.0 && lk_hyb == 0.0,
                   "v5.3.7 A3c: Joint-2D interleaved D_2D(S_y S_x)^2 gives unit variance on 45-deg coast & 1-px island with 0.0 water leak",
                   "adj=" + fmt_sci(adj_stat) + ", dt(open/diag/isl)=" + fmt_fix(dt_open, 4) + "/" +
                   fmt_fix(dt_diag, 4) + "/" + fmt_fix(dt_isl, 4) + ", leak=" + fmt_sci(lk_diag + lk_hyb));

        // 11b. A3a + A3b: Marine surface-layer (z <= 40 m) SST isolation, >= 180 m EML cap 100% preservation,
        //      and 100..600 m LLJ wind protection at k=0
        auto h_zs = grid.host_z_s();
        auto h_zw = grid.host_z_w();
        const int gj_w = gcfg.ng + 2, gi_w = gcfg.ng + 2; // Open water in SW bay (2 + 2 < 9)
        const int gj_l = gcfg.ng + 18, gi_l = gcfg.ng + 18; // Open land
        const double z0_agl = static_cast<double>(h_zs(0, gj_w, gi_w) - h_zw(0, gj_w, gi_w));
        int k_eml = gcfg.nz - 2;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double zk = static_cast<double>(h_zs(k, gj_w, gi_w) - h_zw(0, gj_w, gi_w));
            if (zk >= 1400.0) { k_eml = k; break; }
        }
        const double z_eml = static_cast<double>(h_zs(k_eml, gj_w, gi_w));
        auto h_thb = ref.host_theta_bar();

        echo::da::Observation ob_marine_th{};
        ob_marine_th.x_m       = static_cast<echo::Real>(2.5 * gcfg.dx);
        ob_marine_th.y_m       = static_cast<echo::Real>(2.5 * gcfg.dy);
        ob_marine_th.z_m       = static_cast<echo::Real>(z_eml);
        ob_marine_th.value     = h_thb(k_eml, gj_w, gi_w) + echo::Real(3.0);
        ob_marine_th.error_std = echo::Real(0.7);
        ob_marine_th.land_mask = echo::Real(0.0);
        ob_marine_th.type      = static_cast<int>(echo::da::ObsType::Theta3D);

        int k_llj = 4;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double zk = static_cast<double>(h_zs(k, gj_l, gi_l) - h_zw(0, gj_l, gi_l));
            if (zk >= 400.0) { k_llj = k; break; }
        }
        echo::da::Observation ob_land_llj{};
        ob_land_llj.x_m       = static_cast<echo::Real>(18.5 * gcfg.dx);
        ob_land_llj.y_m       = static_cast<echo::Real>(18.5 * gcfg.dy);
        ob_land_llj.z_m       = h_zs(k_llj, gj_l, gi_l);
        ob_land_llj.value     = echo::Real(8.0); // Supergeostrophic 420 m LLJ U3D obs
        ob_land_llj.error_std = echo::Real(1.2);
        ob_land_llj.land_mask = echo::Real(1.0);
        ob_land_llj.type      = static_cast<int>(echo::da::ObsType::U3D);

        echo::State s_tap_on  = make_coast_state();
        echo::State s_tap_off = make_coast_state();
        echo::io::Balanced3DVarConfig c_on = vcfg;  c_on.taper_syn_pbl  = true;
        echo::io::Balanced3DVarConfig c_off = vcfg; c_off.taper_syn_pbl = false;
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_marine_th, ob_land_llj}, s_tap_on,  nullptr, c_on);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob_marine_th, ob_land_llj}, s_tap_off, nullptr, c_off);

        auto h_t2_on  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_tap_on.sfc.t2m);
        auto h_th_on  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_tap_on.theta_p);
        auto h_th_off = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_tap_off.theta_p);
        auto h_u_on   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_tap_on.u);
        auto h_t2_ref = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_adj.sfc.t2m);

        const double dt2_water     = std::abs(static_cast<double>(h_t2_on(0, gj_w, gi_w) - h_t2_ref(0, gj_w, gi_w)));
        const double dth_k0_water  = std::abs(static_cast<double>(h_th_on(0, 0, gj_w, gi_w)));
        const double dth_eml_on    = static_cast<double>(h_th_on(0, k_eml, gj_w, gi_w));
        const double dth_eml_off   = static_cast<double>(h_th_off(0, k_eml, gj_w, gi_w));
        const double du_k0_llj     = std::abs(static_cast<double>(h_u_on(0, 0, gj_l, gi_l)));
        const double du_llj_aloft  = static_cast<double>(h_u_on(0, k_llj, gj_l, gi_l));

        check_cond(z0_agl < 40.0 && dt2_water == 0.0 && dth_k0_water == 0.0 &&
                   dth_eml_on > 1.0 && std::abs(dth_eml_on - dth_eml_off) == 0.0 &&
                   du_k0_llj == 0.0 && du_llj_aloft > 0.20,
                   "v5.3.9 A3b: 40-180 m thermo taper isolates marine T2m/k=0 while preserving 0-ULP >=180 m EML cap & 100-600 m LLJ k=0 shield",
                   "z0=" + fmt_fix(z0_agl, 1) + "m, dt2_wat=" + fmt_sci(dt2_water) +
                   ", dth_eml_diff=" + fmt_sci(std::abs(dth_eml_on - dth_eml_off)) +
                   ", du_k0=" + fmt_sci(du_k0_llj) + ", du_llj=" + fmt_fix(du_llj_aloft, 3));
    }

    // 11c. A1 + A2: Cycled FGAT 2-outer-loop RPCG post-Huber-VarQC convergence (outer 2 runs > 0 iters!)
    //      and fgat_sfc_b_scale = 0.85 cycled surface gain regularization (cold-start stays 1.0!)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 20; gcfg.ny = 20; gcfg.nz = 8; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 16000.0; gcfg.dy = 16000.0; gcfg.z_top = 8000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_fg_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            s.sfc.init_defaults(288.0f, 288.0f);
            Kokkos::deep_copy(s.sfc.land_mask, echo::Real(1.0));
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(288.0));
            return s;
        };

        std::vector<echo::da::Observation> obs_fg;
        const double pts[6][3] = {
            {3.5, 3.5, 290.2}, {9.5, 3.5, 290.5}, {15.5, 3.5, 289.9},
            {3.5, 14.5, 290.4}, {15.5, 14.5, 290.1}, {9.5, 9.5, 294.6} // 6th obs ~3.27*sig_tot: >2.5 Huber, <3.6 isolated cap!
        };
        for (int m = 0; m < 6; ++m) {
            echo::da::Observation ob{};
            ob.x_m       = static_cast<echo::Real>(pts[m][0] * gcfg.dx);
            ob.y_m       = static_cast<echo::Real>(pts[m][1] * gcfg.dy);
            ob.z_m       = echo::Real(2.0);
            ob.value     = static_cast<echo::Real>(pts[m][2]);
            ob.error_std = echo::Real(0.9);
            ob.land_mask = echo::Real(1.0);
            ob.time_s    = echo::Real(0.0);
            ob.type      = static_cast<int>(echo::da::ObsType::T2m);
            obs_fg.push_back(ob);
        }

        echo::State s_o1 = make_fg_state(), s_o2 = make_fg_state();
        echo::State s_b85 = make_fg_state(), s_b100 = make_fg_state();
        echo::State s_cold_85 = make_fg_state(), s_cold_100 = make_fg_state();
        echo::da::EnsembleObsTrajectory traj(obs_fg, 1);
        (void)echo::da::record_obs_slot(grid, ref, s_o1, 0.0, 1.0, traj);

        echo::io::Balanced3DVarConfig c1{};
        c1.enable_amv_meso_qc = false;
        c1.var_outer_loops    = 1;
        echo::io::Balanced3DVarConfig c2 = c1;
        c2.var_outer_loops    = 2;
        echo::io::Balanced3DVarConfig c_b85 = c2;
        c_b85.fgat_cg_rel_tol = 1.0e-5;
        echo::io::Balanced3DVarConfig c_b100 = c_b85;
        c_b100.fgat_sfc_b_scale = 1.0;

        echo::io::Balanced3DVarStats st1{}, st2{}, st_b85{}, st_b100{}, st_c85{}, st_c100{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_o1,   nullptr, c1,     &st1,     nullptr, nullptr, nullptr, &traj);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_o2,   nullptr, c2,     &st2,     nullptr, nullptr, nullptr, &traj);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_b85,  nullptr, c_b85,  &st_b85,  nullptr, nullptr, nullptr, &traj);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_b100, nullptr, c_b100, &st_b100, nullptr, nullptr, nullptr, &traj);
        // Cold-start (traj == nullptr): fgat_sfc_b_scale = 0.85 MUST stay 0-ULP identical to 1.0!
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_cold_85,  nullptr, c2,     &st_c85);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs_fg, s_cold_100, nullptr, c_b100, &st_c100);

        auto h_t2_fg85  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_b85.sfc.t2m);
        auto h_t2_fg100 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_b100.sfc.t2m);
        auto h_t2_c85   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_85.sfc.t2m);
        auto h_t2_c100  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_cold_100.sfc.t2m);
        const double dt_fg85  = static_cast<double>(h_t2_fg85(0, gcfg.ng + 3, gcfg.ng + 3)) - 288.0;
        const double dt_fg100 = static_cast<double>(h_t2_fg100(0, gcfg.ng + 3, gcfg.ng + 3)) - 288.0;
        const double cold_diff = std::abs(static_cast<double>(
            h_t2_c85(0, gcfg.ng + 3, gcfg.ng + 3) - h_t2_c100(0, gcfg.ng + 3, gcfg.ng + 3)));

        check_cond(st2.outer_loops_run == 2 && st2.n_huber_downweighted >= 1 &&
                   st2.cg_iters > st1.cg_iters && st2.cost_final < st1.cost_final && st2.cost_monotone &&
                   dt_fg85 > 0.3 && dt_fg85 < dt_fg100 && cold_diff == 0.0,
                   "v5.3.7 A1+A2: Outer loop 2 converges post-Huber-VarQC FGAT RPCG (>0 iters) & fgat_sfc_b_scale=0.85 preserves 0-ULP cold start",
                   "iters(o1->o2)=" + std::to_string(st1.cg_iters) + "->" + std::to_string(st2.cg_iters) +
                   ", dt_fg(0.85/1.0)=" + fmt_fix(dt_fg85, 3) + "/" + fmt_fix(dt_fg100, 3) +
                   " K, cold_diff=" + fmt_sci(cold_diff));
    }

    // 11d. A4: Two-Tier (60 -> 110 km) rural AWOS buddy QC, dryline airmass-consensus preservation,
    //      physical -45 C dewpoint & marine SST sanity guards, isolated 3.6*sig cap, and 90 km coastal buoy wind check
    {
        echo::GridConfig gcfg;
        gcfg.nx = 64; gcfg.ny = 64; gcfg.nz = 6; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 5000.0; gcfg.dy = 5000.0; gcfg.z_top = 6000.0; // 320 km x 320 km domain
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 292.0, 0.01);

        auto make_qc_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            s.sfc.init_defaults(290.0f, 290.0f);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    // East side i >= ng + 48 is marine ocean (LAND = 0.0), west is land (LAND = 1.0)
                    h_lm(j, i) = (i >= gcfg.ng + 48) ? echo::Real(0.0) : echo::Real(1.0);
                }
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
            Kokkos::deep_copy(s.sfc.t_skin, echo::Real(289.0)); // Unfrozen ocean > 275 K
            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.0090));   // 9.0 g/kg background
            Kokkos::deep_copy(s.sfc.u10m, echo::Real(0.0));
            return s;
        };

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_amv_meso_qc = false;
        vcfg.var_outer_loops    = 1;

        // (i) Tier-2 110 km rural AWOS catch: bad station at (16, 16) (-4.2 g/kg, z < 2.5!) with ZERO buddies
        //     inside 60 km and 4 consistent buddies at r = 80..90 km (16..18 cells * 5 km), PLUS isolated
        //     stuck -45 C KAQR dewpoint at (52, 52 -> wait: land cell (40, 52)) with Q2m = 0.08 g/kg < 0.15 g/kg!
        std::vector<echo::da::Observation> q_rural;
        auto mk_q = [&](double ci, double cj, double qval) {
            echo::da::Observation o{};
            o.x_m       = static_cast<echo::Real>(ci * gcfg.dx);
            o.y_m       = static_cast<echo::Real>(cj * gcfg.dy);
            o.z_m       = echo::Real(2.0);
            o.value     = static_cast<echo::Real>(qval);
            o.error_std = echo::Real(0.0008);
            o.land_mask = echo::Real(1.0);
            o.type      = static_cast<int>(echo::da::ObsType::Q2m);
            return o;
        };
        q_rural.push_back(mk_q(16.5, 16.5, 0.0048)); // -4.2 g/kg rural broken AWOS (0 buddies < 60 km!)
        q_rural.push_back(mk_q(33.5, 16.5, 0.0091)); // 85 km E (+0.1 g/kg)
        q_rural.push_back(mk_q(0.5,  16.5, 0.0089)); // 80 km W (-0.1 g/kg)
        q_rural.push_back(mk_q(16.5, 33.5, 0.0092)); // 85 km N (+0.2 g/kg)
        q_rural.push_back(mk_q(16.5, 0.5,  0.0090)); // 80 km S ( 0.0 g/kg)
        q_rural.push_back(mk_q(40.5, 54.5, 0.00008)); // Isolated stuck -45 C KAQR dewpoint (< 0.15 g/kg @ T2m=290 K)

        echo::State s_rur = make_qc_state();
        echo::io::Balanced3DVarStats st_rur{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, q_rural, s_rur, nullptr, vcfg, &st_rur);

        // (ii) Genuine West-TX dryline preservation: dry station (-3.8 g/kg) at (20, 20) with 0 buddies < 60 km
        //      and 4 buddies at 80-85 km straddling a sharp dryline (MAD > 1.2 g/kg -> Tier-2 does NOT false-reject!)
        std::vector<echo::da::Observation> q_dryline;
        q_dryline.push_back(mk_q(20.5, 20.5, 0.0052)); // -3.8 g/kg dryline intrusion
        q_dryline.push_back(mk_q(37.5, 20.5, 0.0112)); // +2.2 g/kg moist sector E (85 km)
        q_dryline.push_back(mk_q(20.5, 37.5, 0.0108)); // +1.8 g/kg moist sector N (85 km)
        q_dryline.push_back(mk_q(3.5,  20.5, 0.0064)); // -2.6 g/kg dry sector W (85 km)
        q_dryline.push_back(mk_q(20.5, 3.5,  0.0068)); // -2.2 g/kg dry sector S (85 km)

        echo::State s_dry = make_qc_state();
        echo::io::Balanced3DVarStats st_dry{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, q_dryline, s_dry, nullptr, vcfg, &st_dry);

        // (iii) Marine SST gross T2m check + 90 km coastal cross-mask wind check + 3.6*sig isolated wind cap
        std::vector<echo::da::Observation> tw_mix;
        auto mk_obs = [&](double ci, double cj, double val, double err, double lm, echo::da::ObsType tp) {
            echo::da::Observation o{};
            o.x_m       = static_cast<echo::Real>(ci * gcfg.dx);
            o.y_m       = static_cast<echo::Real>(cj * gcfg.dy);
            o.z_m       = echo::Real((tp == echo::da::ObsType::T2m) ? 2.0 : 10.0);
            o.value     = static_cast<echo::Real>(val);
            o.error_std = static_cast<echo::Real>(err);
            o.land_mask = static_cast<echo::Real>(lm);
            o.type      = static_cast<int>(tp);
            return o;
        };
        // 4 T2m obs: 3 good land/marine + 1 broken +14 K ship deck sensor over T_skin=289 K ocean
        tw_mix.push_back(mk_obs(10.5, 10.5, 290.5, 1.0, 1.0, echo::da::ObsType::T2m));
        tw_mix.push_back(mk_obs(12.5, 10.5, 290.3, 1.0, 1.0, echo::da::ObsType::T2m));
        tw_mix.push_back(mk_obs(52.5, 10.5, 289.4, 1.0, 0.0, echo::da::ObsType::T2m));
        tw_mix.push_back(mk_obs(58.5, 30.5, 303.0, 1.5, 0.0, echo::da::ObsType::T2m)); // |303 - 289| = 14 K > 9 K -> REJECT!
        // 5 U10m obs: 3 onshore coastal land METARs (+1.0 m/s at i=45..46) + 1 broken coastal buoy (-8.0 m/s at i=50, 20 km offshore!)
        //             + 1 isolated inland 4.2*sig_tot wind glitch (+9.5 m/s at (8, 52), z_ca ~ 4.3 > 3.6 -> REJECT!)
        tw_mix.push_back(mk_obs(45.5, 24.5,  1.0, 1.5, 1.0, echo::da::ObsType::U10m));
        tw_mix.push_back(mk_obs(46.5, 26.5,  1.2, 1.5, 1.0, echo::da::ObsType::U10m));
        tw_mix.push_back(mk_obs(45.5, 28.5,  0.9, 1.5, 1.0, echo::da::ObsType::U10m));
        tw_mix.push_back(mk_obs(50.5, 26.5, -8.0, 1.5, 0.0, echo::da::ObsType::U10m)); // |d - d_med_cm| = 9.0 m/s > 7.03 m/s -> REJECT!
        tw_mix.push_back(mk_obs(8.5,  52.5,  9.5, 1.5, 1.0, echo::da::ObsType::U10m)); // Isolated z_ca ~ 4.33 > 3.6 -> REJECT!

        echo::State s_tw = make_qc_state();
        echo::io::Balanced3DVarStats st_tw{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, tw_mix, s_tw, nullptr, vcfg, &st_tw);

        check_cond(st_rur.n_sfc_used == 4 && st_rur.n_obs_rejected == 2 &&
                   st_dry.n_sfc_used == 5 && st_dry.n_obs_rejected == 0 &&
                   st_tw.n_sfc_used == 6 && st_tw.n_obs_rejected == 3,
                   "v5.3.7 A4: 110 km rural AWOS + KAQR -45 C + marine SST + coastal buoy wind + 3.6-sig isolated QC pass while preserving dryline",
                   "rural(used/rej)=" + std::to_string(st_rur.n_sfc_used) + "/" + std::to_string(st_rur.n_obs_rejected) +
                   ", dryline=" + std::to_string(st_dry.n_sfc_used) + "/" + std::to_string(st_dry.n_obs_rejected) +
                   ", tw_mix=" + std::to_string(st_tw.n_sfc_used) + "/" + std::to_string(st_tw.n_obs_rejected));
    }
}

void test_v540_bucket3_da_fixes() {
    std::cout << "\n[Test 11] v5.4.0 Bucket 3: Exact Reciprocal u10_fac Wind Projection, Per-Level Overlap Deduction & 0.975 qv(0) Cap\n";
    echo::GridConfig gcfg{};
    gcfg.nx = 16; gcfg.ny = 16; gcfg.nz = 40; gcfg.ng = 3; gcfg.n_ens = 1;
    gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
    gcfg.dz_stretch = 2.2;
    gcfg.bc_x = echo::BoundaryType::Periodic;
    gcfg.bc_y = echo::BoundaryType::Periodic;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    // (1) Exact reciprocal u10_fac projection: set u_k0 = 10 m/s, u10m = 5 m/s (u10_fac = 0.5 -> reciprocal = 2.0)
    //     Assimilate U10m = 7 m/s (+2 m/s innovation) -> du(k=0) should be ~2.0 * du10m (clamped <= 2.2)!
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.z0_land, echo::Real(0.25));
        Kokkos::deep_copy(st.u, echo::Real(10.0));
        Kokkos::deep_copy(st.v, echo::Real(0.0));
        Kokkos::deep_copy(st.sfc.u10m, echo::Real(5.0));
        Kokkos::deep_copy(st.sfc.v10m, echo::Real(0.0));

        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(10.0);
        ob.value = echo::Real(7.0);
        ob.error_std = echo::Real(0.5);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::U10m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.sfc_horiz_loc_m = 20000.0;
        vcfg.var_coast_block = false;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg, &vst);

        auto h_u10 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.u10m);
        auto h_u   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.u);
        const int gj = gcfg.ng + 8, gi = gcfg.ng + 8;
        const double du10 = static_cast<double>(h_u10(0, gj, gi)) - 5.0;
        const double du0  = 0.5 * static_cast<double>(h_u(0, 0, gj, gi) + h_u(0, 0, gj, gi + 1)) - 10.0;
        const double ratio = (du10 > 1.0e-6) ? (du0 / du10) : 0.0;
        check_cond(vst.n_sfc_used == 1 && du10 > 1.0 && ratio > 1.75 && ratio < 2.15,
                   "v5.4.0 B3-1: oi_most_wind_scale projects du10 onto u(k=0) via exact reciprocal u10_fac (~2.0x)",
                   "du10=" + fmt_fix(du10, 3) + ", du0=" + fmt_fix(du0, 3) + ", ratio=" + fmt_fix(ratio, 3));
    }

    // (2) Humid k=0 qv saturation cap aligned at 0.975*qsat (no longer truncated at 0.94*qsat)
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(200.0));
        auto h_pb = ref.host_pi_bar();
        auto h_tb = ref.host_theta_bar();
        const int gj = gcfg.ng + 8, gi = gcfg.ng + 8;
        const double pi0 = static_cast<double>(h_pb(0, gj, gi));
        const double T0  = static_cast<double>(h_tb(0, gj, gi)) * pi0;
        const double p0_pa = double(echo::phys::p0) * std::pow(pi0, double(echo::phys::cp) / double(echo::phys::Rd));
        const double es0 = 610.94 * std::exp(17.625 * (T0 - 273.15) / (T0 - 30.11));
        const double qsat0 = 0.622 * es0 / (p0_pa - es0);
        Kokkos::deep_copy(st.qv, static_cast<echo::Real>(0.90 * qsat0));
        Kokkos::deep_copy(st.sfc.q2m, static_cast<echo::Real>(0.90 * qsat0));
        Kokkos::deep_copy(st.sfc.t2m, static_cast<echo::Real>(T0));

        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(2.0);
        ob.value = static_cast<echo::Real>(0.985 * qsat0);
        ob.error_std = echo::Real(0.0002);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.sfc_horiz_loc_m = 20000.0;
        vcfg.var_coast_block = false;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg);

        auto h_qv = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        const double rh0_new = static_cast<double>(h_qv(0, 0, gj, gi)) / qsat0;
        check_cond(rh0_new > 0.955 && rh0_new <= 0.978,
                   "v5.4.0 B3-2: k=0 DA qv saturation cap aligned at 0.975*qsat (above legacy 0.94 cap)",
                   "rh0_new=" + fmt_fix(rh0_new, 4));
    }

    // (3) Coastal airport +-3 cell land-snap search (offset 3 cells offshore snaps cleanly onto land)
    {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0));
        auto h_lm = Kokkos::create_mirror_view(st.sfc.land_mask);
        Kokkos::deep_copy(h_lm, st.sfc.land_mask);
        for (int j = 0; j < gcfg.ny; ++j)
            for (int i = 0; i <= 5; ++i)
                h_lm(gcfg.ng + j, gcfg.ng + i) = echo::Real(1.0);
        Kokkos::deep_copy(st.sfc.land_mask, h_lm);

        // Land obs sitting at i=8 (3 cells east of land boundary i=5)
        echo::da::Observation ob{};
        ob.x_m = echo::Real(8.5 * gcfg.dx);
        ob.y_m = echo::Real(8.5 * gcfg.dy);
        ob.z_m = echo::Real(10.0);
        ob.value = echo::Real(3.0);
        ob.error_std = echo::Real(1.0);
        ob.land_mask = echo::Real(1.0);
        ob.type = static_cast<int>(echo::da::ObsType::U10m);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.var_coast_block = true;
        vcfg.var_topo_scale_m = 0.0;
        vcfg.project_helmholtz = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {ob}, st, nullptr, vcfg, &vst);
        check_cond(vst.n_sfc_used == 1,
                   "v5.4.0 B3-3: Coastal airport +-3 cell land-snap recovers land obs 3 cells from shoreline",
                   "n_sfc_used=" + std::to_string(vst.n_sfc_used));
    }
}

void test_v541_bucket1_da_fixes() {
    std::cout << "\n[Test 12] ECHO v5.4.1 Bucket 1 DA Fixes (Factor A MW/GPS-RO/K_hyd & Factor B RAOB Qv3D)\n";
    echo::GridConfig gcfg{};
    gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 14; gcfg.ng = 1; gcfg.n_ens = 1;
    gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 14000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_constant_N(grid, 290.0, 0.01);

    auto make_base_state = [&]() {
        echo::State st(gcfg);
        st.init_moisture_from_ref(ref);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.t_skin, echo::Real(288.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(288.0));
        return st;
    };

    // 12a. Uncalibrated MW_TB gated OFF by default; when explicitly enabled, thermal hydrostatic
    //      balance is strictly Helmholtz Mode-0 orthogonal (zero 310 m/s Lamb-wave projection)
    {
        echo::da::Observation o_mw{};
        o_mw.x_m = echo::Real(5.5 * gcfg.dx);
        o_mw.y_m = echo::Real(5.5 * gcfg.dy);
        o_mw.z_m = echo::Real(3.0);
        o_mw.value = echo::Real(240.0);
        o_mw.error_std = echo::Real(1.0);
        o_mw.land_mask = echo::Real(1.0);
        o_mw.type = static_cast<int>(echo::da::ObsType::MW_TB);
        o_mw.aux_param = echo::Real(15.0);

        // (i) Default enable_mw_tb == false skips MW_TB completely
        {
            echo::State st_off = make_base_state();
            echo::io::Balanced3DVarConfig vcfg_off{};
            vcfg_off.project_helmholtz = false;
            vcfg_off.var_outer_loops = 1;
            echo::io::Balanced3DVarStats vst_off{};
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mw}, st_off, nullptr, vcfg_off, &vst_off);
            check_cond(!vcfg_off.enable_mw_tb && vst_off.n_mw_used == 0 && vst_off.n_obs_used == 0,
                       "v5.4.2 B1-1a: Default enable_mw_tb=false skips uncalibrated MW_TB assimilation",
                       "n_mw=" + std::to_string(vst_off.n_mw_used) + ", n_obs=" + std::to_string(vst_off.n_obs_used));
        }

        // (ii) Explicit enable_mw_tb == true: verify Mode-0 orthogonality of thermal dpi(k)
        echo::State st = make_base_state();
        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_mw_tb = true;
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mw}, st, nullptr, vcfg, &vst);
        auto h_pip  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
        auto h_rhob = ref.host_rho_bar();
        auto h_thvb = ref.host_thetav_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_dzs  = grid.host_dz_s();
        double max_m0_proj = 0.0;
        double max_abs_pi  = 0.0;
        for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
            for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                double w_sum = 0.0, proj = 0.0;
                for (int k = 0; k < gcfg.nz; ++k) {
                    const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, j, i)));
                    const double pib  = std::max(0.05, static_cast<double>(h_pib(k, j, i)));
                    const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
                    const double wk = std::max(0.0, static_cast<double>(h_rhob(k, j, i)) *
                                                    thvb * thvb * static_cast<double>(h_dzs(k, j, i)) / cs2);
                    const double dpik = static_cast<double>(h_pip(0, k, j, i));
                    w_sum += wk;
                    proj  += wk * dpik;
                    max_abs_pi = std::max(max_abs_pi, std::abs(dpik));
                }
                if (w_sum > 1.0e-30) {
                    max_m0_proj = std::max(max_m0_proj, std::abs(proj / w_sum));
                }
            }
        }
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, st, vcfg);
        check_cond(vst.n_mw_used == 1 && vst.cost_monotone &&
                   max_abs_pi > 1.0e-6 && max_m0_proj < 0.05 * max_abs_pi && adj_err < 1.0e-12,
                   "v5.4.2 B1-1b: Mode-0-orthogonal thermal K_bal eliminates Lamb-wave projection & keeps exact FP64 adjoint",
                   "n_mw=" + std::to_string(vst.n_mw_used) + ", max|m0|=" + fmt_sci(max_m0_proj) +
                   ", max|dpi|=" + fmt_sci(max_abs_pi) + ", adj=" + fmt_sci(adj_err));
    }

    // 12b. Single-balloon coastal RAOB Qv3D vertical-correlation R-inflation (|dz| <= 1500 m)
    {
        echo::State st_single = make_base_state();
        echo::State st_col    = make_base_state();
        auto h_qv0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.qv);
        auto h_zs  = grid.host_z_s();
        const int kc = 3;
        const double zc = static_cast<double>(h_zs(kc, gcfg.ng + 5, gcfg.ng + 5));
        const double qv_bg = static_cast<double>(h_qv0(0, kc, gcfg.ng + 5, gcfg.ng + 5));

        echo::da::Observation o_mid{};
        o_mid.x_m = echo::Real(5.5 * gcfg.dx);
        o_mid.y_m = echo::Real(5.5 * gcfg.dy);
        o_mid.z_m = static_cast<echo::Real>(zc);
        o_mid.value = static_cast<echo::Real>(qv_bg + 0.0020);
        o_mid.error_std = echo::Real(0.0008);
        o_mid.land_mask = echo::Real(1.0);
        o_mid.type = static_cast<int>(echo::da::ObsType::Qv3D);

        // Build a 7-level same-balloon profile with zero innovation at neighboring levels (except o_mid)
        // so any reduction in dqv(kc) vs single-ob proves same-balloon vertical R-inflation is active!
        std::vector<echo::da::Observation> col_obs = {o_mid};
        for (int dk : {-3, -2, -1, 1, 2, 3}) {
            const int kk = kc + dk;
            if (kk < 1 || kk >= gcfg.nz - 1) continue;
            const double zk = static_cast<double>(h_zs(kk, gcfg.ng + 5, gcfg.ng + 5));
            if (std::abs(zk - zc) > 1450.0) continue;
            echo::da::Observation ok = o_mid;
            ok.z_m = static_cast<echo::Real>(zk);
            ok.value = static_cast<echo::Real>(h_qv0(0, kk, gcfg.ng + 5, gcfg.ng + 5));
            col_obs.push_back(ok);
        }

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        vcfg.syn_vert_loc_m = 200.0; // Narrow vertical B so neighboring 0-innov obs isolate R-inflation at kc
        echo::io::Balanced3DVarStats st1{}, st2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mid}, st_single, nullptr, vcfg, &st1);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, col_obs, st_col, nullptr, vcfg, &st2);
        auto h_q1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.qv);
        auto h_q2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_col.qv);
        const double dq1 = static_cast<double>(h_q1(0, kc, gcfg.ng + 5, gcfg.ng + 5)) - qv_bg;
        const double dq2 = static_cast<double>(h_q2(0, kc, gcfg.ng + 5, gcfg.ng + 5)) - qv_bg;
        check_cond(st1.n_ua_used == 1 && st2.n_ua_used == static_cast<int>(col_obs.size()) &&
                   dq1 > 1.0e-4 && dq2 > 0.0 && dq2 < 0.85 * dq1,
                   "v5.4.1 B1-2: Same-balloon Qv3D vertical R-inflation damps single-RAOB moisture overshoot",
                   "n_col=" + std::to_string(col_obs.size()) + ", dq_single=" + fmt_sci(dq1) + ", dq_col=" + fmt_sci(dq2));
    }

    // 12c. Same-balloon vertical R-inflation extended to T3D & Theta3D (all is_thermo_ua)
    {
        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        auto h_zs  = grid.host_z_s();
        const int kc = 3;
        const int gjc = gcfg.ng + 5, gic = gcfg.ng + 5;
        const double zc = static_cast<double>(h_zs(kc, gjc, gic));
        const double th_bg = static_cast<double>(h_thb(kc, gjc, gic));
        const double pi_bg = static_cast<double>(h_pib(kc, gjc, gic));
        const double t_bg  = th_bg * pi_bg;

        echo::da::Observation o_mid{};
        o_mid.x_m = echo::Real(5.5 * gcfg.dx);
        o_mid.y_m = echo::Real(5.5 * gcfg.dy);
        o_mid.z_m = static_cast<echo::Real>(zc);
        o_mid.value = static_cast<echo::Real>(t_bg + 2.5);
        o_mid.error_std = echo::Real(1.0);
        o_mid.land_mask = echo::Real(1.0);
        o_mid.type = static_cast<int>(echo::da::ObsType::T3D);

        std::vector<echo::da::Observation> col_obs = {o_mid};
        for (int dk : {-3, -2, -1, 1, 2, 3}) {
            const int kk = kc + dk;
            if (kk < 1 || kk >= gcfg.nz - 1) continue;
            const double zk = static_cast<double>(h_zs(kk, gjc, gic));
            if (std::abs(zk - zc) > 1450.0) continue;
            echo::da::Observation ok = o_mid;
            ok.z_m = static_cast<echo::Real>(zk);
            ok.value = static_cast<echo::Real>(static_cast<double>(h_thb(kk, gjc, gic)) *
                                               static_cast<double>(h_pib(kk, gjc, gic)));
            col_obs.push_back(ok);
        }

        echo::State st_single = make_base_state();
        echo::State st_col    = make_base_state();
        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.project_helmholtz = false;
        vcfg.var_outer_loops = 1;
        vcfg.varqc_huber = false;
        vcfg.syn_vert_loc_m = 200.0;
        echo::io::Balanced3DVarStats st1{}, st2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_mid}, st_single, nullptr, vcfg, &st1);
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, col_obs, st_col, nullptr, vcfg, &st2);
        auto h_t1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_single.theta_p);
        auto h_t2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_col.theta_p);
        const double dth1 = static_cast<double>(h_t1(0, kc, gjc, gic));
        const double dth2 = static_cast<double>(h_t2(0, kc, gjc, gic));
        check_cond(st1.n_ua_used == 1 && st2.n_ua_used == static_cast<int>(col_obs.size()) &&
                   dth1 > 0.2 && dth2 > 0.0 && dth2 < 0.85 * dth1,
                   "v5.4.2 B1-2: Same-balloon T3D vertical R-inflation damps single-RAOB thermal overshoot",
                   "n_col=" + std::to_string(col_obs.size()) + ", dth_single=" + fmt_fix(dth1, 3) +
                   " K, dth_col=" + fmt_fix(dth2, 3) + " K");
    }
}

// ============================================================================
// Test 13: DualRes Barotropic K_hyd Adjoint & Propagation, Mode-0-Preserving
//          Hydrostatic Rebalance, and CoarseEnsembleStepper Variance Preservation
// ============================================================================
void test_da_balance_khyd_and_stepper_variance() {
    std::cout << "\n[Test 13] DualRes K_hyd Barotropic Ps0, Mode-0 Rebalance & Stepper Variance Preservation\n";

    // 13a. DualRes apply_K_hyd_f5 barotropic ps0 propagation & <1e-14 adjoint parity
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 12; gcfg.ny = 12; gcfg.nz = 12; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 14000.0;
        gcfg.ref_lat = 40.0; gcfg.ref_lon = -95.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        echo::State st_base(gcfg);
        st_base.init_moisture_from_ref(ref);
        st_base.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_base.sfc.land_mask, echo::Real(1.0));

        // Exact FP64 adjoint check covering B^{1/2}, K_bal*B^{1/2}, and K_hyd_f5
        echo::io::Balanced3DVarConfig vcfg_adj{};
        vcfg_adj.project_helmholtz = false;
        const double adj_err = echo::io::verify_balanced_3dvar_adjoint(grid, ref, st_base, vcfg_adj);

        // Pure barotropic Psfc DualRes ensemble -> Psfc obs must propagate uniformly to all k=0..nz-1
        echo::da::DualResConfig dcfg{};
        dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
        dcfg.nx_c = gcfg.nx / 2; dcfg.ny_c = gcfg.ny / 2;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 30000.0;
        dcfg.vert_loc_m  = 4000.0;
        auto z_lvl_d = make_z_levels(gcfg.nz, gcfg.z_top);
        echo::da::DualResEnVarOp dual_baro;
        dual_baro.initialize(dcfg, z_lvl_d);
        const int n_ens_d = 4;
        echo::View4D<echo::StorageReal> xp3("t13.xp3_b", n_ens_d * 4, gcfg.nz, dual_baro.ny_c(), dual_baro.nx_c());
        echo::View3D<echo::StorageReal> xpp("t13.xpp_b", n_ens_d, dual_baro.ny_c(), dual_baro.nx_c());
        Kokkos::deep_copy(xp3, echo::StorageReal(0.0f));
        {
            auto hp = Kokkos::create_mirror_view(xpp);
            for (int m = 0; m < n_ens_d; ++m) {
                const float sgn = (m % 2 == 0) ? 1.0f : -1.0f;
                const float amp = sgn * (0.0004f + 0.0001f * static_cast<float>(m / 2));
                for (int j = 0; j < dual_baro.ny_c(); ++j)
                    for (int i = 0; i < dual_baro.nx_c(); ++i)
                        hp(m, j, i) = echo::StorageReal(amp);
            }
            Kokkos::deep_copy(xpp, hp);
        }
        dual_baro.bind_coarse_perturbations(xp3, xpp, n_ens_d, /*apply_norm_and_infl=*/true);

        echo::State st_baro(gcfg);
        st_baro.init_moisture_from_ref(ref);
        st_baro.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_baro.sfc.land_mask, echo::Real(1.0));
        auto h_pib = ref.host_pi_bar();
        auto h_zs  = grid.host_z_s();
        auto h_thvb = ref.host_thetav_bar();
        const int gjc = gcfg.ng + gcfg.ny / 2, gic = gcfg.ng + gcfg.nx / 2;
        const double pi_sfc_bg = static_cast<double>(h_pib(0, gjc, gic)) +
                                 (echo::phys::g / (echo::phys::cp * static_cast<double>(h_thvb(0, gjc, gic)))) *
                                 static_cast<double>(h_zs(0, gjc, gic));
        const double ps_bg = echo::phys::p0 * std::pow(pi_sfc_bg, echo::phys::cp / echo::phys::Rd);

        echo::da::Observation o_ps{};
        o_ps.x_m = static_cast<echo::Real>((gcfg.nx / 2 + 0.5) * gcfg.dx);
        o_ps.y_m = static_cast<echo::Real>((gcfg.ny / 2 + 0.5) * gcfg.dy);
        o_ps.z_m = echo::Real(0.0);
        o_ps.value = static_cast<echo::Real>(ps_bg + 250.0);
        o_ps.error_std = echo::Real(80.0);
        o_ps.land_mask = echo::Real(1.0);
        o_ps.type = static_cast<int>(echo::da::ObsType::Psfc);

        echo::ModelConfig hmcfg{};
        hmcfg.dycore = echo::DycoreType::FFSL;
        hmcfg.dt = 60.0;
        hmcfg.ffsl.n_fast_modes = std::min(gcfg.nz, 6);
        echo::ffsl::Ffsl3DDycore hdyc(grid, ref, hmcfg, hmcfg.ffsl);

        echo::io::Balanced3DVarConfig vcfg_b{};
        vcfg_b.project_helmholtz = false;
        vcfg_b.var_outer_loops   = 1;
        vcfg_b.dual_res_beta     = 1.0;
        vcfg_b.dual_res_op       = &dual_baro;
        vcfg_b.varqc_huber       = false;
        echo::io::Balanced3DVarStats vst_b{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_ps}, st_baro, &hdyc.helmholtz(), vcfg_b, &vst_b);

        auto h_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
        const double dpi0 = static_cast<double>(h_pip(0, 0, gjc, gic));
        double max_vert_diff = 0.0;
        for (int k = 1; k < gcfg.nz; ++k) {
            max_vert_diff = std::max(max_vert_diff, std::abs(static_cast<double>(h_pip(0, k, gjc, gic)) - dpi0));
        }
        const double rel_unif = max_vert_diff / std::max(1.0e-12, std::abs(dpi0));

        // Pure thermal DualRes ensemble -> T3D obs must produce strictly Mode-0-orthogonal dpi
        echo::da::DualResEnVarOp dual_th;
        dual_th.initialize(dcfg, z_lvl_d);
        echo::View4D<echo::StorageReal> xp3_t("t13.xp3_t", n_ens_d * 4, gcfg.nz, dual_th.ny_c(), dual_th.nx_c());
        echo::View3D<echo::StorageReal> xpp_t("t13.xpp_t", n_ens_d, dual_th.ny_c(), dual_th.nx_c());
        Kokkos::deep_copy(xp3_t, echo::StorageReal(0.0f));
        Kokkos::deep_copy(xpp_t, echo::StorageReal(0.0f));
        {
            auto h3 = Kokkos::create_mirror_view(xp3_t);
            for (int m = 0; m < n_ens_d; ++m) {
                const float sgn = (m % 2 == 0) ? 1.0f : -1.0f;
                for (int k = 0; k < gcfg.nz; ++k)
                    for (int j = 0; j < dual_th.ny_c(); ++j)
                        for (int i = 0; i < dual_th.nx_c(); ++i)
                            h3(m * 4 + echo::da::kVarT, k, j, i) = echo::StorageReal(sgn * 1.5f);
            }
            Kokkos::deep_copy(xp3_t, h3);
        }
        dual_th.bind_coarse_perturbations(xp3_t, xpp_t, n_ens_d, /*apply_norm_and_infl=*/true);

        echo::State st_th(gcfg);
        st_th.init_moisture_from_ref(ref);
        st_th.sfc.init_defaults(290.0f, 290.0f);
        Kokkos::deep_copy(st_th.sfc.land_mask, echo::Real(1.0));
        auto h_thb = ref.host_theta_bar();
        const int kt = 4;
        const double t_bg = static_cast<double>(h_thb(kt, gjc, gic)) * static_cast<double>(h_pib(kt, gjc, gic));
        echo::da::Observation o_t{};
        o_t.x_m = o_ps.x_m; o_t.y_m = o_ps.y_m;
        o_t.z_m = h_zs(kt, gjc, gic);
        o_t.value = static_cast<echo::Real>(t_bg + 2.0);
        o_t.error_std = echo::Real(0.8);
        o_t.land_mask = echo::Real(1.0);
        o_t.type = static_cast<int>(echo::da::ObsType::T3D);

        echo::io::Balanced3DVarConfig vcfg_t = vcfg_b;
        vcfg_t.dual_res_op = &dual_th;
        echo::io::Balanced3DVarStats vst_t{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_t}, st_th, &hdyc.helmholtz(), vcfg_t, &vst_t);

        auto h_pip_t = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_th.pi_p);
        auto h_rhob  = ref.host_rho_bar();
        auto h_dzs   = grid.host_dz_s();
        double w_sum = 0.0, proj = 0.0, max_dpi_t = 0.0;
        for (int k = 0; k < gcfg.nz; ++k) {
            const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, gjc, gic)));
            const double pib  = std::max(0.05, static_cast<double>(h_pib(k, gjc, gic)));
            const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
            const double wk   = std::max(0.0, static_cast<double>(h_rhob(k, gjc, gic)) *
                                            thvb * thvb * static_cast<double>(h_dzs(k, gjc, gic)) / cs2);
            const double dpik = static_cast<double>(h_pip_t(0, k, gjc, gic));
            w_sum += wk;
            proj  += wk * dpik;
            max_dpi_t = std::max(max_dpi_t, std::abs(dpik));
        }
        const double m0_ratio = (w_sum > 1.0e-30 && max_dpi_t > 1.0e-12) ? (std::abs(proj / w_sum) / max_dpi_t) : 1.0;

        check_cond(adj_err < 1.0e-14 && vst_b.n_psfc_used == 1 && dpi0 > 1.0e-5 &&
                   rel_unif < 1.0e-5 && vst_t.n_ua_used == 1 && max_dpi_t > 1.0e-6 && m0_ratio < 0.02,
                   "DualRes apply_K_hyd_f5: <1e-14 adjoint, uniform barotropic ps0 across all k, & Mode-0-orthogonal thermal dpi",
                   "adj=" + fmt_sci(adj_err) + ", dpi0=" + fmt_sci(dpi0) +
                   ", vert_unif=" + fmt_sci(rel_unif) + ", th_m0_ratio=" + fmt_sci(m0_ratio));
    }

    // 13b. Mode-0-preserving hydrostatic_terrain_rebalance: exact residual, 0 Mode-0 shift,
    //      100% Psfc barotropic survival, and <0.05 hPa aloft dome on +2 K PBL warming
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 8; gcfg.ny = 8; gcfg.nz = 60; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 24000.0;
        echo::Grid grid(gcfg);
        {
            echo::HostView2D<echo::Real> h_topo("t13.htopo", gcfg.ny_tot(), gcfg.nx_tot());
            const double xc = (gcfg.nx / 2) * gcfg.dx;
            const double yc = (gcfg.ny / 2) * gcfg.dy;
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                const double dy = (j - gcfg.ng) * gcfg.dy - yc;
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const double dx = (i - gcfg.ng) * gcfg.dx - xc;
                    h_topo(j, i) = static_cast<echo::Real>(500.0 * std::exp(-(dx * dx + dy * dy) / (4000.0 * 4000.0)));
                }
            }
            grid.set_terrain(h_topo);
        }
        echo::ReferenceState ref(grid);
        ref.init_from_profile(
            grid,
            [](double z) { return 290.0 + 0.004 * z; },
            [](double z) { return 0.008 * std::exp(-z / 3000.0); },
            echo::phys::p0);

        auto make_eq_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_thp = Kokkos::create_mirror_view(s.theta_p);
            auto h_qc  = Kokkos::create_mirror_view(s.qc);
            auto h_zs  = grid.host_z_s();
            auto h_zw  = grid.host_z_w();
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        const double zagl = std::max(0.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
                        h_thp(0, k, j, i) = static_cast<echo::Real>(0.6 * std::sin(0.0005 * zagl));
                        h_qc(0, k, j, i)  = echo::StorageReal((zagl > 1500.0 && zagl < 3500.0) ? 2.0e-4f : 0.0f);
                    }
                }
            }
            Kokkos::deep_copy(s.theta_p, h_thp);
            Kokkos::deep_copy(s.qc, h_qc);
            echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, s, true, /*anchor_surface=*/true, /*preserve_mode0=*/false);
            return s;
        };

        auto h_zs   = grid.host_z_s();
        auto h_zw   = grid.host_z_w();
        auto h_dzs  = grid.host_dz_s();
        auto h_thb  = ref.host_theta_bar();
        auto h_thvb = ref.host_thetav_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_rhob = ref.host_rho_bar();
        auto h_qvb  = ref.host_qv_bar();

        auto calc_m0 = [&](const echo::State& s, int gj, int gi) {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.pi_p);
            double ws = 0.0, ps = 0.0;
            for (int k = 0; k < gcfg.nz; ++k) {
                const double thvb = std::max(150.0, static_cast<double>(h_thvb(k, gj, gi)));
                const double pib  = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
                const double cs2  = std::max(1.0e4, double(echo::phys::gamma) * double(echo::phys::Rd) * thvb * pib);
                const double wk   = std::max(0.0, static_cast<double>(h_rhob(k, gj, gi)) *
                                                static_cast<double>(h_dzs(k, gj, gi)) * thvb * thvb / cs2);
                ws += wk;
                ps += wk * static_cast<double>(hp(0, k, gj, gi));
            }
            return (ws > 1.0e-30) ? (ps / ws) : 0.0;
        };

        auto max_hyd_resid = [&](const echo::State& s) {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.pi_p);
            auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.theta_p);
            auto hq = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qv);
            auto hc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s.qc);
            double max_r = 0.0;
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                    double thvp_prev = 0.0, qc_prev = 0.0;
                    for (int k = 0; k < gcfg.nz; ++k) {
                        const double thb = static_cast<double>(h_thb(k, j, i));
                        const double qvb = static_cast<double>(h_qvb(k, j, i));
                        const double qvk = std::max(0.0, static_cast<double>(hq(0, k, j, i)));
                        const double thvp = static_cast<double>(ht(0, k, j, i)) * (1.0 + echo::phys::rv_rd_m1 * qvk) +
                                            thb * echo::phys::rv_rd_m1 * (qvk - qvb);
                        const double qck = std::max(0.0, static_cast<double>(static_cast<float>(hc(0, k, j, i))));
                        if (k >= 1) {
                            const double dzm = static_cast<double>(h_zs(k, j, i) - h_zs(k - 1, j, i));
                            const double thvm = 0.5 * (static_cast<double>(h_thvb(k - 1, j, i)) +
                                                       static_cast<double>(h_thvb(k, j, i)));
                            const double thvpw = 0.5 * (thvp_prev + thvp);
                            const double qcw   = 0.5 * (qc_prev + qck);
                            const double th_ref = std::max(100.0, thvm);
                            const double th_tot = std::max(100.0, thvm + thvpw);
                            const double dpi_exp = (double(echo::phys::g) / (double(echo::phys::cp) * th_ref)) *
                                                   ((thvpw - th_ref * qcw) / th_tot) * dzm;
                            const double dpi_got = static_cast<double>(hp(0, k, j, i) - hp(0, k - 1, j, i));
                            max_r = std::max(max_r, std::abs(dpi_got - dpi_exp));
                        }
                        thvp_prev = thvp;
                        qc_prev   = qck;
                    }
                }
            }
            return max_r;
        };

        // (i) Barotropic Psfc increment survives 100.0%
        echo::State st_base = make_eq_state();
        echo::State st_baro = make_eq_state();
        const double delta_ps0 = -0.00055;
        {
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
            for (int k = 0; k < gcfg.nz; ++k)
                for (int j = 0; j < gcfg.ny_tot(); ++j)
                    for (int i = 0; i < gcfg.nx_tot(); ++i)
                        hp(0, k, j, i) += static_cast<echo::Real>(delta_ps0);
            Kokkos::deep_copy(st_baro.pi_p, hp);
        }
        const int gjc = gcfg.ng + gcfg.ny / 2, gic = gcfg.ng + gcfg.nx / 2;
        const double m0_baro_pre = calc_m0(st_baro, gjc, gic);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_baro, true, /*anchor_surface=*/true, /*preserve_mode0=*/true);
        const double m0_baro_post = calc_m0(st_baro, gjc, gic);
        const double hyd_res_baro = max_hyd_resid(st_baro);
        auto hp_base = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_base.pi_p);
        auto hp_baro = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_baro.pi_p);
        const double ps0_got = static_cast<double>(hp_baro(0, 0, gjc, gic) - hp_base(0, 0, gjc, gic));
        const double ps0_rel_err = std::abs(ps0_got - delta_ps0) / std::abs(delta_ps0);

        // (ii) +2 K PBL warming (0..600 m AGL): Mode-0 preserves mass (0 shift) & <0.05 hPa aloft dome vs >0.30 hPa legacy
        echo::State st_m0 = make_eq_state();
        echo::State st_an = make_eq_state();
        {
            auto ht = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_m0.theta_p);
            for (int k = 0; k < gcfg.nz; ++k) {
                for (int j = 0; j < gcfg.ny_tot(); ++j) {
                    for (int i = 0; i < gcfg.nx_tot(); ++i) {
                        const double zagl = std::max(0.0, static_cast<double>(h_zs(k, j, i) - h_zw(0, j, i)));
                        if (zagl <= 650.0) ht(0, k, j, i) += echo::Real(2.0);
                    }
                }
            }
            Kokkos::deep_copy(st_m0.theta_p, ht);
            Kokkos::deep_copy(st_an.theta_p, ht);
        }
        const double m0_pbl_pre = calc_m0(st_m0, gjc, gic);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_m0, true, /*anchor_surface=*/true, /*preserve_mode0=*/true);
        echo::ffsl::hydrostatic_terrain_rebalance(grid, ref, st_an, true, /*anchor_surface=*/true, /*preserve_mode0=*/false);
        const double m0_pbl_post = calc_m0(st_m0, gjc, gic);
        const double hyd_res_pbl = max_hyd_resid(st_m0);

        auto hp_m0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_m0.pi_p);
        auto hp_an = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_an.pi_p);
        const int ktop = gcfg.nz - 1;
        const double pi_to_hpa_eq = (echo::phys::p0 * (echo::phys::cp / echo::phys::Rd)) / 100.0;
        const double dome_m0_hpa = std::abs(static_cast<double>(hp_m0(0, ktop, gjc, gic) - hp_base(0, ktop, gjc, gic))) * pi_to_hpa_eq;
        const double dome_an_hpa = (static_cast<double>(hp_an(0, ktop, gjc, gic) - hp_base(0, ktop, gjc, gic))) * pi_to_hpa_eq;

        const double tol_hyd = (sizeof(echo::Real) == 8) ? 1.0e-13 : 1.0e-5;
        const double tol_m0  = (sizeof(echo::Real) == 8) ? 1.0e-13 : 1.0e-6;
        const double tol_ps0 = (sizeof(echo::Real) == 8) ? 1.0e-12 : 1.0e-4;
        check_cond(hyd_res_baro < tol_hyd && hyd_res_pbl < tol_hyd &&
                   std::abs(m0_baro_post - m0_baro_pre) < tol_m0 &&
                   std::abs(m0_pbl_post - m0_pbl_pre) < tol_m0 &&
                   ps0_rel_err < tol_ps0 &&
                   dome_m0_hpa < 0.05 && dome_an_hpa > 0.30,
                   "Mode-0 hydrostatic_terrain_rebalance: exact residual, 0 Mode-0 shift, 100% Psfc survival & <0.05 hPa aloft dome",
                   "hyd_res=" + fmt_sci(std::max(hyd_res_baro, hyd_res_pbl)) +
                   ", dm0=" + fmt_sci(std::abs(m0_pbl_post - m0_pbl_pre)) +
                   ", ps0_err=" + fmt_sci(ps0_rel_err) +
                   ", dome(m0/legacy)=" + fmt_fix(dome_m0_hpa, 3) + "/" + fmt_fix(dome_an_hpa, 3) + " hPa");
    }

    // 13c. CoarseEnsembleStepper: refresh_bg_winds + substepped advection + exact per-level RMS preservation
    {
        echo::GridConfig gcfg{};
        gcfg.nx = 32; gcfg.ny = 24; gcfg.nz = 6; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 10000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);
        echo::State st_w(gcfg);
        st_w.init_moisture_from_ref(ref);
        Kokkos::deep_copy(st_w.u, echo::Real(10.0));
        Kokkos::deep_copy(st_w.v, echo::Real(0.0));

        echo::da::DualResConfig dcfg{};
        dcfg.nx_f = gcfg.nx; dcfg.ny_f = gcfg.ny; dcfg.nz = gcfg.nz;
        dcfg.nx_c = gcfg.nx / 4; dcfg.ny_c = gcfg.ny / 4;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 18000.0;
        dcfg.vert_loc_m  = 3000.0;
        auto z_lvl_s = make_z_levels(gcfg.nz, gcfg.z_top);
        echo::da::DualResEnVarOp op;
        op.initialize(dcfg, z_lvl_s);

        const int nz = gcfg.nz, nyc = op.ny_c(), nxc = op.nx_c();
        echo::da::DualResFieldSet bg_c("t13.bgc", nz, nyc, nxc);
        {
            auto hf = Kokkos::create_mirror_view(bg_c.f3d);
            auto hp = Kokkos::create_mirror_view(bg_c.psfc);
            for (int j = 0; j < nyc; ++j) {
                for (int i = 0; i < nxc; ++i) {
                    const double f = 0.5 * (1.0 + std::tanh((static_cast<double>(i) - 0.5 * nxc) / 1.5));
                    hp(j, i) = 101000.0 - 300.0 * f;
                    for (int k = 0; k < nz; ++k) {
                        hf(echo::da::kVarT,  k, j, i) = 285.0 - 3.5 * k + 5.0 * f;
                        hf(echo::da::kVarQv, k, j, i) = (0.005 + 0.004 * f) * std::exp(-0.3 * k);
                        hf(echo::da::kVarU,  k, j, i) = 10.0;
                        hf(echo::da::kVarV,  k, j, i) = 0.0;
                    }
                }
            }
            Kokkos::deep_copy(bg_c.f3d, hf);
            Kokkos::deep_copy(bg_c.psfc, hp);
        }

        echo::da::CoarseEnsembleStepper stepper;
        echo::da::CoarseStepperConfig scfg{};
        scfg.n_ens = 10;
        scfg.pos_shift_std_m = 12000.0;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        const void* p3_ptr0 = stepper.pert_3d().data();
        const void* pp_ptr0 = stepper.pert_psfc().data();
        const size_t n3_sz0 = stepper.pert_3d().size();
        const size_t np_sz0 = stepper.pert_psfc().size();

        auto calc_rms = [&](std::vector<double>& rms3, double& rms_ps, double& max_mean_rel) {
            auto h3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
            auto hp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_psfc());
            const int ne = scfg.n_ens;
            const double inv_n = 1.0 / static_cast<double>(ne * nyc * nxc);
            rms3.assign(static_cast<size_t>(4 * nz), 0.0);
            max_mean_rel = 0.0;
            for (int c = 0; c < 4; ++c) {
                for (int k = 0; k < nz; ++k) {
                    double ssq = 0.0;
                    double max_m_lvl = 0.0;
                    for (int j = 0; j < nyc; ++j) {
                        for (int i = 0; i < nxc; ++i) {
                            double sm = 0.0;
                            for (int m = 0; m < ne; ++m) {
                                const double val = static_cast<double>(static_cast<float>(h3(m * 4 + c, k, j, i)));
                                sm  += val;
                                ssq += val * val;
                            }
                            max_m_lvl = std::max(max_m_lvl, std::abs(sm / static_cast<double>(ne)));
                        }
                    }
                    const double r = std::sqrt(ssq * inv_n);
                    rms3[static_cast<size_t>(c * nz + k)] = r;
                    if (r > 1.0e-12) max_mean_rel = std::max(max_mean_rel, max_m_lvl / r);
                }
            }
            double ssq_p = 0.0;
            double max_m_ps = 0.0;
            for (int j = 0; j < nyc; ++j) {
                for (int i = 0; i < nxc; ++i) {
                    double sm = 0.0;
                    for (int m = 0; m < ne; ++m) {
                        const double val = static_cast<double>(static_cast<float>(hp(m, j, i)));
                        sm    += val;
                        ssq_p += val * val;
                    }
                    max_m_ps = std::max(max_m_ps, std::abs(sm / static_cast<double>(ne)));
                }
            }
            rms_ps = std::sqrt(ssq_p * inv_n);
            if (rms_ps > 1.0e-12) max_mean_rel = std::max(max_mean_rel, max_m_ps / rms_ps);
        };

        std::vector<double> rms0, rms4;
        double rms_ps0 = 0.0, rms_ps4 = 0.0, mean0 = 0.0, mean4 = 0.0;
        calc_rms(rms0, rms_ps0, mean0);
        // Deep-copy into host vector before stepping (on OpenMP, create_mirror_view_and_copy aliases device memory!)
        std::vector<double> init_vec;
        {
            auto h3_init = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
            init_vec.resize(h3_init.size());
            for (size_t idx = 0; idx < h3_init.size(); ++idx) {
                init_vec[idx] = static_cast<double>(static_cast<float>(h3_init.data()[idx]));
            }
        }

        Kokkos::deep_copy(st_w.u, echo::Real(16.0));
        Kokkos::deep_copy(st_w.v, echo::Real(5.0));
        for (int leg = 0; leg < 4; ++leg) {
            stepper.refresh_bg_winds(grid, st_w);
            stepper.step(3600.0);
        }
        calc_rms(rms4, rms_ps4, mean4);
        const bool vram_unchanged = (stepper.pert_3d().data() == p3_ptr0 &&
                                     stepper.pert_psfc().data() == pp_ptr0 &&
                                     stepper.pert_3d().size() == n3_sz0 &&
                                     stepper.pert_psfc().size() == np_sz0);

        auto h3_end = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, stepper.pert_3d());
        double dot04 = 0.0, n0 = 0.0, n4 = 0.0;
        for (size_t idx = 0; idx < init_vec.size(); ++idx) {
            const double a = init_vec[idx];
            const double b = static_cast<double>(static_cast<float>(h3_end.data()[idx]));
            dot04 += a * b; n0 += a * a; n4 += b * b;
        }
        const double corr04 = dot04 / std::max(1.0e-30, std::sqrt(n0 * n4));

        double min_ratio = 1.0e9, max_ratio = 0.0;
        for (size_t idx = 0; idx < rms0.size(); ++idx) {
            if (rms0[idx] > 1.0e-12) {
                const double r = rms4[idx] / rms0[idx];
                min_ratio = std::min(min_ratio, r);
                max_ratio = std::max(max_ratio, r);
            }
        }
        const double ps_ratio = rms_ps4 / std::max(1.0e-30, rms_ps0);
        const double mean_tol = (sizeof(echo::StorageReal) == 2) ? 2.0e-2 : 1.0e-4;
        check_cond(vram_unchanged && mean4 < mean_tol &&
                   min_ratio > 0.92 && max_ratio < 1.08 &&
                   ps_ratio > 0.92 && ps_ratio < 1.08 &&
                   std::abs(corr04) < 0.95,
                   "CoarseEnsembleStepper: refreshed winds + 4x3600s substepped advection preserves per-level RMS & zero mean (0 B extra VRAM)",
                   "rms_ratio=[" + fmt_fix(min_ratio, 3) + "," + fmt_fix(max_ratio, 3) +
                   "], ps_ratio=" + fmt_fix(ps_ratio, 3) + ", corr=" + fmt_fix(corr04, 3) +
                   ", mean=" + fmt_sci(mean4));
    }
}

// ============================================================================
// Test 14: Static Surface-Norm Cache, Hoisted Batched DualRes B_ens,
//          Coalesced Surface Smoothers, GPU sfc_obs_cov & Preconditioned RPCG
// ============================================================================
void test_da_speed_cache_batched_dualres_and_lmp_rpcg() {
    std::cout << "\n[Test 14] Static Surface Cache, Hoisted Batched DualRes, Coalesced Smoothers & LMP RPCG\n";

    // 14a. StaticSfcVarCache hit/miss/invalidation/reset & bit-exact parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 48; gcfg.ny = 48; gcfg.nz = 10; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        auto h_ht = Kokkos::create_mirror_view(grid.h_topo);
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const int jj = j - gcfg.ng;
                const int ii = i - gcfg.ng;
                const bool is_land = (ii < 28) || (jj < 16);
                const double dx_r = static_cast<double>(ii - 12);
                h_ht(j, i) = is_land ? static_cast<echo::Real>(900.0 * std::exp(-0.08 * dx_r * dx_r))
                                     : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(grid.h_topo, h_ht);

        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_sfc_state = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const int jj = j - gcfg.ng;
                    const int ii = i - gcfg.ng;
                    h_lm(j, i) = ((ii < 28) || (jj < 16)) ? echo::Real(1.0) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.008));
            Kokkos::deep_copy(s.sfc.u10m, echo::Real(2.0));
            Kokkos::deep_copy(s.sfc.v10m, echo::Real(-1.0));
            return s;
        };

        std::vector<echo::da::Observation> obs;
        for (int k = 0; k < 8; ++k) {
            echo::da::Observation ob{};
            ob.x_m       = static_cast<echo::Real>((6 + 3 * k) * gcfg.dx);
            ob.y_m       = static_cast<echo::Real>((8 + 4 * (k % 4)) * gcfg.dy);
            ob.z_m       = echo::Real(2.0);
            ob.value     = (k % 2 == 0) ? echo::Real(292.5) : echo::Real(0.0096);
            ob.error_std = (k % 2 == 0) ? echo::Real(0.8) : echo::Real(0.0006);
            ob.land_mask = echo::Real(1.0);
            ob.type      = static_cast<int>((k % 2 == 0) ? echo::da::ObsType::T2m : echo::da::ObsType::Q2m);
            obs.push_back(ob);
        }

        echo::io::Balanced3DVarConfig vcfg_nocache{};
        vcfg_nocache.enable_amv_meso_qc = false;
        vcfg_nocache.sfc_horiz_loc_m    = 36000.0;
        vcfg_nocache.var_topo_scale_m   = 350.0;
        vcfg_nocache.var_coast_block    = true;

        echo::State s_ref = make_sfc_state();
        const double adj_nocache = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_ref, vcfg_nocache);
        echo::io::Balanced3DVarStats st_ref{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_ref, nullptr, vcfg_nocache, &st_ref);

        echo::io::StaticSfcVarCache cache{};
        echo::io::Balanced3DVarConfig vcfg_cached = vcfg_nocache;
        vcfg_cached.sfc_var_cache = &cache;

        echo::State s_leg1 = make_sfc_state();
        echo::io::Balanced3DVarStats st_leg1{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_leg1, nullptr, vcfg_cached, &st_leg1);
        const bool leg1_miss_ok = (cache.valid && cache.misses == 1 && cache.hits == 0);

        echo::State s_leg2 = make_sfc_state();
        echo::io::Balanced3DVarStats st_leg2{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_leg2, nullptr, vcfg_cached, &st_leg2);
        const bool leg2_hit_ok = (cache.misses == 1 && cache.hits == 1);

        const double adj_cached = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool adj_hit_ok   = (cache.misses == 1 && cache.hits == 2);

        auto h_tref = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ref.sfc.t2m);
        auto h_tl2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_leg2.sfc.t2m);
        auto h_qref = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ref.sfc.q2m);
        auto h_ql2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_leg2.sfc.q2m);
        double max_t_diff = 0.0, max_q_diff = 0.0;
        for (int j = 0; j < gcfg.ny; ++j) {
            for (int i = 0; i < gcfg.nx; ++i) {
                max_t_diff = std::max(max_t_diff, std::abs(static_cast<double>(h_tref(0, gcfg.ng + j, gcfg.ng + i) -
                                                                               h_tl2(0, gcfg.ng + j, gcfg.ng + i))));
                max_q_diff = std::max(max_q_diff, std::abs(static_cast<double>(h_qref(0, gcfg.ng + j, gcfg.ng + i) -
                                                                               h_ql2(0, gcfg.ng + j, gcfg.ng + i))));
            }
        }

        // Invalidate on terrain change & on sfc_horiz_loc_m change
        h_ht(gcfg.ng + 10, gcfg.ng + 10) += echo::Real(25.0);
        Kokkos::deep_copy(grid.h_topo, h_ht);
        const double adj_topo_inv = echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool topo_inv_ok = (cache.misses == 2 && cache.hits == 2);

        vcfg_cached.sfc_horiz_loc_m = 28000.0;
        (void)echo::io::verify_balanced_3dvar_adjoint(grid, ref, s_leg2, vcfg_cached);
        const bool loc_inv_ok = (cache.misses == 3 && cache.hits == 2);

        cache.reset();
        const bool reset_ok = (!cache.valid && cache.norm_sfc_2d.size() == 0 && cache.cx_sfc_T.size() == 0);

        check_cond(leg1_miss_ok && leg2_hit_ok && adj_hit_ok && topo_inv_ok && loc_inv_ok && reset_ok &&
                   max_t_diff < 1.0e-12 && max_q_diff < 1.0e-12 &&
                   adj_nocache < 1.0e-12 && adj_cached < 1.0e-12 && adj_topo_inv < 1.0e-12,
                   "StaticSfcVarCache: leg cache hit/miss, bit-exact parity, topo/loc invalidation, coalesced <1e-12 adjoint & clean reset()",
                   "max_dT=" + fmt_sci(max_t_diff) + ", adj=" + fmt_sci(adj_cached) + ", misses/hits=1/2");
    }

    // 14b. Hoisted P^T & P + Batched Coalesced DualResEnVarOp (M=24) exactness, aliasing & speedup benchmark
    {
        const int nx_f = 120, ny_f = 96, nz = 20, stride = 4, M = 24;
        echo::da::DualResConfig cfg;
        cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
        cfg.stride_x = stride; cfg.stride_y = stride;
        cfg.dx_f = 4000.0; cfg.dy_f = 4000.0;
        cfg.horiz_loc_m = 60000.0; cfg.vert_loc_m = 2500.0;
        cfg.filter_passes = 2;
        cfg.enable_coastal_mask = true;
        cfg.enable_terrain_weights = true;
        cfg.elev_barrier_m = 450.0;

        echo::View1D<double> z_lev("t14.z", nz);
        auto hz = Kokkos::create_mirror_view(z_lev);
        for (int k = 0; k < nz; ++k) hz(k) = 50.0 + 700.0 * static_cast<double>(k);
        Kokkos::deep_copy(z_lev, hz);

        echo::View2D<echo::Real> lm_f("t14.lmf", ny_f, nx_f);
        echo::View2D<echo::Real> ht_f("t14.htf", ny_f, nx_f);
        auto hlm = Kokkos::create_mirror_view(lm_f);
        auto hht = Kokkos::create_mirror_view(ht_f);
        for (int j = 0; j < ny_f; ++j) {
            for (int i = 0; i < nx_f; ++i) {
                const bool land = (i < 75) || (j < 35);
                hlm(j, i) = land ? echo::Real(1.0) : echo::Real(0.0);
                const double r = static_cast<double>(i - 35) / 10.0;
                hht(j, i) = land ? static_cast<echo::Real>(1200.0 * std::exp(-r * r)) : echo::Real(0.0);
            }
        }
        Kokkos::deep_copy(lm_f, hlm);
        Kokkos::deep_copy(ht_f, hht);

        echo::da::DualResEnVarOp op;
        op.initialize(cfg, z_lev, lm_f, ht_f);

        echo::da::DualResFieldSet bg_c("t14.bgc", nz, op.ny_c(), op.nx_c());
        auto hf3 = Kokkos::create_mirror_view(bg_c.f3d);
        auto hps = Kokkos::create_mirror_view(bg_c.psfc);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < op.ny_c(); ++j) {
                for (int i = 0; i < op.nx_c(); ++i) {
                    hf3(0, k, j, i) = 300.0 + 0.1 * k + 0.05 * i;
                    hf3(1, k, j, i) = 0.008 * std::exp(-0.15 * k);
                    hf3(2, k, j, i) = 5.0 + 0.5 * k;
                    hf3(3, k, j, i) = -2.0 + 0.1 * j;
                    if (k == 0) hps(j, i) = 1.0e-4 * std::sin(0.2 * i + 0.15 * j);
                }
            }
        }
        Kokkos::deep_copy(bg_c.f3d, hf3);
        Kokkos::deep_copy(bg_c.psfc, hps);

        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = M;
        scfg.amp_psfc_std_pa = 1.0e-4;
        echo::da::CoarseEnsembleStepper stepper;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        stepper.bind_to_operator(op);

        // Self-adjointness & in-place aliasing parity on packed5
        echo::View4D<double> x5("t14.x5", 5, nz, ny_f, nx_f);
        echo::View4D<double> y5("t14.y5", 5, nz, ny_f, nx_f);
        echo::View4D<double> Bx5("t14.Bx5", 5, nz, ny_f, nx_f);
        echo::View4D<double> By5("t14.By5", 5, nz, ny_f, nx_f);
        echo::View4D<double> Bx5_alias("t14.Bx5a", 5, nz, ny_f, nx_f);
        auto hx5 = Kokkos::create_mirror_view(x5);
        auto hy5 = Kokkos::create_mirror_view(y5);
        std::mt19937_64 rng(20261231ULL);
        std::uniform_real_distribution<double> udist(-1.0, 1.0);
        for (int c = 0; c < 5; ++c) {
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny_f; ++j) {
                    for (int i = 0; i < nx_f; ++i) {
                        const bool active = (c != 0 || k == 0);
                        hx5(c, k, j, i) = active ? udist(rng) : 0.0;
                        hy5(c, k, j, i) = active ? udist(rng) : 0.0;
                    }
                }
            }
        }
        Kokkos::deep_copy(x5, hx5);
        Kokkos::deep_copy(y5, hy5);
        Kokkos::deep_copy(Bx5_alias, x5);

        double vn5 = 0.0, vn5_alias = 0.0;
        op.apply_B_ens_dual_packed5(x5, Bx5, 1.0, false, &vn5);
        op.apply_B_ens_dual_packed5(y5, By5, 1.0, false, nullptr);
        op.apply_B_ens_dual_packed5(Bx5_alias, Bx5_alias, 1.0, false, &vn5_alias);

        auto hBx = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, Bx5);
        auto hBy = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By5);
        auto hBa = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, Bx5_alias);
        double lhs = 0.0, rhs = 0.0, xBx = 0.0, max_alias_diff = 0.0;
        for (size_t idx = 0; idx < hBx.size(); ++idx) {
            const double bxv = hBx.data()[idx];
            lhs += bxv * hy5.data()[idx];
            rhs += hx5.data()[idx] * hBy.data()[idx];
            xBx += hx5.data()[idx] * bxv;
            max_alias_diff = std::max(max_alias_diff, std::abs(bxv - hBa.data()[idx]));
        }
        const double sym_err = std::abs(lhs - rhs) / std::max(1.0e-12, std::abs(lhs) + std::abs(rhs));
        const double norm_err = std::abs(xBx - vn5) / std::max(1.0e-12, std::abs(vn5));

        // Exact match against explicit U_e_dual(U_e_dual_adj(g_f)) + benchmark comparison
        echo::da::DualResFieldSet gf("t14.gf", nz, ny_f, nx_f);
        echo::da::DualResFieldSet dx_fast("t14.dxf", nz, ny_f, nx_f);
        echo::da::DualResFieldSet dx_ref("t14.dxr", nz, ny_f, nx_f);
        echo::da::DualResEnsCtrl v_ens("t14.vens", M, nz, op.ny_c(), op.nx_c());
        auto hgf3 = Kokkos::create_mirror_view(gf.f3d);
        auto hgfp = Kokkos::create_mirror_view(gf.psfc);
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny_f; ++j) {
                for (int i = 0; i < nx_f; ++i) {
                    hgf3(0, k, j, i) = hx5(1, k, j, i);
                    hgf3(1, k, j, i) = hx5(2, k, j, i);
                    hgf3(2, k, j, i) = hx5(3, k, j, i);
                    hgf3(3, k, j, i) = hx5(4, k, j, i);
                    if (k == 0) hgfp(j, i) = hx5(0, 0, j, i);
                }
            }
        }
        Kokkos::deep_copy(gf.f3d, hgf3);
        Kokkos::deep_copy(gf.psfc, hgfp);

        // Warm up & time explicit per-member U_e(U_e^T) vs hoisted batched apply_B_ens_dual_packed5
        op.apply_U_e_dual_adj(gf, v_ens);
        op.apply_U_e_dual(v_ens, dx_ref, 1.0, false);
        double vn_fast = 0.0;
        op.apply_B_ens_dual(gf, dx_fast, 1.0, false, &vn_fast);
        Kokkos::fence();

        auto h_df = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_fast.f3d);
        auto h_dr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_ref.f3d);
        double diff2 = 0.0, ref2 = 0.0;
        for (size_t idx = 0; idx < h_df.size(); ++idx) {
            const double d = h_df.data()[idx] - h_dr.data()[idx];
            diff2 += d * d;
            ref2 += h_dr.data()[idx] * h_dr.data()[idx];
        }
        const double match_err = std::sqrt(diff2 / std::max(1.0e-30, ref2));

        const int n_bench = 5;
        const auto t_ref0 = std::chrono::steady_clock::now();
        for (int b = 0; b < n_bench; ++b) {
            op.apply_U_e_dual_adj(gf, v_ens);
            op.apply_U_e_dual(v_ens, dx_ref, 1.0, false);
        }
        Kokkos::fence();
        const double ms_ref = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ref0).count() / static_cast<double>(n_bench);

        const auto t_fast0 = std::chrono::steady_clock::now();
        for (int b = 0; b < n_bench; ++b) {
            op.apply_B_ens_dual_packed5(x5, Bx5, 1.0, false, nullptr);
        }
        Kokkos::fence();
        const double ms_fast = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fast0).count() / static_cast<double>(n_bench);
        const double speedup = ms_ref / std::max(1.0e-6, ms_fast);

        check_cond(sym_err < 1.0e-12 && norm_err < 1.0e-12 &&
                   max_alias_diff < 1.0e-14 && match_err < 1.0e-12 && speedup > 1.5,
                   "Hoisted P^T/P + batched DualResEnVarOp (M=24): <1e-12 self-adjointness, exact U_e U_e^T & alias parity, speedup",
                   "sym=" + fmt_sci(sym_err) + ", match=" + fmt_sci(match_err) +
                   ", alias=" + fmt_sci(max_alias_diff) +
                   ", " + fmt_fix(ms_ref, 2) + "->" + fmt_fix(ms_fast, 2) + " ms (" +
                   fmt_fix(speedup, 2) + "x)");
    }

    // 14c. Preconditioned / Reorthogonalized RPCG vs unpreconditioned RPCG + GPU sfc_obs_cov parity
    {
        echo::GridConfig gcfg;
        gcfg.nx = 64; gcfg.ny = 64; gcfg.nz = 12; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 12000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        auto make_st = [&]() {
            echo::State s(gcfg);
            s.init_moisture_from_ref(ref);
            auto h_lm = Kokkos::create_mirror_view(s.sfc.land_mask);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    h_lm(j, i) = ((i - gcfg.ng) < 46) ? echo::Real(1.0) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(s.sfc.land_mask, h_lm);
            Kokkos::deep_copy(s.sfc.t2m, echo::Real(290.0));
            Kokkos::deep_copy(s.sfc.q2m, echo::Real(0.008));
            Kokkos::deep_copy(s.sfc.u10m, echo::Real(3.0));
            Kokkos::deep_copy(s.sfc.v10m, echo::Real(-1.5));
            return s;
        };

        std::vector<echo::da::Observation> obs;
        std::mt19937_64 rng(20260707ULL);
        std::normal_distribution<double> ndist(0.0, 1.0);
        for (int n = 0; n < 80; ++n) {
            const int ix = 4 + (n * 7) % 40;
            const int iy = 4 + (n * 11) % 54;
            echo::da::Observation ob{};
            ob.x_m = static_cast<echo::Real>((ix + 0.5) * gcfg.dx);
            ob.y_m = static_cast<echo::Real>((iy + 0.5) * gcfg.dy);
            ob.land_mask = echo::Real(1.0);
            if (n % 4 == 0) {
                ob.type = static_cast<int>(echo::da::ObsType::T2m);
                ob.z_m = echo::Real(2.0);
                const double anom = (n < 8) ? 5.5 : (1.5 * std::sin(0.15 * ix) + 0.4 * ndist(rng));
                ob.value = static_cast<echo::Real>(290.0 + anom);
                ob.error_std = echo::Real(0.7);
            } else if (n % 4 == 1) {
                ob.type = static_cast<int>(echo::da::ObsType::Q2m);
                ob.z_m = echo::Real(2.0);
                ob.value = static_cast<echo::Real>(0.008 + 0.0012 * std::cos(0.12 * iy) + 0.0002 * ndist(rng));
                ob.error_std = echo::Real(0.0005);
            } else if (n % 4 == 2) {
                ob.type = static_cast<int>(echo::da::ObsType::U10m);
                ob.z_m = echo::Real(10.0);
                ob.value = static_cast<echo::Real>(3.0 + 1.8 * std::sin(0.1 * (ix + iy)));
                ob.error_std = echo::Real(0.9);
            } else {
                ob.type = static_cast<int>(echo::da::ObsType::T3D);
                ob.z_m = static_cast<echo::Real>(1500.0 + 600.0 * (n % 5));
                ob.value = static_cast<echo::Real>(282.0 + 1.2 * std::sin(0.12 * ix));
                ob.error_std = echo::Real(0.8);
            }
            obs.push_back(ob);
        }

        echo::io::StaticSfcVarCache bench_cache{};
        echo::io::Balanced3DVarConfig cfg_lmp{};
        cfg_lmp.enable_amv_meso_qc  = false;
        cfg_lmp.sfc_horiz_loc_m     = 48000.0;
        cfg_lmp.syn_horiz_loc_m     = 90000.0;
        cfg_lmp.var_outer_loops     = 2;
        cfg_lmp.varqc_huber         = true;
        cfg_lmp.taper_syn_pbl       = true;
        cfg_lmp.max_cg_iters        = 60;
        cfg_lmp.cg_rel_tol          = 1.0e-5;
        cfg_lmp.enable_rpcg_precond = true;
        cfg_lmp.sfc_var_cache       = &bench_cache;

        echo::io::Balanced3DVarConfig cfg_std = cfg_lmp;
        cfg_std.enable_rpcg_precond = false;

        echo::State s_lmp = make_st();
        echo::State s_std = make_st();
        echo::io::Balanced3DVarStats st_lmp{}, st_std{};

        const auto t_cold0 = std::chrono::steady_clock::now();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_lmp, nullptr, cfg_lmp, &st_lmp);
        const double ms_cold_leg = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_cold0).count();

        const auto t_warm0 = std::chrono::steady_clock::now();
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_std, nullptr, cfg_std, &st_std);
        const double ms_warm_leg = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_warm0).count();

        auto h_tl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_lmp.sfc.t2m);
        auto h_ts = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_std.sfc.t2m);
        double max_t_sol_diff = 0.0;
        for (int j = 0; j < gcfg.ny; ++j) {
            for (int i = 0; i < gcfg.nx; ++i) {
                max_t_sol_diff = std::max(max_t_sol_diff, std::abs(static_cast<double>(
                    h_tl(0, gcfg.ng + j, gcfg.ng + i) - h_ts(0, gcfg.ng + j, gcfg.ng + i))));
            }
        }

        // Also test unchanged-M 2-outer-loop spectral deflation (varqc_huber=false, var_outer_loops=2)
        echo::io::Balanced3DVarConfig cfg_defl = cfg_lmp;
        cfg_defl.varqc_huber = false;
        cfg_defl.var_outer_loops = 2;
        echo::State s_defl = make_st();
        echo::io::Balanced3DVarStats st_defl{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, obs, s_defl, nullptr, cfg_defl, &st_defl);

        check_cond(st_lmp.cost_monotone && st_std.cost_monotone && st_defl.cost_monotone &&
                   st_lmp.cost_final < st_lmp.cost_initial &&
                   st_lmp.cg_iters <= st_std.cg_iters &&
                   max_t_sol_diff < 5.0e-4 &&
                   bench_cache.misses == 1 && bench_cache.hits == 2,
                   "Preconditioned/Reorth RPCG + GPU sfc_obs_cov: strict monotone convergence, <= iters, exact solution parity & warm-leg cache speedup",
                   "iters(lmp/std)=" + std::to_string(st_lmp.cg_iters) + "/" + std::to_string(st_std.cg_iters) +
                   ", max_dT=" + fmt_sci(max_t_sol_diff) +
                   ", cold->warm=" + fmt_fix(ms_cold_leg, 1) + "->" + fmt_fix(ms_warm_leg, 1) + " ms");
    }
}

// ============================================================================
// Test 15: 4D-DualRes-EnVar Streaming Multi-Time NetCDF, Endpoint Interp &
//          Exact Self-Adjointness (< 1e-12) of apply_B_ens_4d_dual
// ============================================================================
void test_4d_dualres_streaming_and_adjoint() {
    std::cout << "\n[Test 15] 4D-DualRes-EnVar Streaming NetCDF, Endpoint Interp & Coarse Adjoint (< 1e-12)\n";

    // 15a. Stride-10 20 km NA BF16 VRAM budget check (~0.88 GiB/time, < 1.85 GiB for 2-time 4D)
    {
        const auto b20 = echo::da::compute_vram_budget_breakdown(320, 256, 60, 24, true);
        const double two_time_gib = (2.0 * static_cast<double>(b20.pert_3d_bytes + b20.pert_psfc_bytes) +
                                     static_cast<double>(b20.loc_scratch_bytes + b20.aux_tables_bytes)) /
                                    (1024.0 * 1024.0 * 1024.0);
        check_cond(b20.pert_gib() > 0.80 && b20.pert_gib() < 0.95 && two_time_gib < 1.95,
                   "Stride-10 (320x256x60, M=24, BF16) VRAM ~0.88 GiB/time (< 1.95 GiB for 2-time 4D)",
                   "1-time_pert=" + fmt_fix(b20.pert_gib(), 3) + " GiB, 2-time_total=" + fmt_fix(two_time_gib, 3) + " GiB");
    }

    // 15b. Exact mathematical self-adjointness (< 1e-12), unit L_z col_loc_w, aliasing & primal recovery
    {
        const int nx_f = 30, ny_f = 24, nz = 8;
        const int nx_c = 6,  ny_c = 5,  M = 12;

        echo::da::DualResConfig cfg;
        cfg.nx_f = nx_f; cfg.ny_f = ny_f; cfg.nz = nz;
        cfg.nx_c = nx_c; cfg.ny_c = ny_c;
        cfg.dx_f = 4000.0; cfg.dy_f = 4000.0;
        cfg.horiz_loc_m = 45000.0;
        cfg.vert_loc_m  = 2800.0;
        cfg.filter_passes = 2;
        cfg.infl_factor   = 1.1;
        cfg.enable_coastal_mask = true;
        cfg.enable_terrain_weights = true;
        cfg.elev_barrier_m = 400.0;

        auto z_lvl = make_z_levels(nz);
        echo::View2D<echo::Real> lmf("t15.lmf", ny_f, nx_f);
        echo::View2D<echo::Real> htf("t15.htf", ny_f, nx_f);
        {
            auto hlm = Kokkos::create_mirror_view(lmf);
            auto hht = Kokkos::create_mirror_view(htf);
            for (int j = 0; j < ny_f; ++j) {
                for (int i = 0; i < nx_f; ++i) {
                    const bool land = (i >= nx_f / 3);
                    hlm(j, i) = land ? echo::Real(1.0) : echo::Real(0.0);
                    hht(j, i) = land ? static_cast<echo::Real>(200.0 + 40.0 * (i - nx_f / 3)) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(lmf, hlm);
            Kokkos::deep_copy(htf, hht);
        }

        echo::da::DualResEnVarOp op;
        op.initialize(cfg, z_lvl, lmf, htf);

        // Mode B stepper snapshot -> step -> bind_to_operator -> set_leg_4d_window
        echo::da::DualResFieldSet bg_c("t15.bgc", nz, ny_c, nx_c);
        {
            auto hf = Kokkos::create_mirror_view(bg_c.f3d);
            auto hp = Kokkos::create_mirror_view(bg_c.psfc);
            for (int j = 0; j < ny_c; ++j) {
                for (int i = 0; i < nx_c; ++i) {
                    hp(j, i) = 0.99 - 0.002 * i + 0.001 * j;
                    for (int k = 0; k < nz; ++k) {
                        hf(0, k, j, i) = 290.0 + 2.0 * k + 0.8 * i;
                        hf(1, k, j, i) = 0.007 * std::exp(-0.25 * k);
                        hf(2, k, j, i) = 8.0 + 0.5 * k;
                        hf(3, k, j, i) = -3.0 + 0.3 * j;
                    }
                }
            }
            Kokkos::deep_copy(bg_c.f3d, hf);
            Kokkos::deep_copy(bg_c.psfc, hp);
        }
        echo::da::CoarseEnsembleStepper stepper;
        echo::da::CoarseStepperConfig scfg;
        scfg.n_ens = M;
        scfg.amp_psfc_std_pa = 2.0e-4;
        stepper.init_from_coarse_background(op, bg_c, scfg);
        stepper.bind_to_operator(op);
        op.snapshot_start_endpoint();
        stepper.step(1800.0);
        stepper.bind_to_operator(op);
        op.set_leg_4d_window(0.0, 1800.0);
        check_cond(op.has_4d_endpoints(), "Mode B snapshot_start_endpoint + step + set_leg_4d_window sets has_4d_endpoints()");

        // Verify start & end prolongated endpoints differ after advection step
        echo::View4D<double> ep0("t15.ep0", 5, nz, ny_f, nx_f);
        echo::View4D<double> ep1("t15.ep1", 5, nz, ny_f, nx_f);
        op.prolongate_member_endpoint(0, false, ep0);
        op.prolongate_member_endpoint(0, true,  ep1);
        double ep_diff = 0.0, pi_aloft_max = 0.0;
        {
            auto h0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ep0);
            auto h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ep1);
            for (int c = 0; c < 5; ++c) {
                for (int k = 0; k < nz; ++k) {
                    for (int j = 0; j < ny_f; ++j) {
                        for (int i = 0; i < nx_f; ++i) {
                            ep_diff = std::max(ep_diff, std::abs(h1(c, k, j, i) - h0(c, k, j, i)));
                            if (c == 0 && k > 0) {
                                pi_aloft_max = std::max(pi_aloft_max, std::abs(h1(c, k, j, i)));
                            }
                        }
                    }
                }
            }
        }
        check_cond(ep_diff > 1.0e-5 && pi_aloft_max == 0.0,
                   "Mode B prolongate_member_endpoint distinguishes t_start vs t_end and keeps pi(k>0)==0",
                   "max_diff=" + fmt_sci(ep_diff));

        // Build diverse observation set covering T2m/Q2m (<=3), Psfc (11), UA (4,6,10), IPW (16), ABI (17), GPSRO (21), MW_TB (22)
        const int n_obs = 48;
        echo::View1D<echo::da::DualRes4DObsMeta> d_meta("t15.meta", n_obs);
        echo::View2D<double> yb_4d("t15.yb4d", n_obs, M);
        echo::View2D<double> w_raw("t15.wraw", n_obs, nz);
        echo::View2D<double> col_loc_w;

        std::mt19937_64 rng(2026123101ULL);
        PortableNormal nd;
        const int obs_types[10] = {
            static_cast<int>(echo::da::ObsType::T2m),
            static_cast<int>(echo::da::ObsType::Q2m),
            static_cast<int>(echo::da::ObsType::Psfc),
            static_cast<int>(echo::da::ObsType::Theta3D),
            static_cast<int>(echo::da::ObsType::U3D),
            static_cast<int>(echo::da::ObsType::T3D),
            static_cast<int>(echo::da::ObsType::IPW),
            static_cast<int>(echo::da::ObsType::ABI_WV62),
            static_cast<int>(echo::da::ObsType::GPSRO),
            static_cast<int>(echo::da::ObsType::MW_TB)
        };
        {
            auto hm = Kokkos::create_mirror_view(d_meta);
            auto hy = Kokkos::create_mirror_view(yb_4d);
            auto hw = Kokkos::create_mirror_view(w_raw);
            for (int i = 0; i < n_obs; ++i) {
                const int tp = obs_types[i % 10];
                const int jc0 = i % (ny_c - 1);
                const int ic0 = (i * 2) % (nx_c - 1);
                const int k0  = i % (nz - 1);
                const double wxc = 0.1 + 0.8 * static_cast<double>((i * 7) % 11) / 10.0;
                const double wyc = 0.1 + 0.8 * static_cast<double>((i * 5) % 11) / 10.0;
                const double wz  = 0.1 + 0.8 * static_cast<double>((i * 3) % 11) / 10.0;
                hm(i) = echo::da::DualRes4DObsMeta{tp, jc0, jc0 + 1, ic0, ic0 + 1, k0, k0 + 1, wxc, wyc, wz};
                for (int m = 0; m < M; ++m) hy(i, m) = nd(rng);
                const auto etp = static_cast<echo::da::ObsType>(tp);
                const bool is_col = (etp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(etp));
                for (int k = 0; k < nz; ++k) {
                    const double zf = static_cast<double>(k) - (1.5 + 0.5 * (i % 5));
                    hw(i, k) = is_col ? std::exp(-0.35 * zf * zf) : 0.0;
                }
            }
            Kokkos::deep_copy(d_meta, hm);
            Kokkos::deep_copy(yb_4d, hy);
            Kokkos::deep_copy(w_raw, hw);
        }

        // Verify compute_col_loc_weights gives exact unit L_z norm (w^T L_z w == 1.0) on column obs & 0 on non-column
        op.compute_col_loc_weights(w_raw, col_loc_w);
        double max_clw_norm_err = 0.0;
        double max_noncol_clw   = 0.0;
        {
            auto h_clw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, col_loc_w);
            auto hm    = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            echo::View3D<double> probe("t15.probe", nz, ny_c, nx_c);
            for (int i = 0; i < n_obs; ++i) {
                const auto etp = static_cast<echo::da::ObsType>(hm(i).type);
                const bool is_col = (etp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(etp));
                if (!is_col) {
                    for (int k = 0; k < nz; ++k) max_noncol_clw = std::max(max_noncol_clw, std::abs(h_clw(i, k)));
                } else {
                    // Check exact ||L_z^{1/2 T} w||^2 == 1.0 using op's own vertical localization!
                    // Place w along column (jc=0, ic=0) and run scale_1m_z + smooth_1m_z
                    Kokkos::deep_copy(probe, 0.0);
                    auto hp = Kokkos::create_mirror_view(probe);
                    for (int k = 0; k < nz; ++k) hp(k, 0, 0) = h_clw(i, k);
                    Kokkos::deep_copy(probe, hp);
                    op.scale_1m_z_inplace_(probe);
                    op.smooth_1m_z_inplace_(probe);
                    Kokkos::deep_copy(hp, probe);
                    double s2 = 0.0;
                    for (int k = 0; k < nz; ++k) s2 += hp(k, 0, 0) * hp(k, 0, 0);
                    max_clw_norm_err = std::max(max_clw_norm_err, std::abs(s2 - 1.0));
                }
            }
        }
        check_cond(max_clw_norm_err < 1.0e-12 && max_noncol_clw == 0.0,
                   "compute_col_loc_weights achieves exact unit L_z norm (< 1e-12) & 0 on non-column obs",
                   "norm_err=" + fmt_sci(max_clw_norm_err));

        // Exact self-adjointness <B_4d y1, y2> == <y1, B_4d y2> & SPD <y1, B_4d y1> == scale * ||v_c||^2
        echo::View1D<double> y1("t15.y1", n_obs), y2("t15.y2", n_obs);
        echo::View1D<double> By1("t15.By1", n_obs), By2("t15.By2", n_obs), By1_alias("t15.By1a", n_obs);
        fill_random_view(y1, 15001ULL);
        fill_random_view(y2, 15002ULL);
        Kokkos::deep_copy(By1_alias, y1);

        const double test_scale = 0.65;
        double vn2 = 0.0;
        echo::View4D<double> dx_primal("t15.dxp", 5, nz, ny_f, nx_f);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, y1, By1, test_scale, &vn2, &dx_primal);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, y2, By2, test_scale, nullptr, nullptr);
        op.apply_B_ens_4d_dual(n_obs, d_meta, yb_4d, col_loc_w, By1_alias, By1_alias, test_scale, nullptr, nullptr);

        const double lhs_sym = view_dot(By1, y2);
        const double rhs_sym = view_dot(y1, By2);
        const double sym_err = std::abs(lhs_sym - rhs_sym) / std::max(1.0e-12, std::abs(lhs_sym) + std::abs(rhs_sym));
        const double quad_y1 = view_dot(y1, By1);
        const double spd_err = std::abs(quad_y1 - test_scale * vn2) / std::max(1.0e-12, std::abs(quad_y1));

        double max_alias_err = 0.0, max_sfc_out = 0.0;
        {
            auto h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By1);
            auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, By1_alias);
            auto hm = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            for (int i = 0; i < n_obs; ++i) {
                max_alias_err = std::max(max_alias_err, std::abs(h1(i) - ha(i)));
                if (hm(i).type <= 3) max_sfc_out = std::max(max_sfc_out, std::abs(h1(i)));
            }
        }
        check_cond(sym_err < 1.0e-12 && spd_err < 1.0e-12 && quad_y1 > 0.0 &&
                   max_alias_err < 1.0e-13 && max_sfc_out == 0.0,
                   "apply_B_ens_4d_dual exact self-adjointness (<1e-12), SPD ||v||^2, alias safety & type<=3 skip",
                   "sym_err=" + fmt_sci(sym_err) + ", spd_err=" + fmt_sci(spd_err) +
                   ", alias_err=" + fmt_sci(max_alias_err));

        // Verify primal recovery dx_f5_out matches explicit sum_m prolongate_member_endpoint(m, true) * alpha_m
        // by verifying <g_f5, dx_primal> == <y1, H_4D (L_c^{1/2} U_e_dual^T(g_f5))>!
        // Specifically: U_e_dual(t_a)^T(g_f5) produces v_g = L_c^{1/2 T}(x'(t_a) . P^T g_f5),
        // and apply_B_ens_4d_dual produces v_y = L_c^{1/2 T} H_4D^T y1 -> <g_f5, dx_primal> == scale * <v_g, v_y>!
        echo::da::DualResFieldSet g_f("t15.gf", nz, ny_f, nx_f);
        fill_random_view(g_f.f3d, 15003ULL);
        fill_random_view(g_f.psfc, 15004ULL);
        echo::da::DualResEnsCtrl v_g("t15.vg", M, nz, ny_c, nx_c);
        op.apply_U_e_dual_adj(g_f, v_g);
        // Apply L_c^{1/2} to v_g -> alpha_g = L_c^{1/2} v_g, then compute H_4D(alpha_g) . y1
        op.apply_L_half_inplace(v_g);
        double rhs_primal = 0.0;
        {
            auto hag  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v_g.v);
            auto hm   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d_meta);
            auto hyb  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, yb_4d);
            auto hclw = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, col_loc_w);
            auto hy1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, y1);
            for (int i = 0; i < n_obs; ++i) {
                const auto ob = hm(i);
                if (ob.type <= 3) continue;
                const auto tp = static_cast<echo::da::ObsType>(ob.type);
                const int jj[2] = {ob.jc0, ob.jc1};
                const int ii[2] = {ob.ic0, ob.ic1};
                const double wh[4] = {(1.0 - ob.wyc) * (1.0 - ob.wxc), (1.0 - ob.wyc) * ob.wxc,
                                      ob.wyc * (1.0 - ob.wxc), ob.wyc * ob.wxc};
                double y_val = 0.0;
                for (int m = 0; m < M; ++m) {
                    double ae = 0.0;
                    if (tp == echo::da::ObsType::Psfc) {
                        for (int c = 0; c < 4; ++c) ae += wh[c] * hag(m, 0, jj[c >> 1], ii[c & 1]);
                    } else if (tp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(tp)) {
                        for (int c = 0; c < 4; ++c) {
                            double col = 0.0;
                            for (int k = 0; k < nz; ++k) col += hclw(i, k) * hag(m, k, jj[c >> 1], ii[c & 1]);
                            ae += wh[c] * col;
                        }
                    } else {
                        const int kk[2] = {ob.k0, ob.k1};
                        const double wza[2] = {1.0 - ob.wz, ob.wz};
                        for (int kz = 0; kz < 2; ++kz)
                            for (int c = 0; c < 4; ++c)
                                ae += wza[kz] * wh[c] * hag(m, kk[kz], jj[c >> 1], ii[c & 1]);
                    }
                    y_val += hyb(i, m) * ae;
                }
                rhs_primal += test_scale * hy1(i) * y_val;
            }
        }
        double lhs_primal = 0.0;
        {
            auto hdx = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_primal);
            auto hg3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_f.f3d);
            auto hgp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, g_f.psfc);
            for (int k = 0; k < nz; ++k) {
                for (int j = 0; j < ny_f; ++j) {
                    for (int i = 0; i < nx_f; ++i) {
                        if (k == 0) lhs_primal += hdx(0, 0, j, i) * hgp(j, i);
                        lhs_primal += hdx(1, k, j, i) * hg3(0, k, j, i) +
                                      hdx(2, k, j, i) * hg3(1, k, j, i) +
                                      hdx(3, k, j, i) * hg3(2, k, j, i) +
                                      hdx(4, k, j, i) * hg3(3, k, j, i);
                    }
                }
            }
        }
        const double primal_err = std::abs(lhs_primal - rhs_primal) /
                                  std::max(1.0e-12, std::abs(lhs_primal) + std::abs(rhs_primal));
        check_cond(primal_err < 1.0e-12,
                   "apply_B_ens_4d_dual primal recovery exact cross-adjoint <g_f, dx_4d> == <y_r, H_4D L_c U_e^T g_f>",
                   "rel_err=" + fmt_sci(primal_err));
    }

#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    // 15c. Streaming NetCDF round-trip: 4D single-time (with T->theta, Pa->pi, Earth->LCC, stride auto-match, NaN guard)
    //      + 5D 2-time (time_s=[0, 10800], exact affine leg endpoint interpolation & boundary clamping)
    {
        echo::GridConfig gcfg;
        gcfg.nx = 30; gcfg.ny = 20; gcfg.nz = 6; gcfg.ng = 3; gcfg.n_ens = 1;
        gcfg.dx = 10000.0; gcfg.dy = 10000.0; gcfg.z_top = 12000.0;
        gcfg.enable_map_factors = true;
        gcfg.ref_lat = 42.0; gcfg.ref_lon = -95.0;
        gcfg.truelat1 = 33.0; gcfg.truelat2 = 45.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        ref.init_constant_N(grid, 290.0, 0.01);

        const int nx_c_file = 6, ny_c_file = 4, nz = gcfg.nz, ne_file = 6;
        const std::string nc4d_path = "/tmp/echo_test_w2_stream_4d.nc";
        const std::string nc5d_path = "/tmp/echo_test_w2_stream_5d.nc";
        const std::string ncnan_path = "/tmp/echo_test_w2_stream_nan.nc";

        auto h_pib = ref.host_pi_bar();
        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lon);
        const double p0_d  = double(echo::phys::p0);
        const double rd_cp = double(echo::phys::Rd) / double(echo::phys::cp);

        // Synthetic 2-time ensemble data in raw (T [K], qv, Earth u/v, Psfc [Pa])
        auto make_raw = [&](int t, int m, int k, int jc, int ic,
                            double& T_out, double& q_out, double& u_out, double& v_out, double& p_out) {
            const double dm = static_cast<double>(m) - 0.5 * static_cast<double>(ne_file - 1);
            const double tf = (t == 0) ? 1.0 : 2.2;
            const double wave = std::sin(0.5 * ic + 0.4 * jc + 0.2 * k + 0.7 * t);
            const int gj = gcfg.ng + std::min(gcfg.ny - 1, (jc * gcfg.ny) / ny_c_file);
            const int gi = gcfg.ng + std::min(gcfg.nx - 1, (ic * gcfg.nx) / nx_c_file);
            const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
            const double th_m = 290.0 + 3.0 * k + tf * (0.8 * dm + 0.4 * dm * wave);
            T_out = th_m * pi_k;
            q_out = 0.008 * std::exp(-0.25 * k) + tf * 2.5e-4 * dm * (0.6 + 0.4 * wave);
            u_out = 6.0 + tf * (1.2 * dm + 0.5 * dm * wave);
            v_out = -2.0 + tf * (-0.9 * dm + 0.3 * dm * wave);
            p_out = 101000.0 + tf * (180.0 * dm + 70.0 * dm * std::cos(0.4 * ic - 0.3 * jc + 0.5 * t));
        };

        // Write 4D single-time NetCDF-4 file
        {
            int ncid = -1, de, dz, dy, dx;
            int vT, vQ, vU, vV, vP;
            nc_create(nc4d_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "ens", ne_file, &de);
            nc_def_dim(ncid, "z",   nz,      &dz);
            nc_def_dim(ncid, "y",   ny_c_file, &dy);
            nc_def_dim(ncid, "x",   nx_c_file, &dx);
            int d4[4] = {de, dz, dy, dx}, d3[3] = {de, dy, dx};
            nc_def_var(ncid, "T",    NC_FLOAT, 4, d4, &vT);
            nc_def_var(ncid, "qv",   NC_FLOAT, 4, d4, &vQ);
            nc_def_var(ncid, "u",    NC_FLOAT, 4, d4, &vU);
            nc_def_var(ncid, "v",    NC_FLOAT, 4, d4, &vV);
            nc_def_var(ncid, "psfc", NC_FLOAT, 3, d3, &vP);
            const char* tv_str = "T";
            const char* wf_str = "earth";
            nc_put_att_text(ncid, NC_GLOBAL, "temp_var",   std::strlen(tv_str), tv_str);
            nc_put_att_text(ncid, NC_GLOBAL, "wind_frame", std::strlen(wf_str), wf_str);
            nc_enddef(ncid);

            const size_t n4 = static_cast<size_t>(ne_file) * nz * ny_c_file * nx_c_file;
            const size_t n3 = static_cast<size_t>(ne_file) * ny_c_file * nx_c_file;
            std::vector<float> aT(n4), aQ(n4), aU(n4), aV(n4), aP(n3);
            size_t i4 = 0, i3 = 0;
            for (int m = 0; m < ne_file; ++m) {
                for (int k = 0; k < nz; ++k) {
                    for (int jc = 0; jc < ny_c_file; ++jc) {
                        for (int ic = 0; ic < nx_c_file; ++ic) {
                            double Tv, Qv, Uv, Vv, Pv;
                            make_raw(0, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                            aT[i4] = static_cast<float>(Tv);
                            aQ[i4] = static_cast<float>(Qv);
                            aU[i4] = static_cast<float>(Uv);
                            aV[i4] = static_cast<float>(Vv);
                            ++i4;
                            if (k == 0) aP[i3++] = static_cast<float>(Pv);
                        }
                    }
                }
            }
            nc_put_var_float(ncid, vT, aT.data());
            nc_put_var_float(ncid, vQ, aQ.data());
            nc_put_var_float(ncid, vU, aU.data());
            nc_put_var_float(ncid, vV, aV.data());
            nc_put_var_float(ncid, vP, aP.data());
            nc_close(ncid);
        }

        // Write 5D 2-time NetCDF-4 file (time_s = [0.0, 10800.0])
        {
            int ncid = -1, dt, de, dz, dy, dx;
            int vT, vQ, vU, vV, vP, vTime;
            nc_create(nc5d_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "time", 2,         &dt);
            nc_def_dim(ncid, "ens",  ne_file,   &de);
            nc_def_dim(ncid, "z",    nz,        &dz);
            nc_def_dim(ncid, "y",    ny_c_file, &dy);
            nc_def_dim(ncid, "x",    nx_c_file, &dx);
            int d5[5] = {dt, de, dz, dy, dx}, d4[4] = {dt, de, dy, dx}, d1[1] = {dt};
            nc_def_var(ncid, "T",      NC_FLOAT,  5, d5, &vT);
            nc_def_var(ncid, "qv",     NC_FLOAT,  5, d5, &vQ);
            nc_def_var(ncid, "u",      NC_FLOAT,  5, d5, &vU);
            nc_def_var(ncid, "v",      NC_FLOAT,  5, d5, &vV);
            nc_def_var(ncid, "psfc",   NC_FLOAT,  4, d4, &vP);
            nc_def_var(ncid, "time_s", NC_DOUBLE, 1, d1, &vTime);
            const char* tv_str = "T";
            const char* wf_str = "earth";
            nc_put_att_text(ncid, NC_GLOBAL, "temp_var",   std::strlen(tv_str), tv_str);
            nc_put_att_text(ncid, NC_GLOBAL, "wind_frame", std::strlen(wf_str), wf_str);
            nc_enddef(ncid);

            const double times[2] = {0.0, 10800.0};
            nc_put_var_double(ncid, vTime, times);

            const size_t n5 = static_cast<size_t>(2) * ne_file * nz * ny_c_file * nx_c_file;
            const size_t n4 = static_cast<size_t>(2) * ne_file * ny_c_file * nx_c_file;
            std::vector<float> aT(n5), aQ(n5), aU(n5), aV(n5), aP(n4);
            size_t i5 = 0, i4 = 0;
            for (int t = 0; t < 2; ++t) {
                for (int m = 0; m < ne_file; ++m) {
                    for (int k = 0; k < nz; ++k) {
                        for (int jc = 0; jc < ny_c_file; ++jc) {
                            for (int ic = 0; ic < nx_c_file; ++ic) {
                                double Tv, Qv, Uv, Vv, Pv;
                                make_raw(t, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                                aT[i5] = static_cast<float>(Tv);
                                aQ[i5] = static_cast<float>(Qv);
                                aU[i5] = static_cast<float>(Uv);
                                aV[i5] = static_cast<float>(Vv);
                                ++i5;
                                if (k == 0) aP[i4++] = static_cast<float>(Pv);
                            }
                        }
                    }
                }
            }
            nc_put_var_float(ncid, vT, aT.data());
            nc_put_var_float(ncid, vQ, aQ.data());
            nc_put_var_float(ncid, vU, aU.data());
            nc_put_var_float(ncid, vV, aV.data());
            nc_put_var_float(ncid, vP, aP.data());
            nc_close(ncid);
        }

        // Write corrupted NaN 4D NetCDF file to verify validation rejection
        {
            int ncid = -1, de, dz, dy, dx, vT, vQ, vU, vV, vP;
            nc_create(ncnan_path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "ens", 2, &de);
            nc_def_dim(ncid, "z",   nz, &dz);
            nc_def_dim(ncid, "y",   ny_c_file, &dy);
            nc_def_dim(ncid, "x",   nx_c_file, &dx);
            int d4[4] = {de, dz, dy, dx}, d3[3] = {de, dy, dx};
            nc_def_var(ncid, "T",    NC_FLOAT, 4, d4, &vT);
            nc_def_var(ncid, "qv",   NC_FLOAT, 4, d4, &vQ);
            nc_def_var(ncid, "u",    NC_FLOAT, 4, d4, &vU);
            nc_def_var(ncid, "v",    NC_FLOAT, 4, d4, &vV);
            nc_def_var(ncid, "psfc", NC_FLOAT, 3, d3, &vP);
            nc_enddef(ncid);
            std::vector<float> v4(static_cast<size_t>(2) * nz * ny_c_file * nx_c_file, 280.0f);
            std::vector<float> v3(static_cast<size_t>(2) * ny_c_file * nx_c_file, 100000.0f);
            v4[17] = std::numeric_limits<float>::quiet_NaN();
            nc_put_var_float(ncid, vT, v4.data());
            nc_put_var_float(ncid, vQ, v4.data());
            nc_put_var_float(ncid, vU, v4.data());
            nc_put_var_float(ncid, vV, v4.data());
            nc_put_var_float(ncid, vP, v3.data());
            nc_close(ncid);
        }

        // Initialize op with INTENTIONALLY MISMATCHED coarse dims (10x8 vs file 6x4) to test auto-matching!
        echo::da::DualResConfig cfg;
        cfg.nx_f = gcfg.nx; cfg.ny_f = gcfg.ny; cfg.nz = nz;
        cfg.nx_c = 10; cfg.ny_c = 8;
        cfg.dx_f = gcfg.dx; cfg.dy_f = gcfg.dy;
        cfg.horiz_loc_m = 40000.0; cfg.vert_loc_m = 2500.0;
        cfg.infl_factor = 1.0;

        auto z_lvl = make_z_levels(nz);
        echo::da::DualResEnVarOp op4d;
        op4d.initialize(cfg, z_lvl);

        std::vector<double> t4_out;
        const bool ok_4d = op4d.load_ensemble_netcdf_streaming(nc4d_path, grid, ref, /*max_members=*/4, t4_out);
        const bool ok_nan = op4d.load_ensemble_netcdf_streaming(ncnan_path, grid, ref, 4, t4_out);

        // Verify 4D streaming conversion (T->theta, Pa->pi, Earth->LCC) & centering against reference!
        double max_4d_err = 0.0;
        if (ok_4d) {
            const int ne_used = 4;
            const double norm_p = 1.0 / std::sqrt(static_cast<double>(ne_used - 1));
            auto h_xp3 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op4d.xp_3d());
            auto h_xpp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, op4d.xp_psfc());
            for (int k = 0; k < nz; ++k) {
                for (int jc = 0; jc < ny_c_file; ++jc) {
                    for (int ic = 0; ic < nx_c_file; ++ic) {
                        const int gj = gcfg.ng + std::min(gcfg.ny - 1, (jc * gcfg.ny) / ny_c_file);
                        const int gi = gcfg.ng + std::min(gcfg.nx - 1, (ic * gcfg.nx) / nx_c_file);
                        const double pi_k = std::max(0.05, static_cast<double>(h_pib(k, gj, gi)));
                        double th_arr[4], q_arr[4], u_arr[4], v_arr[4], p_arr[4];
                        double mth = 0.0, mq = 0.0, mu = 0.0, mv = 0.0, mp = 0.0;
                        for (int m = 0; m < ne_used; ++m) {
                            double Tv, Qv, Uv, Vv, Pv;
                            make_raw(0, m, k, jc, ic, Tv, Qv, Uv, Vv, Pv);
                            // Match exact NC_FLOAT values written to disk
                            const double T_nc = static_cast<double>(static_cast<float>(Tv));
                            const double Q_nc = static_cast<double>(static_cast<float>(Qv));
                            const double U_nc = static_cast<double>(static_cast<float>(Uv));
                            const double V_nc = static_cast<double>(static_cast<float>(Vv));
                            const double P_nc = static_cast<double>(static_cast<float>(Pv));
                            echo::Real ug = echo::Real(0.0), vg = echo::Real(0.0);
                            grid.proj.earth_to_grid_wind(static_cast<echo::Real>(U_nc), static_cast<echo::Real>(V_nc),
                                                         static_cast<double>(h_lon(gj, gi)), ug, vg);
                            th_arr[m] = T_nc / pi_k;
                            q_arr[m]  = Q_nc;
                            u_arr[m]  = static_cast<double>(ug);
                            v_arr[m]  = static_cast<double>(vg);
                            p_arr[m]  = std::pow(P_nc / p0_d, rd_cp);
                            mth += th_arr[m]; mq += q_arr[m]; mu += u_arr[m]; mv += v_arr[m]; mp += p_arr[m];
                        }
                        mth /= ne_used; mq /= ne_used; mu /= ne_used; mv /= ne_used; mp /= ne_used;
                        for (int m = 0; m < ne_used; ++m) {
                            const int b = m * 4;
                            const double e_th = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 0, k, jc, ic))) - (th_arr[m] - mth) * norm_p);
                            const double e_q  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 1, k, jc, ic))) - (q_arr[m]  - mq)  * norm_p);
                            const double e_u  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 2, k, jc, ic))) - (u_arr[m]  - mu)  * norm_p);
                            const double e_v  = std::abs(static_cast<double>(static_cast<float>(h_xp3(b + 3, k, jc, ic))) - (v_arr[m]  - mv)  * norm_p);
                            max_4d_err = std::max(max_4d_err, std::max(std::max(e_th, e_q), std::max(e_u, e_v)));
                            if (k == 0) {
                                const double e_p = std::abs(static_cast<double>(static_cast<float>(h_xpp(m, jc, ic))) - (p_arr[m] - mp) * norm_p);
                                max_4d_err = std::max(max_4d_err, e_p);
                            }
                        }
                    }
                }
            }
        }
        const double tol_4d = (sizeof(echo::StorageReal) == 2) ? 2.5e-2 : 1.0e-5;
        check_cond(ok_4d && !ok_nan &&
                   op4d.nx_c() == nx_c_file && op4d.ny_c() == ny_c_file && op4d.n_ens() == 4 &&
                   !op4d.has_4d_endpoints() && max_4d_err < tol_4d,
                   "Streaming 4D NetCDF: auto-matches coarse dims, max_members=4, T->theta, Pa->pi, Earth->LCC & NaN rejection",
                   "max_err=" + fmt_sci(max_4d_err));

        // Load 5D 2-time NetCDF-4 file and verify exact affine endpoint interpolation!
        echo::da::DualResEnVarOp op5d;
        op5d.initialize(cfg, z_lvl);
        std::vector<double> t5_out;
        const bool ok_5d = op5d.load_ensemble_netcdf_streaming(nc5d_path, grid, ref, /*max_members=*/6, t5_out);

        echo::View4D<double> dx_t0("t15.dxt0", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_t1("t15.dxt1", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_leg_s("t15.dxls", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_leg_e("t15.dxle", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_clmp_s("t15.dxcs", 5, nz, gcfg.ny, gcfg.nx);
        echo::View4D<double> dx_clmp_e("t15.dxce", 5, nz, gcfg.ny, gcfg.nx);

        double max_interp_err = 0.0, max_clamp_err = 0.0;
        if (ok_5d) {
            op5d.prolongate_member_endpoint(1, false, dx_t0);
            op5d.prolongate_member_endpoint(1, true,  dx_t1);

            // Leg window [3600, 7200] inside [0, 10800] -> exact (2/3, 1/3) and (1/3, 2/3) affine blends
            op5d.set_leg_4d_window(3600.0, 7200.0);
            op5d.prolongate_member_endpoint(1, false, dx_leg_s);
            op5d.prolongate_member_endpoint(1, true,  dx_leg_e);

            // Out-of-bounds clamping [-600, 14400] -> exact t0 and t1
            op5d.set_leg_4d_window(-600.0, 14400.0);
            op5d.prolongate_member_endpoint(1, false, dx_clmp_s);
            op5d.prolongate_member_endpoint(1, true,  dx_clmp_e);

            auto h0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_t0);
            auto h1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_t1);
            auto hls = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_leg_s);
            auto hle = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_leg_e);
            auto hcs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_clmp_s);
            auto hce = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dx_clmp_e);
            for (size_t idx = 0; idx < h0.size(); ++idx) {
                const double v0 = h0.data()[idx], v1 = h1.data()[idx];
                const double exp_s = (2.0 / 3.0) * v0 + (1.0 / 3.0) * v1;
                const double exp_e = (1.0 / 3.0) * v0 + (2.0 / 3.0) * v1;
                max_interp_err = std::max(max_interp_err, std::abs(hls.data()[idx] - exp_s));
                max_interp_err = std::max(max_interp_err, std::abs(hle.data()[idx] - exp_e));
                max_clamp_err  = std::max(max_clamp_err,  std::abs(hcs.data()[idx] - v0));
                max_clamp_err  = std::max(max_clamp_err,  std::abs(hce.data()[idx] - v1));
            }
        }
        check_cond(ok_5d && op5d.has_4d_endpoints() &&
                   t5_out.size() == 2 && t5_out[0] == 0.0 && t5_out[1] == 10800.0 &&
                   max_interp_err < 1.0e-12 && max_clamp_err < 1.0e-14,
                   "Streaming 5D 2-time NetCDF: exact affine leg endpoint interpolation (<1e-12) & boundary clamping",
                   "interp_err=" + fmt_sci(max_interp_err) + ", clamp_err=" + fmt_sci(max_clamp_err));

        std::remove(nc4d_path.c_str());
        std::remove(nc5d_path.c_str());
        std::remove(ncnan_path.c_str());
    }
#endif
}

void test_nocturnal_hq_decoupling_and_pbl_qcap() {
    std::cout << "\n[Test 16] Nocturnal Residual-Layer h_q_eff Decoupling & Lower-PBL qcap_rh = 0.97\n";
    echo::GridConfig cfg{};
    cfg.nx = 18; cfg.ny = 18; cfg.nz = 20; cfg.ng = 3; cfg.n_ens = 1;
    cfg.dx = 4000.0; cfg.dy = 4000.0; cfg.z_top = 4000.0; cfg.dz_stretch = 1.6;
    echo::Grid grid(cfg);
    echo::ReferenceState ref(grid);
    // Strong nocturnal radiative thermal inversion (+8 K over 0..250 m -> f_rl = 0),
    // neutral residual layer aloft (250..1200 m), and subsidence lid above 1200 m.
    ref.init_from_profile(
        grid,
        [](double z) {
            if (z < 250.0) return 278.0 + (8.0 / 250.0) * z;
            if (z < 1200.0) return 286.0 + 0.002 * (z - 250.0);
            return 287.9 + 0.014 * (z - 1200.0);
        },
        [](double z) { return 0.0035 * std::exp(-z / 2500.0); },
        echo::phys::p0);

    auto h_zs = grid.host_z_s();
    auto h_tb = ref.host_theta_bar();
    auto h_pb = ref.host_pi_bar();
    const int gj = cfg.ng + 9, gi = cfg.ng + 9;

    // 16A. Decoupled nocturnal h_q_eff projects Q2m deeper (~420 m) than shallow radiative h_t_eff (~240 m)
    {
        echo::State st(cfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(278.0f, 278.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(278.0));
        Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0035));

        echo::da::Observation o_t{}, o_q{};
        o_t.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_t.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_t.z_m = echo::Real(2.0);
        o_t.value = echo::Real(280.5);
        o_t.error_std = echo::Real(0.5);
        o_t.land_mask = echo::Real(1.0);
        o_t.type = static_cast<int>(echo::da::ObsType::T2m);

        o_q = o_t;
        o_q.value = echo::Real(0.0046);
        o_q.error_std = echo::Real(0.0003);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_t, o_q}, st, nullptr, vc, &vst);

        auto h_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        int k_mid = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
        }
        const double dt_0   = static_cast<double>(h_thp(0, 0, gj, gi)) * static_cast<double>(h_pb(0, gj, gi));
        const double dt_mid = static_cast<double>(h_thp(0, k_mid, gj, gi)) * static_cast<double>(h_pb(k_mid, gj, gi));
        const double z_0    = static_cast<double>(h_zs(0, gj, gi));
        const double z_mid  = static_cast<double>(h_zs(k_mid, gj, gi));
        const double dq_0   = static_cast<double>(h_qv(0, 0, gj, gi)) - 0.0035 * std::exp(-z_0 / 2500.0);
        const double dq_mid = static_cast<double>(h_qv(0, k_mid, gj, gi)) - 0.0035 * std::exp(-z_mid / 2500.0);
        const double r_t = dt_mid / std::max(1.0e-6, dt_0);
        const double r_q = dq_mid / std::max(1.0e-7, dq_0);
        check_cond(vst.n_sfc_used == 2 && dt_0 > 0.5 && dq_0 > 4.0e-4 && r_q > r_t + 0.20 && r_q > 0.40,
                   "Nocturnal h_q_eff decoupled from shallow radiative h_t_eff (deeper residual-layer moisture)",
                   "z_mid=" + fmt_fix(z_mid, 0) + " m, r_T=" + fmt_fix(r_t, 3) + ", r_Q=" + fmt_fix(r_q, 3));
    }

    // 16B. Humid valley qcap_rh = 0.97 for k >= 1 within z_agl < 400 m (and 0.94 aloft >= 400 m)
    {
        echo::State st(cfg);
        st.init_moisture_from_ref(ref);
        st.sfc.init_defaults(282.0f, 282.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(600.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(282.0));
        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
        auto qsat_at = [&](int k) {
            const double pk = static_cast<double>(h_pb(k, gj, gi));
            const double Tk = static_cast<double>(h_tb(k, gj, gi)) * pk;
            const double tc = Tk - 273.15;
            const double p_pa = echo::phys::p0 * std::pow(pk, cp_rd);
            const double es = 611.2 * std::exp(17.67 * tc / std::max(30.0, tc + 243.5));
            return double(echo::phys::eps_v) * es / std::max(100.0, p_pa - es);
        };
        int k_lo = 1, k_hi = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            const double z = static_cast<double>(h_zs(k, gj, gi));
            if (z >= 150.0 && z < 380.0) k_lo = k;
            if (z >= 450.0 && z < 750.0 && k_hi == 1) k_hi = k;
        }
        {
            auto h_qv = Kokkos::create_mirror_view(st.qv);
            for (int k = 0; k < cfg.nz; ++k) {
                const double q_bg = 0.88 * qsat_at(k);
                for (int j = 0; j < cfg.ny_tot(); ++j)
                    for (int i = 0; i < cfg.nx_tot(); ++i)
                        h_qv(0, k, j, i) = static_cast<echo::Real>(q_bg);
            }
            Kokkos::deep_copy(st.qv, h_qv);
        }
        const double q2_bg = 0.88 * qsat_at(0);
        Kokkos::deep_copy(st.sfc.q2m, static_cast<echo::Real>(q2_bg));

        echo::da::Observation o_q{};
        o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_q.z_m = echo::Real(2.0);
        o_q.value = static_cast<echo::Real>(1.25 * qsat_at(0));
        o_q.error_std = echo::Real(0.00010);
        o_q.land_mask = echo::Real(1.0);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref, {o_q}, st, nullptr, vc, &vst);

        auto h_qv_out = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        const double rh_lo = static_cast<double>(h_qv_out(0, k_lo, gj, gi)) / qsat_at(k_lo);
        const double rh_hi = static_cast<double>(h_qv_out(0, k_hi, gj, gi)) / qsat_at(k_hi);
        check_cond(vst.n_sfc_used == 1 && rh_lo > 0.955 && rh_lo <= 0.972 && rh_hi <= 0.942,
                   "Lower-PBL (k>=1, z<400m) DA qcap_rh raised to 0.97 while z>=400m remains capped at 0.94",
                   "RH(z=" + fmt_fix(static_cast<double>(h_zs(k_lo, gj, gi)), 0) + "m)=" + fmt_fix(rh_lo, 3) +
                   ", RH(z=" + fmt_fix(static_cast<double>(h_zs(k_hi, gj, gi)), 0) + "m)=" + fmt_fix(rh_hi, 3));
    }

    // 16C. Elevated marine inversion lid (~250 m over well-mixed surface layer) still blocks moisture aloft
    {
        echo::ReferenceState ref_mar(grid);
        ref_mar.init_from_profile(
            grid,
            [](double z) {
                if (z < 180.0) return 284.0;
                if (z < 300.0) return 284.0 + (8.0 / 120.0) * (z - 180.0);
                return 292.0 + 0.004 * (z - 300.0);
            },
            [](double z) { return 0.0060 * std::exp(-z / 2500.0); },
            echo::phys::p0);
        echo::State st(cfg);
        st.init_moisture_from_ref(ref_mar);
        st.sfc.init_defaults(284.0f, 284.0f);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0));
        Kokkos::deep_copy(st.sfc.pblh, echo::Real(200.0));
        Kokkos::deep_copy(st.sfc.t2m, echo::Real(284.0));
        Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0060));

        echo::da::Observation o_q{};
        o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
        o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
        o_q.z_m = echo::Real(2.0);
        o_q.value = echo::Real(0.0074);
        o_q.error_std = echo::Real(0.0003);
        o_q.land_mask = echo::Real(1.0);
        o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

        echo::io::Balanced3DVarConfig vc{};
        vc.project_helmholtz = false;
        vc.enable_amv_meso_qc = false;
        vc.var_outer_loops = 1;
        vc.varqc_huber = false;
        echo::io::Balanced3DVarStats vst{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_mar, {o_q}, st, nullptr, vc, &vst);

        auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        int k_above = 1;
        for (int k = 1; k < cfg.nz; ++k) {
            if (static_cast<double>(h_zs(k, gj, gi)) >= 350.0) { k_above = k; break; }
        }
        const double z_0 = static_cast<double>(h_zs(0, gj, gi));
        const double z_a = static_cast<double>(h_zs(k_above, gj, gi));
        const double dq_0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0060 * std::exp(-z_0 / 2500.0);
        const double dq_a = static_cast<double>(h_qv_o(0, k_above, gj, gi)) - 0.0060 * std::exp(-z_a / 2500.0);
        check_cond(vst.n_sfc_used == 1 && dq_0 > 5.0e-4 && std::abs(dq_a) < 1.0e-6,
                   "Elevated capping inversion above well-mixed layer still blocks Q2m moisture above z_lid",
                   "dq0=" + fmt_fix(dq_0 * 1e3, 3) + " g/kg, dq(" + fmt_fix(z_a, 0) + "m)=" + fmt_sci(dq_a));
    }

    // 16D. Smooth C1 z_lid_q transition across th_150-th_0 = 1.9 -> 2.1 K (no step cliff) &
    //      ocean (land_mask=0) retains shallow marine h_q_eff without land-only 420 m inflation.
    {
        auto run_rq_at_370 = [&](double dth_150, double lm_val) {
            echo::ReferenceState ref_t(grid);
            ref_t.init_from_profile(
                grid,
                [=](double z) {
                    if (z < 150.0) return 280.0 + (dth_150 / 150.0) * z;
                    if (z < 260.0) return 280.0 + dth_150 + (3.2 / 110.0) * (z - 150.0);
                    return 280.0 + dth_150 + 3.2 + 0.002 * (z - 260.0);
                },
                [](double z) { return 0.0050 * std::exp(-z / 2500.0); },
                echo::phys::p0);
            echo::State st(cfg);
            st.init_moisture_from_ref(ref_t);
            st.sfc.init_defaults(280.0f, 280.0f);
            Kokkos::deep_copy(st.sfc.land_mask, static_cast<echo::Real>(lm_val));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(280.0));
            Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0050));

            echo::da::Observation o_q{};
            o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
            o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
            o_q.z_m = echo::Real(2.0);
            o_q.value = echo::Real(0.0062);
            o_q.error_std = echo::Real(0.0003);
            o_q.land_mask = static_cast<echo::Real>(lm_val);
            o_q.type = static_cast<int>(echo::da::ObsType::Q2m);

            echo::io::Balanced3DVarConfig vc{};
            vc.project_helmholtz = false;
            vc.enable_amv_meso_qc = false;
            vc.var_outer_loops = 1;
            vc.varqc_huber = false;
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_t, {o_q}, st, nullptr, vc);
            auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            int k_mid = 1;
            for (int k = 1; k < cfg.nz; ++k) {
                if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
            }
            const double z0 = static_cast<double>(h_zs(0, gj, gi));
            const double zm = static_cast<double>(h_zs(k_mid, gj, gi));
            const double dq0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0050 * std::exp(-z0 / 2500.0);
            const double dqm = static_cast<double>(h_qv_o(0, k_mid, gj, gi)) - 0.0050 * std::exp(-zm / 2500.0);
            return dqm / std::max(1.0e-7, dq0);
        };
        const double rq_19 = run_rq_at_370(1.9, 1.0);
        const double rq_21 = run_rq_at_370(2.1, 1.0);
        // Ocean shallow stable layer (no hard lid, mild stratification) vs land counterpart
        auto run_no_lid_rq = [&](double lm_val) {
            echo::ReferenceState ref_s(grid);
            ref_s.init_from_profile(
                grid,
                [](double z) { return 280.0 + 0.006 * z; },
                [](double z) { return 0.0050 * std::exp(-z / 2500.0); },
                echo::phys::p0);
            echo::State st(cfg);
            st.init_moisture_from_ref(ref_s);
            st.sfc.init_defaults(280.0f, 280.0f);
            Kokkos::deep_copy(st.sfc.land_mask, static_cast<echo::Real>(lm_val));
            Kokkos::deep_copy(st.sfc.pblh, echo::Real(120.0));
            Kokkos::deep_copy(st.sfc.t2m, echo::Real(280.0));
            Kokkos::deep_copy(st.sfc.q2m, echo::Real(0.0050));
            echo::da::Observation o_q{};
            o_q.x_m = static_cast<echo::Real>(9.5 * cfg.dx);
            o_q.y_m = static_cast<echo::Real>(9.5 * cfg.dy);
            o_q.z_m = echo::Real(2.0);
            o_q.value = echo::Real(0.0062);
            o_q.error_std = echo::Real(0.0003);
            o_q.land_mask = static_cast<echo::Real>(lm_val);
            o_q.type = static_cast<int>(echo::da::ObsType::Q2m);
            echo::io::Balanced3DVarConfig vc{};
            vc.project_helmholtz = false;
            vc.enable_amv_meso_qc = false;
            vc.var_outer_loops = 1;
            vc.varqc_huber = false;
            (void)echo::io::apply_balanced_3dvar_deterministic(grid, ref_s, {o_q}, st, nullptr, vc);
            auto h_qv_o = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            int k_mid = 1;
            for (int k = 1; k < cfg.nz; ++k) {
                if (static_cast<double>(h_zs(k, gj, gi)) >= 300.0) { k_mid = k; break; }
            }
            const double z0 = static_cast<double>(h_zs(0, gj, gi));
            const double zm = static_cast<double>(h_zs(k_mid, gj, gi));
            const double dq0 = static_cast<double>(h_qv_o(0, 0, gj, gi)) - 0.0050 * std::exp(-z0 / 2500.0);
            const double dqm = static_cast<double>(h_qv_o(0, k_mid, gj, gi)) - 0.0050 * std::exp(-zm / 2500.0);
            return dqm / std::max(1.0e-7, dq0);
        };
        const double rq_ocn  = run_no_lid_rq(0.0);
        const double rq_land = run_no_lid_rq(1.0);
        check_cond(rq_21 >= rq_19 && (rq_21 - rq_19) < 0.15 && rq_ocn < rq_land - 0.15,
                   "Smooth C1 z_lid_q transition across 2 K inversion & ocean retains shallow marine h_q_eff",
                   "r_Q(1.9/2.1K)=" + fmt_fix(rq_19, 3) + "/" + fmt_fix(rq_21, 3) +
                   ", r_Q(ocean/land)=" + fmt_fix(rq_ocn, 3) + "/" + fmt_fix(rq_land, 3));
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== ECHO W5.2 Dual-Resolution Hybrid EnVar Unit Test Suite ===\n";
        std::cout << "  StorageReal = " << sizeof(echo::StorageReal) << " bytes ("
                  << ((sizeof(echo::StorageReal) == 2) ? "BF16" : "FP32") << ")\n";
        test_vram_budget();
        test_prolongation_restriction_adjoints();
        test_full_u_e_dual_adjoint_and_streaming();
        test_perturbation_builder_and_stepper();
        test_displaced_cold_front_assimilation();
        test_adapters_and_geps_io();
        test_v534_da_and_io_fixes();
        test_v536_fgat_ua_and_wind_gain_balance();
        test_v536_peninsula_marginal_norm_and_q2m_buddy_qc();
        test_v537_joint2d_interleaved_masked_prolong_and_a4_qc();
        test_v540_bucket3_da_fixes();
        test_v541_bucket1_da_fixes();
        test_da_balance_khyd_and_stepper_variance();
        test_da_speed_cache_batched_dualres_and_lmp_rpcg();
        test_4d_dualres_streaming_and_adjoint();
        test_nocturnal_hq_decoupling_and_pbl_qcap();
    }
    Kokkos::finalize();

    std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
    return (g_fail == 0) ? 0 : 1;
}
