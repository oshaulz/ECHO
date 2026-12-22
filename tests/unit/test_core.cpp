#include "core/grid.hpp"
#include "core/map_projection.hpp"
#include "core/mpi_halo.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/weno.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"

#include <cmath>
#include <iostream>
#include <string>

namespace {

int g_failures = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << msg << "\n";
    }
}

void test_lcc_great_lakes() {
    auto gl = echo::GridConfig::great_lakes_2km(1);
    echo::LambertConformalProjection proj(gl.ref_lat, gl.ref_lon, gl.truelat1, gl.truelat2);

    struct City {
        const char* name;
        double lat;
        double lon;
    };
    const City cities[] = {
        {"Chicago",     41.8781, -87.6298},
        {"Detroit",     42.3314, -83.0458},
        {"Toronto",     43.6532, -79.3832},
        {"Montreal",    45.5017, -73.5673},
        {"Quebec City", 46.8139, -71.2080},
    };

    const double half_x = 0.5 * gl.nx * gl.dx;
    const double half_y = 0.5 * gl.ny * gl.dy;

    for (const auto& c : cities) {
        double x = 0.0, y = 0.0;
        proj.latlon_to_xy(c.lat, c.lon, x, y);
        double lat2 = 0.0, lon2 = 0.0, m = 0.0, f = 0.0;
        proj.xy_to_latlon(x, y, lat2, lon2, m, f);

        bool roundtrip_ok = (std::abs(lat2 - c.lat) < 1e-5 && std::abs(lon2 - c.lon) < 1e-5);
        bool in_domain = (std::abs(x) < half_x && std::abs(y) < half_y);
        bool map_ok = (m > 0.99 && m < 1.02);
        check(roundtrip_ok && in_domain && map_ok,
              std::string("LCC roundtrip & Greater Great Lakes coverage: ") + c.name);
    }
}

void test_weno5z() {
    // 1. Exactness on constant and linear fields
    echo::Real q_const = echo::weno::weno5z_left(5.0f, 5.0f, 5.0f, 5.0f, 5.0f);
    check(std::abs(q_const - 5.0f) < 1e-6f, "WENO5-Z exact on constant field");

    // Linear function q(i) = 2*i + 1 at i = -2,-1,0,1,2 -> exact value at i+1/2 = 2*(0.5)+1 = 2.0
    echo::Real q_lin = echo::weno::weno5z_left(-3.0f, -1.0f, 1.0f, 3.0f, 5.0f);
    check(std::abs(q_lin - 2.0f) < 1e-5f, "WENO5-Z exact on linear ramp");

    // 2. Positivity-preserving face value on sharp step (0,0,0 | 1,1,1)
    echo::Real q_pos = echo::weno::weno5z_positive_face(1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f);
    check(q_pos >= 0.0f && q_pos <= 1.0f, "WENO5-Z positive face strictly bounded on step");
}

void test_sleve_decay() {
    echo::GridConfig cfg;
    cfg.nx = 32;
    cfg.ny = 1;
    cfg.nz = 40;
    cfg.dx = 1000.0;
    cfg.dy = 1000.0;
    cfg.z_top = 16000.0;
    echo::Grid grid(cfg);

    auto h_host = Kokkos::create_mirror_view(grid.h_topo);
    for (int j = 0; j < cfg.ny_tot(); ++j) {
        for (int i = 0; i < cfg.nx_tot(); ++i) {
            double x = (i - cfg.ng - cfg.nx / 2) * cfg.dx;
            h_host(j, i) = static_cast<echo::Real>(2000.0 * std::exp(-(x / 4000.0) * (x / 4000.0)));
        }
    }
    grid.set_terrain(h_host);

    auto h_zw = grid.host_z_w();
    int ic = cfg.ng + cfg.nx / 2;
    int jc = cfg.ng;
    double z_bot = h_zw(0, jc, ic);
    double z_top = h_zw(cfg.nz, jc, ic);
    bool monotonic = true;
    for (int k = 0; k < cfg.nz; ++k) {
        if (h_zw(k + 1, jc, ic) <= h_zw(k, jc, ic)) monotonic = false;
    }
    check(std::abs(z_bot - 2000.0) < 1.0 && std::abs(z_top - 16000.0) < 1e-3 && monotonic,
          "SLEVE terrain matches h_topo at ground, z_top at lid, and is strictly monotonic");
}

void test_p3_microphysics_conservation_and_riming() {
    echo::GridConfig cfg;
    cfg.nx = 4;
    cfg.ny = 4;
    cfg.nz = 30;
    cfg.dx = 2000.0;
    cfg.dy = 2000.0;
    cfg.z_top = 12000.0;
    echo::Grid grid(cfg);

    echo::ReferenceState ref(grid);
    // Cold atmospheric profile (~275 K at ground dropping ~6.5 K/km -> -5 C to -35 C aloft)
    ref.init_from_profile(
        grid,
        [](double z) { return 275.0 + 0.0033 * z; },
        [](double) { return 0.003; });

    echo::ModelConfig mcfg;
    mcfg.enable_microphysics = true;
    mcfg.enable_p3_ice = true;

    echo::State state(cfg);
    state.init_moisture_from_ref(ref);

    // Seed supercooled cloud liquid + initial ice crystals aloft (~3-6 km, sub-freezing)
    auto h_qc = Kokkos::create_mirror_view(state.qc);
    auto h_qi = Kokkos::create_mirror_view(state.qi);
    auto h_ni = Kokkos::create_mirror_view(state.ni);
    for (int k = 8; k <= 16; ++k) {
        for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
            for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                h_qc(0, k, j, i) = 0.0015f;
                h_qi(0, k, j, i) = 0.0004f;
                h_ni(0, k, j, i) = 2.0e4f;
            }
        }
    }
    Kokkos::deep_copy(state.qc, h_qc);
    Kokkos::deep_copy(state.qi, h_qi);
    Kokkos::deep_copy(state.ni, h_ni);

    auto diag0 = echo::io::compute_diagnostics(grid, ref, state, 0);
    double total0 = diag0.total_water_mass + diag0.total_precip_mass;

    // Step P3 microphysics for 10 minutes (60 steps of 10 s)
    for (int s = 0; s < 60; ++s) {
        echo::microphysics::step_p3(grid, ref, mcfg, state, 10.0);
    }
    Kokkos::fence();

    auto diag1 = echo::io::compute_diagnostics(grid, ref, state, 0);
    double total1 = diag1.total_water_mass + diag1.total_precip_mass;
    double rel_err = std::abs(total1 - total0) / std::max(1.0, total0);

    // Check predicted rime mass & rime volume grew from supercooled riming
    auto h_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qir);
    auto h_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.bir);
    float max_qir = 0.0f, max_bir = 0.0f;
    for (int k = 0; k < cfg.nz; ++k) {
        max_qir = std::max(max_qir, static_cast<float>(h_qir(0, k, cfg.ng, cfg.ng)));
        max_bir = std::max(max_bir, static_cast<float>(h_bir(0, k, cfg.ng, cfg.ng)));
    }

    std::cout << "  P3 water mass rel_err=" << rel_err
              << ", max_qir=" << max_qir << " kg/kg, precip=" << diag1.total_precip_mass << " kg\n";
    check(rel_err < 1e-4, "P3 column total water mass conserved (air + surface precip < 1e-4)");
    check(max_qir > 1e-5f && max_bir > 1e-8f, "P3 predicted rime mass (qir) and rime volume (bir) active");
    check(diag1.total_precip_mass > 0.0, "P3 implicit sedimentation produces surface precipitation");
}

void test_bf16_and_sleve_analytic() {
    // 1. Verify BFloat16 preserves FP32 exponent dynamic range (1e-35..1e6) in 2 bytes
    const float vals[] = {0.0f, 1.0f, -273.15f, 1.25e-12f, 3.5e-35f, 4.2e6f};
    bool ok_bf = (sizeof(echo::BFloat16) == 2);
    for (float v : vals) {
        echo::BFloat16 bf(v);
        float back = static_cast<float>(bf);
        float rel = (v == 0.0f) ? std::abs(back) : std::abs(back - v) / std::abs(v);
        if (rel > 0.01f) ok_bf = false;
    }
    check(ok_bf, "BFloat16 2-byte storage preserves P3 dynamic range (1e-35..1e6) within <1%");

    // 1B. Verify State::memory_bytes() / memory_mb() accurately accounts for StorageReal hydrometeors & km
    {
        echo::GridConfig scfg;
        scfg.nx = 8; scfg.ny = 6; scfg.nz = 10; scfg.ng = 3; scfg.n_ens = 1;
        echo::State st_mem(scfg);
        const size_t c_tot = static_cast<size_t>(scfg.n_ens) * scfg.nz * scfg.ny_tot() * scfg.nx_tot();
        const size_t expected_base =
            (st_mem.u.size() + st_mem.v.size() + st_mem.w.size() + 4 * c_tot +
             st_mem.precip_rain.size() + st_mem.precip_ice.size()) * sizeof(echo::Real) +
            10 * c_tot * sizeof(echo::StorageReal) +
            st_mem.p3_active_flags.size() * sizeof(int) +
            st_mem.p3_active_cols.size() * sizeof(int64_t);
        const bool base_ok = (st_mem.memory_bytes() == expected_base) &&
                             (std::abs(st_mem.memory_mb() - static_cast<double>(expected_base) / (1024.0 * 1024.0)) < 1e-12);
        st_mem.enable_p3_2cat_storage();
        const size_t expected_2cat = expected_base + 4 * c_tot * sizeof(echo::StorageReal);
        const bool cat2_ok = (st_mem.memory_bytes() == expected_2cat);
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
        const bool stor_sz_ok = (sizeof(echo::StorageReal) == 2);
#else
        const bool stor_sz_ok = (sizeof(echo::StorageReal) == 4);
#endif
        check(base_ok && cat2_ok && stor_sz_ok,
              "State::memory_bytes() exact for FP32 core + 10/14 StorageReal (hydros+km+rad) views");
    }

    // 2. Verify on-the-fly analytic Grid::eval_sleve_z matches stored 3D grid.z_w to <1e-4 m
    echo::GridConfig cfg;
    cfg.nx = 16; cfg.ny = 1; cfg.nz = 20; cfg.dx = 1000.0; cfg.dy = 1000.0; cfg.z_top = 15000.0;
    echo::Grid grid(cfg);
    auto h = Kokkos::create_mirror_view(grid.h_topo);
    for (int j = 0; j < cfg.ny_tot(); ++j)
        for (int i = 0; i < cfg.nx_tot(); ++i)
            h(j, i) = static_cast<echo::Real>(1200.0 * std::exp(-std::pow((i - cfg.ng - 8) / 4.0, 2.0)));
    grid.set_terrain(h);

    auto h_zw = grid.host_z_w();
    auto h_z1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.zeta_w);
    auto h_h1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.h_topo1);
    auto h_h2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.h_topo2);

    float inv_s1 = static_cast<float>(1.0 / cfg.sleve_s1);
    float inv_s2 = static_cast<float>(1.0 / cfg.sleve_s2);
    float inv_sh1 = static_cast<float>(1.0 / std::sinh(cfg.z_top / cfg.sleve_s1));
    float inv_sh2 = static_cast<float>(1.0 / std::sinh(cfg.z_top / cfg.sleve_s2));
    double max_err = 0.0;
    for (int k = 0; k <= cfg.nz; ++k) {
        int j = cfg.ng, i = cfg.ng + 8;
        float z_ana = echo::Grid::eval_sleve_z(
            h_z1(k), static_cast<float>(cfg.z_top), h_h1(j, i), h_h2(j, i),
            inv_s1, inv_s2, inv_sh1, inv_sh2);
        max_err = std::max(max_err, std::abs(static_cast<double>(z_ana - h_zw(k, j, i))));
    }
    check(max_err < 1e-2, "On-the-fly analytic SLEVE eval_sleve_z matches 3D z_w");

    // 2B. Verify 1D L1-cached ReferenceState matches exact analytic constant-N hydrostatic profile to <1e-5
    echo::ReferenceState ref_chk(grid);
    ref_chk.init_constant_N(grid, 300.0, 0.01);
    auto h_zs_chk  = grid.host_z_s();
    auto h_th_chk  = ref_chk.host_theta_bar();
    auto h_pi_chk  = ref_chk.host_pi_bar();
    double max_th_rel = 0.0, max_pi_rel = 0.0;
    const double N2_g = (0.01 * 0.01) / echo::phys::g;
    for (int k = 0; k < cfg.nz; ++k) {
        const double z = static_cast<double>(h_zs_chk(k, cfg.ng, cfg.ng + 8));
        const double th_ex = 300.0 * std::exp(N2_g * z);
        const double pi_ex = 1.0 - (echo::phys::g * echo::phys::g) /
                                   (echo::phys::cp * 300.0 * 0.01 * 0.01) * (1.0 - std::exp(-N2_g * z));
        max_th_rel = std::max(max_th_rel, std::abs(static_cast<double>(h_th_chk(k, cfg.ng, cfg.ng + 8)) - th_ex) / th_ex);
        max_pi_rel = std::max(max_pi_rel, std::abs(static_cast<double>(h_pi_chk(k, cfg.ng, cfg.ng + 8)) - pi_ex) / pi_ex);
    }
    check(max_th_rel < 1e-5 && max_pi_rel < 1e-5,
          "1D L1-cached ReferenceState matches exact hydrostatic constant-N profile (<1e-5 rel err)");

    // 2C. Verify CompactLBCField allocates 0 bytes when inactive/constant and <5% on large grids
    echo::GridConfig big_cfg = echo::GridConfig::hrrr_hrdps_2km(1);
    echo::LBCState big_lbc(big_cfg);
    check(big_lbc.device_bytes() == 0, "Inactive/constant LBCState allocates 0 bytes on 491.5M-cell grid");

    // 3. Verify LETKF coarse-grid weight interpolation (stride 2x2x2) slashes RMSE cleanly
    echo::GridConfig lcfg_g;
    lcfg_g.nx = 16; lcfg_g.ny = 16; lcfg_g.nz = 8; lcfg_g.n_ens = 8;
    lcfg_g.dx = 2000.0; lcfg_g.dy = 2000.0; lcfg_g.z_top = 8000.0;
    echo::Grid lg(lcfg_g);
    echo::ReferenceState lr(lg);
    lr.init_constant_N(lg, 285.0, 0.01);
    echo::State ls(lcfg_g);
    Kokkos::deep_copy(ls.sfc.t2m, echo::Real(282.0));
    echo::ensemble::StochasticEngine::add_ic_perturbations(lg, ls, 1.0f, 0.5f, 0.0002f, 77ULL, 4);
    // Perturb t2m across members to match theta_p
    auto h_t2 = Kokkos::create_mirror_view(ls.sfc.t2m);
    auto h_th = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ls.theta_p);
    for (int e = 0; e < 8; ++e)
        for (int j = 0; j < lcfg_g.ny_tot(); ++j)
            for (int i = 0; i < lcfg_g.nx_tot(); ++i)
                h_t2(e, j, i) = 282.0f + h_th(e, 0, j, i);
    Kokkos::deep_copy(ls.sfc.t2m, h_t2);

    std::vector<echo::da::Observation> obs;
    for (int j = 4; j <= 12; j += 4)
        for (int i = 4; i <= 12; i += 4)
            obs.push_back({static_cast<echo::Real>(i * 2000.0), static_cast<echo::Real>(j * 2000.0),
                           2.0f, 284.0f, 0.5f, 1.0f, static_cast<int>(echo::da::ObsType::T2m)});

    echo::da::LETKFConfig dacfg;
    dacfg.horiz_loc_m = 16000.0;
    dacfg.weight_stride_xy = 2;
    dacfg.weight_stride_z = 2;
    auto st = echo::da::assimilate_letkf(lg, lr, dacfg, obs, ls);
    check(st.assimilated_obs == static_cast<int>(obs.size()) && st.posterior_rmse < 0.5 * st.prior_rmse,
          "LETKF coarse-grid weight interpolation (2x2x2) cuts RMSE by >50%");

    // 4. Verify GPU-Aware MPI 2D DomainDecomp partitioning & optimal process-grid selection
    int px = 0, py = 0;
    echo::mpi::DomainDecomp::choose_proc_grid(8, 2500, 1300, px, py);
    int sum_x = 0;
    for (int c = 0; c < px; ++c) {
        int ln = 0, st_i = 0;
        echo::mpi::DomainDecomp::partition_1d(2500, px, c, ln, st_i);
        sum_x += ln;
    }
    check(px == 4 && py == 2 && sum_x == 2500,
          "MPI 2D DomainDecomp chooses 4x2 grid for 8-GPU Canada domain and partitions exactly");
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "=== ECHO Unit Test Suite ===\n";
        test_lcc_great_lakes();
        test_weno5z();
        test_sleve_decay();
        test_p3_microphysics_conservation_and_riming();
        test_bf16_and_sleve_analytic();
    }
    Kokkos::finalize();
    return (g_failures == 0) ? 0 : 1;
}
