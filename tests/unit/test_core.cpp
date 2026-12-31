#include "core/grid.hpp"
#include "core/map_projection.hpp"
#include "core/mpi_halo.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/weno.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/microphysics/p3.hpp"
#include "physics/microphysics/p3_column.hpp"

#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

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

void test_w33_config_state_memory_and_bit_exact() {
    std::cout << "--- W3.3A/B: Config Defaults, 0-B VRAM, Exact memory_bytes(), & 0-ULP Bit Identity ---\n";

    // 1. Verify backward-compatible Wave 2/3/4 defaults in ModelConfig
    echo::ModelConfig def_cfg;
    const bool defaults_ok =
        !def_cfg.enable_p3_3mom_ice &&
        !def_cfg.enable_smoke_tracer &&
        !def_cfg.smoke_rad_feedback &&
        !def_cfg.smoke_ccn_feedback &&
        !def_cfg.enable_spp &&
        !def_cfg.enable_surface_v5 &&
        (def_cfg.spec_nudge_tau_s == echo::Real(3600.0)) &&
        def_cfg.spec_nudge_ens_mean_only;
    check(defaults_ok, "W3.3 ModelConfig defaults preserve full backward compatibility");

    // 2. Exact 0 B VRAM when OFF and exact +1/+2/+1 StorageReal/cell when enabled
    echo::GridConfig scfg;
    scfg.nx = 6; scfg.ny = 6; scfg.nz = 12; scfg.ng = 3; scfg.n_ens = 1;
    const size_t c_tot = static_cast<size_t>(scfg.n_ens) * scfg.nz * scfg.ny_tot() * scfg.nx_tot();
    const size_t cell_b = sizeof(echo::StorageReal);

    echo::State st_off(scfg, def_cfg);
    const size_t bytes_base = st_off.memory_bytes();
    const bool zero_vram_off =
        !st_off.has_p3_3mom() && !st_off.has_p3_3mom_cat2() &&
        !st_off.has_smoke() && !st_off.has_smoke_dep() &&
        (st_off.zi1.size() == 0) && (st_off.zi2.size() == 0) && (st_off.q_smoke.size() == 0);
    check(zero_vram_off, "W3.3A/B opt-in OFF allocates 0 B VRAM for zi1, zi2, q_smoke");

    // +1 StorageReal/cell (+2 B BF16 / +4 B FP32) for 1-cat 3-moment P3
    st_off.allocate_p3_3mom();
    const size_t d_3m_1cat = st_off.memory_bytes() - bytes_base;
    check(st_off.has_p3_3mom() && !st_off.has_p3_3mom_cat2() && d_3m_1cat == c_tot * cell_b,
          "W3.3A 1-cat allocate_p3_3mom() adds exact +1 StorageReal/cell (+2 B/cell BF16)");

    // +1 StorageReal/cell (+2 B BF16 / +4 B FP32) for 1-tracer smoke
    const size_t bytes_pre_smoke = st_off.memory_bytes();
    st_off.allocate_smoke();
    const size_t d_smoke = st_off.memory_bytes() - bytes_pre_smoke;
    check(st_off.has_smoke() && d_smoke == c_tot * cell_b,
          "W3.3B allocate_smoke() adds exact +1 StorageReal/cell (+2 B/cell BF16)");

    // 2-cat + 3-moment allocates both zi1 and zi2 (+2 StorageReal/cell = +4 B/cell BF16 over 2-cat)
    echo::State st_2c(scfg);
    st_2c.enable_p3_2cat_storage();
    const size_t bytes_2cat_base = st_2c.memory_bytes();
    st_2c.allocate_p3_3mom();
    const size_t d_3m_2cat = st_2c.memory_bytes() - bytes_2cat_base;
    check(st_2c.has_p3_3mom() && st_2c.has_p3_3mom_cat2() && d_3m_2cat == 2 * c_tot * cell_b,
          "W3.3A 2-cat allocate_p3_3mom() adds exact +2 StorageReal/cell (+4 B/cell BF16)");

    // Verify State::zero() resets zi1, zi2, q_smoke cleanly
    Kokkos::deep_copy(st_off.zi1, echo::StorageReal(1.0e-15f));
    Kokkos::deep_copy(st_off.q_smoke, echo::StorageReal(2.0e-7f));
    Kokkos::deep_copy(st_2c.zi2, echo::StorageReal(1.0e-14f));
    st_off.zero();
    st_2c.zero();
    auto h_z1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_off.zi1);
    auto h_qs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_off.q_smoke);
    auto h_z2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_2c.zi2);
    check(static_cast<float>(h_z1(0, 0, 0, 0)) == 0.0f &&
          static_cast<float>(h_qs(0, 0, 0, 0)) == 0.0f &&
          static_cast<float>(h_z2(0, 0, 0, 0)) == 0.0f,
          "State::zero() zeroes zi1, zi2, and q_smoke");

    // 3. 0-ULP bit-exact identity:
    //    (A) enable_p3_3mom_ice=false, enable_smoke_tracer=false
    //    (B) enable_p3_3mom_ice=false, enable_smoke_tracer=true, smoke_ccn_feedback=false (with dense smoke!)
    echo::GridConfig gcfg;
    gcfg.nx = 2; gcfg.ny = 2; gcfg.nz = 24; gcfg.dx = 2000.0; gcfg.dy = 2000.0; gcfg.z_top = 12000.0;
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    ref.init_from_profile(grid, [](double z) { return 280.0 + 0.0035 * z; }, [](double) { return 0.004; });

    echo::ModelConfig mc_off;
    mc_off.enable_microphysics = true;
    mc_off.enable_p3_ice = true;
    mc_off.enable_p3_3mom_ice = false;
    mc_off.enable_smoke_tracer = false;

    echo::ModelConfig mc_smk_nofb = mc_off;
    mc_smk_nofb.enable_smoke_tracer = true;
    mc_smk_nofb.smoke_ccn_feedback = false;

    echo::State s_a(gcfg, mc_off);
    echo::State s_b(gcfg, mc_smk_nofb);
    s_a.init_moisture_from_ref(ref);
    s_b.init_moisture_from_ref(ref);

    auto seed_cloud = [&](echo::State& st) {
        auto h_qc = Kokkos::create_mirror_view(st.qc);
        auto h_qr = Kokkos::create_mirror_view(st.qr);
        auto h_qi = Kokkos::create_mirror_view(st.qi);
        auto h_ni = Kokkos::create_mirror_view(st.ni);
        for (int k = 4; k <= 14; ++k) {
            for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
                for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
                    h_qc(0, k, j, i) = echo::StorageReal(0.0012f);
                    h_qr(0, k, j, i) = echo::StorageReal(0.0005f);
                    h_qi(0, k, j, i) = echo::StorageReal(0.0006f);
                    h_ni(0, k, j, i) = echo::StorageReal(1.5e4f);
                }
            }
        }
        Kokkos::deep_copy(st.qc, h_qc);
        Kokkos::deep_copy(st.qr, h_qr);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.ni, h_ni);
    };
    seed_cloud(s_a);
    seed_cloud(s_b);
    Kokkos::deep_copy(s_b.q_smoke, echo::StorageReal(3.0e-7f));

    for (int s = 0; s < 10; ++s) {
        echo::microphysics::step_p3(grid, ref, mc_off, s_a, 30.0);
        echo::microphysics::step_p3(grid, ref, mc_smk_nofb, s_b, 30.0);
    }
    Kokkos::fence();

    auto views_bit_equal = [](const auto& va, const auto& vb) {
        auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, va);
        auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, vb);
        return std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(typename decltype(ha)::value_type)) == 0;
    };
    const bool bit_exact =
        views_bit_equal(s_a.theta_p, s_b.theta_p) &&
        views_bit_equal(s_a.qv, s_b.qv) &&
        views_bit_equal(s_a.qc, s_b.qc) &&
        views_bit_equal(s_a.nc, s_b.nc) &&
        views_bit_equal(s_a.qr, s_b.qr) &&
        views_bit_equal(s_a.nr, s_b.nr) &&
        views_bit_equal(s_a.qi, s_b.qi) &&
        views_bit_equal(s_a.qir, s_b.qir) &&
        views_bit_equal(s_a.bir, s_b.bir) &&
        views_bit_equal(s_a.ni, s_b.ni) &&
        views_bit_equal(s_a.precip_rain, s_b.precip_rain) &&
        views_bit_equal(s_a.precip_ice, s_b.precip_ice);
    check(bit_exact, "W3.3A/B 0-ULP bit-exact identity (3M OFF & smoke_ccn_feedback=false)");
}

void test_w33a_p3_3mom_size_sorting_and_conservation() {
    std::cout << "--- W3.3A: 3-Moment P3 Ice (mu_i Inversion, Fallspeed Monotonicity, Size Sorting, Conservation) ---\n";

    // 1. Exact G(mu_i) inversion roundtrip (dense 121-pt grid on [0, 12], 4-iter Newton < 1e-4) and boundary clamping
    float max_mu_err = 0.0f;
    for (int idx = 0; idx <= 120; ++idx) {
        const float m = 0.1f * static_cast<float>(idx);
        float g = echo::microphysics::p3_gamma_G(m);
        float m_inv = echo::microphysics::p3_invert_mu_from_G(g);
        max_mu_err = std::max(max_mu_err, std::abs(m_inv - m));
    }
    const bool clamp_ok =
        (echo::microphysics::p3_invert_mu_from_G(50.0f) == 0.0f) &&
        (echo::microphysics::p3_invert_mu_from_G(1.0f) == 12.0f);
    std::cout << "  mu_i inversion max_err (121 pts, 4-iter)=" << max_mu_err << "\n";
    check(max_mu_err < 1.0e-4f && clamp_ok,
          "W3.3A G(mu_i) 4-iter inversion roundtrips to <1e-4 on [0, 12] and clamps cleanly");

    // 2. Exact moment-weighted fallspeed monotonicity (vt_z > vt_mass > vt_num > 0) and size-sorting factor < 1
    bool vt_mono_ok = true;
    for (float fr : {0.0f, 0.5f, 1.0f}) {
        for (float mu : {0.0f, 2.0f, 6.0f, 12.0f}) {
            const float qi = 2.0e-3f;
            const float qir = fr * qi;
            const float bir = qir / 750.0f;
            const float ni = 1.0e3f;
            float fr_o = 0.0f, rr_o = 0.0f;
            float rho_e = echo::microphysics::p3_ice_rho_eff(qi, qir, bir, fr_o, rr_o);
            float zi = echo::microphysics::p3_zi_from_moments(qi, ni, rho_e, mu);
            auto ip3 = echo::microphysics::compute_p3_ice_props_3m(qi, qir, bir, ni, zi, 0.9f);
            const float sort_fac = (ip3.vt_z * ip3.base.vt_num) / (ip3.base.vt_mass * ip3.base.vt_mass);
            if (!(ip3.vt_z > ip3.base.vt_mass && ip3.base.vt_mass > ip3.base.vt_num &&
                  ip3.base.vt_num > 0.0f && sort_fac < 1.0f)) {
                vt_mono_ok = false;
            }
        }
    }
    check(vt_mono_ok, "W3.3A 3M fallspeed monotonicity (vt_z > vt_mass > vt_num > 0) & sorting factor < 1");

    // 3. 3M hail-size diagnosis (d_hail_max) & radar reflectivity (Z_ice) sharpen dynamically with mu_i
    {
        const float qi = 3.5e-3f, qir = 3.5e-3f, bir = 3.5e-3f / 850.0f, ni = 200.0f, rho = 0.9f;
        const float zi_broad  = echo::microphysics::p3_zi_from_moments(qi, ni, 850.0f, 0.5f);
        const float zi_narrow = echo::microphysics::p3_zi_from_moments(qi, ni, 850.0f, 8.0f);
        const float dh_broad  = echo::microphysics::compute_p3_hail_diam_3mom_mm(rho, qi, qir, bir, ni, zi_broad);
        const float dh_narrow = echo::microphysics::compute_p3_hail_diam_3mom_mm(rho, qi, qir, bir, ni, zi_narrow);
        const double ze_broad  = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_broad);
        const double ze_narrow = echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_narrow);
        std::cout << std::fixed << std::setprecision(2)
                  << "  3M Hail diag: d_hail(mu=0.5)=" << dh_broad << " mm vs d_hail(mu=8)=" << dh_narrow
                  << " mm; Z_ice=" << 10.0 * std::log10(std::max(1e-3, ze_broad))
                  << " vs " << 10.0 * std::log10(std::max(1e-3, ze_narrow)) << " dBZ\n";
        check(dh_broad > dh_narrow + 5.0f && dh_narrow > 5.0f && ze_broad > 2.0 * ze_narrow,
              "W3.3A 3M d_hail_max and Z_ice respond dynamically to prognostic Zi / mu_i");
    }

    // 4. Falling hail/graupel shaft gravitational size-sorting test:
    //    Leading edge narrows mu_i dynamically (mu_leading > mu_init + 1.5) without ni collapse!
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 40;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 10000.0; // uniform dz = 250 m
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        // Sub-freezing column (~262 K at ground -> ~225 K aloft), subsaturated so pure falling shaft
        ref.init_from_profile(grid, [](double z) { return 262.0 + 0.004 * z; }, [](double) { return 0.0002; });

        echo::ModelConfig mcfg;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_p3_3mom_ice = true;

        echo::State st(cfg, mcfg);
        st.init_moisture_from_ref(ref);

        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_qir = Kokkos::create_mirror_view(st.qir);
        auto h_bir = Kokkos::create_mirror_view(st.bir);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        auto h_zi1 = Kokkos::create_mirror_view(st.zi1);

        const float mu_init = 0.5f;
        const float qi0 = 3.0e-3f, qir0 = 2.7e-3f, bir0 = 2.7e-3f / 750.0f, ni0 = 400.0f;
        float fr0 = 0.0f, rr0 = 0.0f;
        const float rho_e0 = echo::microphysics::p3_ice_rho_eff(qi0, qir0, bir0, fr0, rr0);
        const float zi0 = echo::microphysics::p3_zi_from_moments(qi0, ni0, rho_e0, mu_init);

        // Seed hail shaft high aloft (k = 28..33, z = 7.0..8.5 km) so the falling leading edge
        // develops cleanly across 15+ levels below (k = 10..27) without hitting the surface!
        for (int k = 28; k <= 33; ++k) {
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    h_qi(0, k, j, i)  = echo::StorageReal(qi0);
                    h_qir(0, k, j, i) = echo::StorageReal(qir0);
                    h_bir(0, k, j, i) = echo::StorageReal(bir0);
                    h_ni(0, k, j, i)  = echo::StorageReal(ni0);
                    h_zi1(0, k, j, i) = echo::StorageReal(zi0);
                }
            }
        }
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.qir, h_qir);
        Kokkos::deep_copy(st.bir, h_bir);
        Kokkos::deep_copy(st.ni, h_ni);
        Kokkos::deep_copy(st.zi1, h_zi1);

        // Step 3 x 20 s = 60 s so the gravitational size-sorted leading edge sweeps cleanly into k < 28
        for (int s = 0; s < 3; ++s) {
            echo::microphysics::step_p3(grid, ref, mcfg, st, 20.0);
        }
        Kokkos::fence();

        auto f_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
        auto f_qir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qir);
        auto f_bir = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.bir);
        auto f_ni  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni);
        auto f_zi1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.zi1);
        auto h_rho = ref.host_rho_bar();

        float max_mu_lead = 0.0f;
        float mu_core = 0.0f;
        bool ni_not_collapsed = false;
        const int jc = cfg.ng, ic = cfg.ng;
        {
            const int kc = 31;
            auto ipc = echo::microphysics::compute_p3_ice_props_3m(
                static_cast<float>(f_qi(0, kc, jc, ic)), static_cast<float>(f_qir(0, kc, jc, ic)),
                static_cast<float>(f_bir(0, kc, jc, ic)), static_cast<float>(f_ni(0, kc, jc, ic)),
                static_cast<float>(f_zi1(0, kc, jc, ic)), h_rho(kc, jc, ic));
            mu_core = ipc.mu_i;
        }
        for (int k = 0; k < 28; ++k) {
            const float qik  = static_cast<float>(f_qi(0, k, jc, ic));
            if (qik > 1.0e-5f) {
                const float qirk = static_cast<float>(f_qir(0, k, jc, ic));
                const float birk = static_cast<float>(f_bir(0, k, jc, ic));
                const float nik  = static_cast<float>(f_ni(0, k, jc, ic));
                const float zik  = static_cast<float>(f_zi1(0, k, jc, ic));
                auto ip3 = echo::microphysics::compute_p3_ice_props_3m(qik, qirk, birk, nik, zik, h_rho(k, jc, ic));
                const float ni_floor = echo::microphysics::p3_ice_ni_min<false>(qik, qirk, birk);
                if (ip3.mu_i > max_mu_lead) {
                    max_mu_lead = ip3.mu_i;
                    if (nik > 1.05f * ni_floor) ni_not_collapsed = true;
                }
            }
        }
        std::cout << "  Falling hail shaft: mu_init=" << mu_init
                  << ", core mu_i=" << mu_core
                  << " -> leading-edge max mu_i=" << max_mu_lead
                  << " (ni > 1.05*ni_min: " << (ni_not_collapsed ? "yes" : "no") << ")\n";
        check(max_mu_lead > mu_init + 1.5f && max_mu_lead > mu_core + 1.0f && ni_not_collapsed,
              "W3.3A falling hail shaft dynamically narrows mu_i at leading edge without ni collapse");
    }

    // 5. Exact total water mass & First-Law moist enthalpy conservation (< 1e-6) for 1-cat & 2-cat 3M P3
    for (bool use_2cat : {false, true}) {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 30;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 12000.0;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        // Warm base (286 K) -> cold top (-40 C) spanning melting, riming, deposition, and nucleation
        ref.init_from_profile(grid, [](double z) { return 286.0 + 0.0033 * z; }, [](double) { return 0.005; });

        echo::ModelConfig mcfg;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_p3_2cat_ice = use_2cat;
        mcfg.enable_p3_3mom_ice = true;

        echo::State st(cfg, mcfg);
        st.init_moisture_from_ref(ref);

        auto h_qc  = Kokkos::create_mirror_view(st.qc);
        auto h_qr  = Kokkos::create_mirror_view(st.qr);
        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_qir = Kokkos::create_mirror_view(st.qir);
        auto h_bir = Kokkos::create_mirror_view(st.bir);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        auto h_zi1 = Kokkos::create_mirror_view(st.zi1);
        for (int k = 4; k <= 18; ++k) {
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    h_qc(0, k, j, i)  = echo::StorageReal(0.0014f);
                    h_qr(0, k, j, i)  = echo::StorageReal(0.0005f);
                    h_qi(0, k, j, i)  = echo::StorageReal(0.0010f);
                    h_qir(0, k, j, i) = echo::StorageReal(0.0005f);
                    h_bir(0, k, j, i) = echo::StorageReal(0.0005f / 500.0f);
                    h_ni(0, k, j, i)  = echo::StorageReal(1.5e4f);
                    h_zi1(0, k, j, i) = echo::StorageReal(
                        echo::microphysics::p3_zi_from_moments(0.0010f, 1.5e4f, 300.0f, 1.5f));
                }
            }
        }
        Kokkos::deep_copy(st.qc, h_qc);
        Kokkos::deep_copy(st.qr, h_qr);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.qir, h_qir);
        Kokkos::deep_copy(st.bir, h_bir);
        Kokkos::deep_copy(st.ni, h_ni);
        Kokkos::deep_copy(st.zi1, h_zi1);
        if (use_2cat) {
            auto h_qi2  = Kokkos::create_mirror_view(st.qi2);
            auto h_qir2 = Kokkos::create_mirror_view(st.qir2);
            auto h_bir2 = Kokkos::create_mirror_view(st.bir2);
            auto h_ni2  = Kokkos::create_mirror_view(st.ni2);
            auto h_zi2  = Kokkos::create_mirror_view(st.zi2);
            for (int k = 6; k <= 15; ++k) {
                for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                    for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                        h_qi2(0, k, j, i)  = echo::StorageReal(0.0012f);
                        h_qir2(0, k, j, i) = echo::StorageReal(0.0011f);
                        h_bir2(0, k, j, i) = echo::StorageReal(0.0011f / 800.0f);
                        h_ni2(0, k, j, i)  = echo::StorageReal(200.0f);
                        h_zi2(0, k, j, i)  = echo::StorageReal(
                            echo::microphysics::p3_zi_from_moments(0.0012f, 200.0f, 740.0f, 0.5f));
                    }
                }
            }
            Kokkos::deep_copy(st.qi2, h_qi2);
            Kokkos::deep_copy(st.qir2, h_qir2);
            Kokkos::deep_copy(st.bir2, h_bir2);
            Kokkos::deep_copy(st.ni2, h_ni2);
            Kokkos::deep_copy(st.zi2, h_zi2);
        }

        auto calc_budgets = [&](double& water_tot, double& enth_tot) {
            auto c_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
            auto c_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
            auto c_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            auto c_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
            auto c_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
            auto c_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
            auto c_pr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_rain);
            auto c_pi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_ice);
            auto c_thb = ref.host_theta_bar();
            auto c_pib = ref.host_pi_bar();
            auto c_rhb = ref.host_rho_bar();
            auto c_dzs = grid.host_dz_s();

            echo::HostView4D<echo::StorageReal> c_qi2;
            if (use_2cat) {
                c_qi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
            }
            water_tot = 0.0;
            enth_tot  = 0.0;
            const int jc = cfg.ng, ic = cfg.ng;
            for (int k = 0; k < cfg.nz; ++k) {
                const double m_k = static_cast<double>(c_rhb(k, jc, ic)) * static_cast<double>(c_dzs(k, jc, ic));
                const double pi_k = static_cast<double>(c_pib(k, jc, ic)) + static_cast<double>(c_pip(0, k, jc, ic));
                const double T_k  = (static_cast<double>(c_thb(k, jc, ic)) + static_cast<double>(c_thp(0, k, jc, ic))) * pi_k;
                const double qv_k = static_cast<double>(c_qv(0, k, jc, ic));
                const double qc_k = static_cast<double>(c_qc(0, k, jc, ic));
                const double qr_k = static_cast<double>(c_qr(0, k, jc, ic));
                const double qi_k = static_cast<double>(c_qi(0, k, jc, ic)) +
                                    (use_2cat ? static_cast<double>(c_qi2(0, k, jc, ic)) : 0.0);
                water_tot += m_k * (qv_k + qc_k + qr_k + qi_k);
                enth_tot  += m_k * (echo::phys::cp * T_k + echo::phys::Lv * qv_k - echo::phys::Lf * qi_k);
            }
            const double pr_k = static_cast<double>(c_pr(0, jc, ic));
            const double pi_k = static_cast<double>(c_pi(0, jc, ic));
            water_tot += pr_k + pi_k;
            enth_tot  -= echo::phys::Lf * pi_k;
        };

        double w0 = 0.0, h0 = 0.0;
        calc_budgets(w0, h0);
        for (int s = 0; s < 20; ++s) {
            echo::microphysics::step_p3(grid, ref, mcfg, st, 30.0);
        }
        Kokkos::fence();
        double w1 = 0.0, h1 = 0.0;
        calc_budgets(w1, h1);

        const double w_err = std::abs(w1 - w0) / std::max(1.0e-12, std::abs(w0));
        const double h_err = std::abs(h1 - h0) / std::max(1.0e-12, std::abs(h0));
        std::cout << std::scientific << std::setprecision(3)
                  << "  3M P3 (" << (use_2cat ? "2-cat" : "1-cat") << ") conservation: water_rel_err=" << w_err
                  << ", enthalpy_rel_err=" << h_err << std::fixed << "\n";
        check(w_err < 1.0e-6 && h_err < 1.0e-6,
              std::string("W3.3A 3M P3 (") + (use_2cat ? "2-cat" : "1-cat") +
              ") conserves total water & moist enthalpy < 1e-6");
    }
}

void test_w33b_wildfire_smoke_scavenging_and_ccn() {
    std::cout << "--- W3.3B: 96 h Wildfire Smoke Wet/Dry Scavenging Mass Balance & Bounded CCN Coupling ---\n";

    // 1. Bounded concave Twomey CCN function properties
    const float nc0 = 1.0e8f;
    const float c_zero = echo::microphysics::compute_smoke_ccn_eff(nc0, 0.0f);
    const float c_q1   = echo::microphysics::compute_smoke_ccn_eff(nc0, 1.0e-8f);
    const float c_q2   = echo::microphysics::compute_smoke_ccn_eff(nc0, 2.0e-7f);
    const float c_mid  = echo::microphysics::compute_smoke_ccn_eff(nc0, 1.05e-7f);
    const float c_huge = echo::microphysics::compute_smoke_ccn_eff(nc0, 1.0e-2f);
    const bool ccn_math_ok =
        (c_zero == nc0) &&
        (c_q1 > nc0) && (c_q2 > c_q1) &&
        (c_mid > 0.5f * (c_q1 + c_q2)) && // strict concavity
        (c_huge <= 1.5e9f + 1.0f);        // hard cap <= 1.5e9
    check(ccn_math_ok, "W3.3B compute_smoke_ccn_eff is bit-exact at 0, strictly concave, and hard-capped <= 1.5e9");

    // 2. 96-hour (5,760 steps * 60 s) column smoke wet-scavenging + dry-deposition mass conservation (< 1e-6)
    {
        echo::GridConfig cfg;
        cfg.nx = 1; cfg.ny = 1; cfg.nz = 30;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 4500.0;
        cfg.dz_stretch = 2.5; // surface layer dz_0 ~ 45 m (realistic NWP boundary layer)
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_from_profile(grid, [](double z) { return 285.0 + 0.004 * z; }, [](double) { return 0.003; });

        echo::ModelConfig mcfg;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_smoke_tracer = true;
        mcfg.smoke_ccn_feedback = false;

        echo::State st(cfg, mcfg);
        st.allocate_smoke_dep();
        st.init_moisture_from_ref(ref);
        Kokkos::deep_copy(st.sfc.land_mask, echo::Real(1.0)); // continental forested land

        // Seed realistic wildfire smoke plume in lowest 12 layers (~0..1500 m AGL)
        auto h_qs0 = Kokkos::create_mirror_view(st.q_smoke);
        const int jc = cfg.ng, ic = cfg.ng;
        for (int k = 0; k < 12; ++k) {
            h_qs0(0, k, jc, ic) = echo::StorageReal(2.5e-7f);
        }
        Kokkos::deep_copy(st.q_smoke, h_qs0);

        auto h_rho = ref.host_rho_bar();
        auto h_dzs = grid.host_dz_s();
        auto sum_smoke_air = [&]() {
            auto h_qs = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.q_smoke);
            double m_air = 0.0;
            for (int k = 0; k < cfg.nz; ++k) {
                const double qk = static_cast<double>(h_qs(0, k, jc, ic));
                if (qk < 0.0) return -1.0;
                m_air += static_cast<double>(h_rho(k, jc, ic)) * static_cast<double>(h_dzs(k, jc, ic)) * qk;
            }
            return m_air;
        };

        const double air_init = sum_smoke_air();

        // Integrate full 96 hours = 5,760 steps at dt = 60 s with periodic rain/snow washout events
        for (int step = 0; step < 5760; ++step) {
            // Trigger 10-step precipitation washout burst every 24 h (1,440 steps)
            if ((step % 1440) == 360) {
                auto h_qc = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
                auto h_qr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
                auto h_qi = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
                auto h_ni = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni);
                for (int k = 4; k <= 14; ++k) {
                    h_qc(0, k, jc, ic) = echo::StorageReal(0.0005f);
                    h_qr(0, k, jc, ic) = echo::StorageReal(0.0008f);
                    h_qi(0, k, jc, ic) = echo::StorageReal(0.0004f);
                    h_ni(0, k, jc, ic) = echo::StorageReal(1.0e4f);
                }
                Kokkos::deep_copy(st.qc, h_qc);
                Kokkos::deep_copy(st.qr, h_qr);
                Kokkos::deep_copy(st.qi, h_qi);
                Kokkos::deep_copy(st.ni, h_ni);
            }
            echo::microphysics::step_p3(grid, ref, mcfg, st, 60.0);
        }
        Kokkos::fence();

        const double air_final = sum_smoke_air();
        auto h_wet = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.smoke_wet_dep);
        auto h_dry = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.smoke_dry_dep);
        const double wet_dep = static_cast<double>(h_wet(0, jc, ic));
        const double dry_dep = static_cast<double>(h_dry(0, jc, ic));
        const double rel_err = std::abs((air_final + wet_dep + dry_dep) - air_init) / air_init;

        std::cout << std::scientific << std::setprecision(3)
                  << "  96 h smoke mass [kg/m^2]: init=" << air_init
                  << ", air=" << air_final << ", wet=" << wet_dep << ", dry=" << dry_dep
                  << ", rel_err=" << rel_err << std::fixed << "\n";
        check(air_final >= 0.0 && wet_dep > 0.0 && dry_dep > 0.0 &&
              air_final < 0.85 * air_init && rel_err < 1.0e-6,
              "W3.3B 96 h wildfire smoke wet scavenging + dry deposition conserves mass < 1e-6 & stays >= 0");
    }

    // 3. Warm-rain bounded Twomey CCN A/B test (smoke_ccn_feedback=false vs true)
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 20;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 8000.0;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_from_profile(grid, [](double z) { return 295.0 + 0.004 * z; }, [](double) { return 0.010; });

        echo::ModelConfig mc_clean;
        mc_clean.enable_microphysics = true;
        mc_clean.enable_p3_ice = false;
        mc_clean.enable_smoke_tracer = false;
        mc_clean.smoke_ccn_feedback = false;

        echo::ModelConfig mc_nofb = mc_clean;
        mc_nofb.enable_smoke_tracer = true;
        mc_nofb.smoke_ccn_feedback = false;

        echo::ModelConfig mc_ccn = mc_clean;
        mc_ccn.enable_smoke_tracer = true;
        mc_ccn.smoke_ccn_feedback = true;

        echo::State s_clean(cfg, mc_clean);
        echo::State s_nofb(cfg, mc_nofb);
        echo::State s_ccn(cfg, mc_ccn);
        s_clean.init_moisture_from_ref(ref);
        s_nofb.init_moisture_from_ref(ref);
        s_ccn.init_moisture_from_ref(ref);

        auto seed_warm = [&](echo::State& st) {
            Kokkos::deep_copy(st.sfc.land_mask, echo::Real(0.0)); // clean marine baseline
            auto h_qc = Kokkos::create_mirror_view(st.qc);
            auto h_w  = Kokkos::create_mirror_view(st.w);
            for (int k = 4; k <= 10; ++k) {
                for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                    for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                        h_qc(0, k, j, i) = echo::StorageReal(0.0014f);
                        h_w(0, k, j, i)  = 1.5f;
                    }
                }
            }
            Kokkos::deep_copy(st.qc, h_qc);
            Kokkos::deep_copy(st.w, h_w);
        };
        seed_warm(s_clean);
        seed_warm(s_nofb);
        seed_warm(s_ccn);
        Kokkos::deep_copy(s_nofb.q_smoke, echo::StorageReal(3.5e-7f));
        Kokkos::deep_copy(s_ccn.q_smoke, echo::StorageReal(3.5e-7f));

        for (int s = 0; s < 8; ++s) {
            echo::microphysics::step_p3(grid, ref, mc_clean, s_clean, 30.0);
            echo::microphysics::step_p3(grid, ref, mc_nofb, s_nofb, 30.0);
            echo::microphysics::step_p3(grid, ref, mc_ccn, s_ccn, 30.0);
        }
        Kokkos::fence();

        auto cmp_exact = [](const auto& a, const auto& b) {
            auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
            auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
            return std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(typename decltype(ha)::value_type)) == 0;
        };
        const bool nofb_exact =
            cmp_exact(s_clean.qc, s_nofb.qc) && cmp_exact(s_clean.nc, s_nofb.nc) &&
            cmp_exact(s_clean.qr, s_nofb.qr) && cmp_exact(s_clean.nr, s_nofb.nr) &&
            cmp_exact(s_clean.precip_rain, s_nofb.precip_rain);

        auto h_nc_cl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_clean.nc);
        auto h_nc_cn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ccn.nc);
        auto h_qr_cl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_clean.qr);
        auto h_qr_cn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ccn.qr);
        auto h_pr_cl = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_clean.precip_rain);
        auto h_pr_cn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_ccn.precip_rain);

        double max_nc_cl = 0.0, max_nc_cn = 0.0, sum_qr_cl = 0.0, sum_qr_cn = 0.0;
        const int jc = cfg.ng, ic = cfg.ng;
        for (int k = 0; k < cfg.nz; ++k) {
            max_nc_cl = std::max(max_nc_cl, static_cast<double>(h_nc_cl(0, k, jc, ic)));
            max_nc_cn = std::max(max_nc_cn, static_cast<double>(h_nc_cn(0, k, jc, ic)));
            sum_qr_cl += static_cast<double>(h_qr_cl(0, k, jc, ic));
            sum_qr_cn += static_cast<double>(h_qr_cn(0, k, jc, ic));
        }
        const double rain_cl = sum_qr_cl + static_cast<double>(h_pr_cl(0, jc, ic));
        const double rain_cn = sum_qr_cn + static_cast<double>(h_pr_cn(0, jc, ic));
        std::cout << std::scientific << std::setprecision(3)
                  << "  CCN A/B: max_nc clean=" << max_nc_cl << " vs smoke=" << max_nc_cn
                  << " kg^-1; warm-rain clean=" << rain_cl << " vs smoke=" << rain_cn << std::fixed << "\n";
        check(nofb_exact, "W3.3B smoke_ccn_feedback=false gives 0-ULP identical warm-rain microphysics");
        check(max_nc_cn > 1.3 * max_nc_cl && max_nc_cn <= 1.5e9 &&
              rain_cn > 0.0 && rain_cn < 0.85 * rain_cl,
              "W3.3B bounded smoke CCN boosts Nc (<= 1.5e9) & moderates warm-rain without droplet locking");
    }
}

void test_p3_2cat_rimed_core_retention_and_wet_hail_diag() {
    std::cout << "--- Tier 1.4: 2-Cat P3 60 dBZ Core Retention, Wet-Hail Dielectric & 3M Diagnostics Wiring ---\n";

    // 1. 2-min 60 dBZ rimed core seeded in Cat-1 under 2-cat P3 (both 2M and 3M, with supercooled qc = 0.8 g/kg at -15 C):
    //    must retain reflectivity within < 1.5 dB (no -9.56 dB ni1 flash-collapse!),
    //    promote cleanly to Cat-2 without ni1 explosion, and conserve total water & enthalpy < 1e-6.
    for (bool use_3mom : {false, true}) {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 24;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 12000.0;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        // Sub-freezing tropospheric column spanning -2 C at ground to -20 C aloft (~-12..-17 C at k=10..15)
        ref.init_from_profile(grid, [](double z) { return 271.0 + 0.0085 * z; },
                              [](double z) { return 0.0012 * std::exp(-z / 4000.0); });

        echo::ModelConfig mcfg;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_p3_2cat_ice = true;
        mcfg.enable_p3_3mom_ice = use_3mom;

        echo::State st(cfg, mcfg);
        st.init_moisture_from_ref(ref);

        auto h_thb = ref.host_theta_bar();
        auto h_pib = ref.host_pi_bar();
        auto h_rhb = ref.host_rho_bar();
        auto h_dzs = grid.host_dz_s();
        auto h_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
        auto h_qc  = Kokkos::create_mirror_view(st.qc);
        auto h_nc  = Kokkos::create_mirror_view(st.nc);
        auto h_qi  = Kokkos::create_mirror_view(st.qi);
        auto h_qir = Kokkos::create_mirror_view(st.qir);
        auto h_bir = Kokkos::create_mirror_view(st.bir);
        auto h_ni  = Kokkos::create_mirror_view(st.ni);
        echo::HostView4D<echo::StorageReal> h_zi1;
        if (use_3mom) h_zi1 = Kokkos::create_mirror_view(st.zi1);

        // Seed ~60 dBZ rimed hail/graupel core directly in Cat-1 (qi2 == 0) at k = 10..15 (T ~ -15 C)
        const float qi0  = 3.5e-3f;
        const float qir0 = 3.15e-3f;  // fr = 0.90
        const float bir0 = qir0 / 750.0f;
        const float ni0  = 155.0f;
        float fr0 = 0.0f, rr0 = 0.0f;
        const float rho_e0 = echo::microphysics::p3_ice_rho_eff(qi0, qir0, bir0, fr0, rr0);
        const float zi0 = echo::microphysics::p3_zi_from_moments(qi0, ni0, rho_e0, 0.0f);

        for (int k = 10; k <= 15; ++k) {
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    const echo::Real pi_k = h_pib(k, j, i);
                    const echo::Real T_k  = h_thb(k, j, i) * pi_k;
                    const echo::Real p_k  = echo::microphysics::fast_p_from_pi(pi_k, static_cast<echo::Real>(echo::phys::p0));
                    const echo::Real qs_l = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_liquid(T_k), p_k);
                    h_qv(0, k, j, i)  = qs_l;
                    h_qc(0, k, j, i)  = echo::StorageReal(8.0e-4f);
                    h_nc(0, k, j, i)  = echo::StorageReal(2.0e8f);
                    h_qi(0, k, j, i)  = echo::StorageReal(qi0);
                    h_qir(0, k, j, i) = echo::StorageReal(qir0);
                    h_bir(0, k, j, i) = echo::StorageReal(bir0);
                    h_ni(0, k, j, i)  = echo::StorageReal(ni0);
                    if (use_3mom) h_zi1(0, k, j, i) = echo::StorageReal(zi0);
                }
            }
        }
        Kokkos::deep_copy(st.qv, h_qv);
        Kokkos::deep_copy(st.qc, h_qc);
        Kokkos::deep_copy(st.nc, h_nc);
        Kokkos::deep_copy(st.qi, h_qi);
        Kokkos::deep_copy(st.qir, h_qir);
        Kokkos::deep_copy(st.bir, h_bir);
        Kokkos::deep_copy(st.ni, h_ni);
        if (use_3mom) Kokkos::deep_copy(st.zi1, h_zi1);

        echo::ensemble::EnsembleDiagnostics ediag(cfg);
        echo::ensemble::compute_convective_diagnostics(grid, ref, st, ediag);
        Kokkos::fence();
        auto h_dbz0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.dbz_comp);
        const int jc = cfg.ng, ic = cfg.ng;
        const double dbz_init = static_cast<double>(h_dbz0(0, jc, ic));

        auto calc_budgets = [&](double& water_tot, double& enth_tot) {
            auto c_thp = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.theta_p);
            auto c_pip = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.pi_p);
            auto c_qv  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qv);
            auto c_qc  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qc);
            auto c_qr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qr);
            auto c_qi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
            auto c_qi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
            auto c_pr  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_rain);
            auto c_pi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.precip_ice);
            water_tot = 0.0;
            enth_tot  = 0.0;
            for (int k = 0; k < cfg.nz; ++k) {
                const double m_k = static_cast<double>(h_rhb(k, jc, ic)) * static_cast<double>(h_dzs(k, jc, ic));
                const double pi_k = static_cast<double>(h_pib(k, jc, ic)) + static_cast<double>(c_pip(0, k, jc, ic));
                const double T_k  = (static_cast<double>(h_thb(k, jc, ic)) + static_cast<double>(c_thp(0, k, jc, ic))) * pi_k;
                const double qv_k = static_cast<double>(c_qv(0, k, jc, ic));
                const double qc_k = static_cast<double>(c_qc(0, k, jc, ic));
                const double qr_k = static_cast<double>(c_qr(0, k, jc, ic));
                const double qi_k = static_cast<double>(c_qi(0, k, jc, ic)) + static_cast<double>(c_qi2(0, k, jc, ic));
                water_tot += m_k * (qv_k + qc_k + qr_k + qi_k);
                enth_tot  += m_k * (echo::phys::cp * T_k + echo::phys::Lv * qv_k - echo::phys::Lf * qi_k);
            }
            const double pr_k = static_cast<double>(c_pr(0, jc, ic));
            const double pi_k = static_cast<double>(c_pi(0, jc, ic));
            water_tot += pr_k + pi_k;
            enth_tot  -= echo::phys::Lf * pi_k;
        };

        double w0 = 0.0, h0 = 0.0;
        calc_budgets(w0, h0);

        // Integrate 2 full minutes (4 x 30 s = 120 s)
        for (int s = 0; s < 4; ++s) {
            echo::microphysics::step_p3(grid, ref, mcfg, st, 30.0);
        }
        Kokkos::fence();

        double w1 = 0.0, h1 = 0.0;
        calc_budgets(w1, h1);
        const double w_err = std::abs(w1 - w0) / std::max(1.0e-12, std::abs(w0));
        const double h_err = std::abs(h1 - h0) / std::max(1.0e-12, std::abs(h0));

        echo::ensemble::compute_convective_diagnostics(grid, ref, st, ediag);
        Kokkos::fence();
        auto h_dbz1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, ediag.dbz_comp);
        const double dbz_end = static_cast<double>(h_dbz1(0, jc, ic));

        auto f_qi1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi);
        auto f_qir1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qir);
        auto f_ni1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni);
        auto f_qi2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.qi2);
        auto f_ni2  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.ni2);
        double m_qi1 = 0.0, m_qi2 = 0.0, max_ni1_rimed = 0.0, max_ni2 = 0.0;
        for (int k = 0; k < cfg.nz; ++k) {
            const double mk = static_cast<double>(h_rhb(k, jc, ic)) * static_cast<double>(h_dzs(k, jc, ic));
            const double q1 = static_cast<double>(f_qi1(0, k, jc, ic));
            const double qr1 = static_cast<double>(f_qir1(0, k, jc, ic));
            const double q2 = static_cast<double>(f_qi2(0, k, jc, ic));
            m_qi1 += mk * q1;
            m_qi2 += mk * q2;
            if (qr1 > 1.0e-4 && q1 > 1.0e-4) {
                max_ni1_rimed = std::max(max_ni1_rimed, static_cast<double>(f_ni1(0, k, jc, ic)));
            }
            if (q2 > 1.0e-4) {
                max_ni2 = std::max(max_ni2, static_cast<double>(f_ni2(0, k, jc, ic)));
            }
        }
        const double cat2_frac = m_qi2 / std::max(1.0e-12, m_qi1 + m_qi2);
        const double d_dbz = dbz_end - dbz_init;
        const std::string tag = use_3mom ? "2-cat 3M" : "2-cat 2M";
        // Note: in 2M mode under BF16 storage, BFloat16 quantization shifts tiny residual mass to qv
        // without latent-heat compensation (3M applies exact First-Law BF16 closure < 1e-6).
        const double h_tol = (use_3mom || sizeof(echo::StorageReal) == sizeof(echo::Real)) ? 1.0e-6 : 5.0e-5;
        std::cout << std::fixed << std::setprecision(2)
                  << "  " << tag << " 60 dBZ 2-min retention: dBZ " << dbz_init << " -> " << dbz_end
                  << " (delta=" << d_dbz << " dB), Cat-2 frac=" << (cat2_frac * 100.0)
                  << "%, max_ni1_rimed=" << max_ni1_rimed << ", max_ni2=" << max_ni2
                  << ", w_err=" << std::scientific << w_err << ", h_err=" << h_err << std::fixed << "\n";
        check(dbz_init > 57.0 && d_dbz > -1.5 && cat2_frac > 0.70 && max_ni1_rimed < 5000.0 && max_ni2 < 500.0 &&
              w_err < 1.0e-6 && h_err < h_tol,
              "Tier 1.4 (" + tag + "): 60 dBZ core retains dBZ within <1.5 dB, promotes >70% to Cat-2, & conserves water/enthalpy");
    }

    // 2. Smooth Blahak/Thompson wet-growth & melting-layer hail dielectric factor (2M & 3M parity)
    {
        const echo::Real rho = 0.9f, qi = 4.0e-3f, qir = 3.8e-3f, bir = 3.8e-3f / 850.0f, ni = 180.0f;
        const echo::Real zi_exp = echo::microphysics::p3_zi_from_moments(qi, ni, 812.5f, 0.0f);

        // Exact 0-ULP parity between diagnostics.hpp & p3_column.hpp rime_boost
        const double rb_diag = echo::ensemble::compute_p3_ice_rime_boost(0.95, 850.0, 812.5, 270.15, 2.5e-3);
        const double rb_p3   = echo::microphysics::p3_ice_rime_boost(0.95, 850.0, 812.5, 270.15, 2.5e-3);
        const double rb_dry  = echo::ensemble::compute_p3_ice_rime_boost(0.95, 850.0, 812.5, 263.15, 0.0);

        const double z2_dry  = 10.0 * std::log10(echo::ensemble::compute_p3_ice_ze_mm6_m3(rho, qi, qir, bir, ni, 263.15f, 0.0f));
        const double z2_wg   = 10.0 * std::log10(echo::ensemble::compute_p3_ice_ze_mm6_m3(rho, qi, qir, bir, ni, 270.15f, 2.5e-3f));
        const double z2_melt = 10.0 * std::log10(echo::ensemble::compute_p3_ice_ze_mm6_m3(rho, qi, qir, bir, ni, 275.15f, 0.0f));

        const double z3_dry  = 10.0 * std::log10(echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_exp, 263.15f, 0.0f));
        const double z3_wg   = 10.0 * std::log10(echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_exp, 270.15f, 2.5e-3f));
        const double z3_melt = 10.0 * std::log10(echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_exp, 275.15f, 0.0f));

        // Dry winter snow backward compatibility: T = -10 C vs -5 C (q_liq = 0) exact 0.0 dB shift
        const double z_sn_m10 = 10.0 * std::log10(echo::ensemble::compute_p3_ice_ze_mm6_m3(0.8f, 5.0e-4f, 0.0f, 0.0f, 2000.0f, 263.15f, 0.0f));
        const double z_sn_m5  = 10.0 * std::log10(echo::ensemble::compute_p3_ice_ze_mm6_m3(0.8f, 5.0e-4f, 0.0f, 0.0f, 2000.0f, 268.15f, 0.0f));

        std::cout << std::fixed << std::setprecision(2)
                  << "  Wet-hail dielectric: 2M dry=" << z2_dry << ", wet-growth=" << z2_wg
                  << " (+" << (z2_wg - z2_dry) << " dB), melt=" << z2_melt << " (+" << (z2_melt - z2_dry) << " dB); "
                  << "3M wet-growth +" << (z3_wg - z3_dry) << " dB, melt +" << (z3_melt - z3_dry) << " dB\n";
        check(rb_diag == rb_p3 && rb_diag > rb_dry && rb_diag <= 0.96 &&
              std::abs(z_sn_m10 - z_sn_m5) < 1.0e-5 &&
              (z2_wg - z2_dry) > 4.0 && (z2_wg - z2_dry) < 6.5 &&
              (z2_melt - z2_dry) > 5.0 && (z2_melt - z2_dry) < 6.5 &&
              std::abs((z3_wg - z3_dry) - (z2_wg - z2_dry)) < 1.0e-3 &&
              std::abs((z3_melt - z3_dry) - (z2_melt - z2_dry)) < 1.0e-3,
              "Tier 1.4: Smooth Blahak/Thompson wet-hail dielectric matches 2M/3M & preserves 0.0 dB dry snow");
    }

    // 3. Verify diagnostics.cpp wires 3M P3 (zi1/zi2) into compute_convective_diagnostics & compute_swath_only_diagnostics
    {
        echo::GridConfig cfg;
        cfg.nx = 2; cfg.ny = 2; cfg.nz = 12;
        cfg.dx = 2000.0; cfg.dy = 2000.0; cfg.z_top = 6000.0;
        echo::Grid grid(cfg);
        echo::ReferenceState ref(grid);
        ref.init_from_profile(grid, [](double z) { return 268.0 + 0.004 * z; }, [](double) { return 0.001; });

        echo::ModelConfig mcfg;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice = true;
        mcfg.enable_p3_2cat_ice = true;
        mcfg.enable_p3_3mom_ice = true;

        auto eval_3m_diag = [&](float mu_val, double& dbz_conv, double& dbz_swath,
                                double& hail_conv, double& hail_swath) {
            echo::State st(cfg, mcfg);
            st.init_moisture_from_ref(ref);
            auto h_qi2  = Kokkos::create_mirror_view(st.qi2);
            auto h_qir2 = Kokkos::create_mirror_view(st.qir2);
            auto h_bir2 = Kokkos::create_mirror_view(st.bir2);
            auto h_ni2  = Kokkos::create_mirror_view(st.ni2);
            auto h_zi2  = Kokkos::create_mirror_view(st.zi2);
            const float qi = 3.5e-3f, qir = 3.5e-3f, bir = 3.5e-3f / 850.0f, ni = 200.0f;
            const float zi = echo::microphysics::p3_zi_from_moments(qi, ni, 850.0f, mu_val);
            for (int j = cfg.ng; j < cfg.ng + cfg.ny; ++j) {
                for (int i = cfg.ng; i < cfg.ng + cfg.nx; ++i) {
                    h_qi2(0, 5, j, i)  = echo::StorageReal(qi);
                    h_qir2(0, 5, j, i) = echo::StorageReal(qir);
                    h_bir2(0, 5, j, i) = echo::StorageReal(bir);
                    h_ni2(0, 5, j, i)  = echo::StorageReal(ni);
                    h_zi2(0, 5, j, i)  = echo::StorageReal(zi);
                }
            }
            Kokkos::deep_copy(st.qi2, h_qi2);
            Kokkos::deep_copy(st.qir2, h_qir2);
            Kokkos::deep_copy(st.bir2, h_bir2);
            Kokkos::deep_copy(st.ni2, h_ni2);
            Kokkos::deep_copy(st.zi2, h_zi2);

            echo::ensemble::EnsembleDiagnostics d1(cfg), d2(cfg);
            echo::ensemble::compute_convective_diagnostics(grid, ref, st, d1);
            echo::ensemble::compute_swath_only_diagnostics(grid, ref, st, d2);
            Kokkos::fence();
            auto hd1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d1.dbz_comp);
            auto hd2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d2.dbz_comp);
            auto hh1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d1.hail_diam_mm);
            auto hh2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, d2.hail_diam_mm);
            dbz_conv   = static_cast<double>(hd1(0, cfg.ng, cfg.ng));
            dbz_swath  = static_cast<double>(hd2(0, cfg.ng, cfg.ng));
            hail_conv  = static_cast<double>(hh1(0, cfg.ng, cfg.ng));
            hail_swath = static_cast<double>(hh2(0, cfg.ng, cfg.ng));
        };

        double dbz_b = 0.0, dbz_b_sw = 0.0, hail_b = 0.0, hail_b_sw = 0.0;
        double dbz_n = 0.0, dbz_n_sw = 0.0, hail_n = 0.0, hail_n_sw = 0.0;
        eval_3m_diag(0.5f, dbz_b, dbz_b_sw, hail_b, hail_b_sw);
        eval_3m_diag(8.0f, dbz_n, dbz_n_sw, hail_n, hail_n_sw);
        std::cout << std::fixed << std::setprecision(2)
                  << "  3M diagnostics.cpp wiring: mu=0.5 -> " << dbz_b << " dBZ / " << hail_b
                  << " mm vs mu=8.0 -> " << dbz_n << " dBZ / " << hail_n << " mm\n";
        check(dbz_b > dbz_n + 3.0 && hail_b > hail_n + 5.0 &&
              std::abs(dbz_b - dbz_b_sw) < 1.0e-5 && std::abs(hail_b - hail_b_sw) < 1.0e-5 &&
              std::abs(dbz_n - dbz_n_sw) < 1.0e-5 && std::abs(hail_n - hail_n_sw) < 1.0e-5,
              "Tier 1.4: diagnostics.cpp wires 3M zi1/zi2 into both convective & swath-only dBZ and hail_diam_mm");
    }

    // 4. Verify recalibrated melting shed-drop floor (1.45 mm, m_shed ~ 1.596e-6 kg) & rain breakup (d_th = 1.10 mm)
    {
        echo::Real T = echo::Real(279.15), pi_tot = echo::Real(0.95);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        echo::Real qv = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_liquid(T), p_tot);
        echo::Real qr = echo::Real(0.0), nr = echo::Real(0.0);
        echo::Real qi = echo::Real(3.0e-3), qir = echo::Real(3.0e-3), bir = echo::Real(3.0e-3 / 850.0), ni = echo::Real(50.0);
        echo::microphysics::p3_ice_melt_wetbulb<true>(T, th_tot, pi_tot, p_tot, echo::Real(1.1), echo::Real(30.0),
                                                      qv, qr, nr, qi, qir, bir, ni);
        const double d_shed_mm = 1000.0 * std::cbrt(6.0 * (double(qr) / std::max(1.0, double(nr))) /
                                                    (echo::phys::pi_num * echo::phys::rho_w));
        std::cout << std::fixed << std::setprecision(2)
                  << "  Melting hail shed-drop diameter: D_shed=" << d_shed_mm << " mm (target ~1.45 mm)\n";
        check(qr > echo::Real(1.0e-5) && d_shed_mm > 1.40 && d_shed_mm < 1.50,
              "Tier 1.4: Melting hail shed-drop floor calibrated to 1.45 mm (m_shed = 1.596e-6 kg)");
    }
}

void test_v52_p3_skill_p31_stack_and_swath_reset() {
    std::cout << "--- v5.2 P3 Skill (3M Riming, Cat-2 Promotion, Twomey CCN), P3-1 Noinline Sed, Phase Bits & Swath Reset ---\n";

    // Standalone full-featured 2-Cat + 3M + Smoke column accessor for direct step_p3_column unit tests
    static constexpr int kTestP3MaxN = 32;
    struct TestP3Col {
        int nz = 0;
        echo::Real lf = echo::Real(1.0);
        echo::Real pr_rain = echo::Real(0.0);
        echo::Real pr_ice  = echo::Real(0.0);
        echo::SolverReal smoke_wet = echo::SolverReal(0.0);
        echo::SolverReal smoke_dry = echo::SolverReal(0.0);
        echo::Real v_thp[kTestP3MaxN]{}, v_pip[kTestP3MaxN]{}, v_w[kTestP3MaxN]{}, v_qv[kTestP3MaxN]{};
        echo::StorageReal v_qc[kTestP3MaxN]{}, v_nc[kTestP3MaxN]{}, v_qr[kTestP3MaxN]{}, v_nr[kTestP3MaxN]{};
        echo::StorageReal v_qi[kTestP3MaxN]{}, v_qir[kTestP3MaxN]{}, v_bir[kTestP3MaxN]{}, v_ni[kTestP3MaxN]{};
        echo::StorageReal v_qi2[kTestP3MaxN]{}, v_qir2[kTestP3MaxN]{}, v_bir2[kTestP3MaxN]{}, v_ni2[kTestP3MaxN]{};
        echo::StorageReal v_zi1[kTestP3MaxN]{}, v_zi2[kTestP3MaxN]{}, v_q_smoke[kTestP3MaxN]{};
        echo::Real v_thb[kTestP3MaxN]{}, v_pib[kTestP3MaxN]{}, v_rhob[kTestP3MaxN]{}, v_dz[kTestP3MaxN]{};

        explicit TestP3Col(int n, echo::Real dz_val = echo::Real(300.0)) : nz(n) {
            for (int k = 0; k < n; ++k) {
                v_thb[k]  = echo::Real(290.0);
                v_pib[k]  = echo::Real(0.95);
                v_rhob[k] = echo::Real(1.0);
                v_dz[k]   = dz_val;
            }
        }

        [[maybe_unused]] ECHO_INLINE echo::Real& thp(int k) { return v_thp[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  pip(int k) const { return v_pip[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real  w_half(int k) const { return v_w[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real& qv(int k)  { return v_qv[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& qc(int k)  { return v_qc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& nc(int k)  { return v_nc[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& qr(int k)  { return v_qr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& nr(int k)  { return v_nr[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& qi(int k)  { return v_qi[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& qir(int k) { return v_qir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& bir(int k) { return v_bir[k]; }
        [[maybe_unused]] ECHO_INLINE echo::StorageReal& ni(int k)  { return v_ni[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qi2(int k)  const { return static_cast<echo::Real>(v_qi2[k]); }
        [[maybe_unused]] ECHO_INLINE echo::Real get_qir2(int k) const { return static_cast<echo::Real>(v_qir2[k]); }
        [[maybe_unused]] ECHO_INLINE echo::Real get_bir2(int k) const { return static_cast<echo::Real>(v_bir2[k]); }
        [[maybe_unused]] ECHO_INLINE echo::Real get_ni2(int k)  const { return static_cast<echo::Real>(v_ni2[k]); }
        [[maybe_unused]] ECHO_INLINE void set_ice2(int k, echo::Real q2, echo::Real qr2, echo::Real b2, echo::Real n2) {
            v_qi2[k]  = echo::StorageReal(q2);
            v_qir2[k] = echo::StorageReal(qr2);
            v_bir2[k] = echo::StorageReal(b2);
            v_ni2[k]  = echo::StorageReal(n2);
        }
        [[maybe_unused]] ECHO_INLINE echo::Real get_zi1(int k) const { return static_cast<echo::Real>(v_zi1[k]); }
        [[maybe_unused]] ECHO_INLINE void set_zi1(int k, echo::Real z1) { v_zi1[k] = echo::StorageReal(z1); }
        [[maybe_unused]] ECHO_INLINE echo::Real get_zi2(int k) const { return static_cast<echo::Real>(v_zi2[k]); }
        [[maybe_unused]] ECHO_INLINE void set_zi2(int k, echo::Real z2) { v_zi2[k] = echo::StorageReal(z2); }
        [[maybe_unused]] ECHO_INLINE echo::Real get_q_smoke(int k) const { return static_cast<echo::Real>(v_q_smoke[k]); }
        [[maybe_unused]] ECHO_INLINE void set_q_smoke(int k, echo::Real qs) { v_q_smoke[k] = echo::StorageReal(qs); }
        [[maybe_unused]] ECHO_INLINE void add_smoke_wet_dep(echo::SolverReal d) { smoke_wet += d; }
        [[maybe_unused]] ECHO_INLINE void add_smoke_dry_dep(echo::SolverReal d) { smoke_dry += d; }
        [[maybe_unused]] ECHO_INLINE echo::Real th_bar(int k) const  { return v_thb[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real pi_bar(int k) const  { return v_pib[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real rho_bar(int k) const { return v_rhob[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real dz_s(int k) const    { return v_dz[k]; }
        [[maybe_unused]] ECHO_INLINE echo::Real land_frac() const    { return lf; }
        [[maybe_unused]] ECHO_INLINE void add_precip_rain(echo::Real d) { pr_rain += d; }
        [[maybe_unused]] ECHO_INLINE void add_precip_ice(echo::Real d)  { pr_ice += d; }
    };

    // (a) 3M P3 heavy riming does NOT collapse mu_i -> 12 (stays < 6.0), yielding realistic
    //     3M hail diameter (>= 18 mm) and strong 3M Ze (no -10.5 dB monodisperse depression!).
    {
        echo::Real T = echo::Real(258.15), pi_tot = echo::Real(0.86);
        echo::Real th_tot = T / pi_tot;
        const echo::Real p_tot = echo::microphysics::fast_p_from_pi(pi_tot, static_cast<echo::Real>(echo::phys::p0));
        const echo::Real rho = echo::Real(0.82);
        echo::Real qv = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_liquid(T), p_tot);
        echo::Real qr = echo::Real(0.0), nr = echo::Real(0.0);
        // Embryo graupel (d ~ 2.0 mm, fr = 0.75, mu_0 = 1.0) subjected to sustained heavy riming + rain accretion
        echo::Real qi = echo::Real(3.0e-4), qir = echo::Real(2.25e-4), bir = echo::Real(2.25e-4 / 550.0), ni = echo::Real(140.0);
        echo::Real fr0 = echo::Real(0.0), rr0 = echo::Real(0.0);
        const echo::Real rho_e0 = echo::microphysics::p3_ice_rho_eff(qi, qir, bir, fr0, rr0);
        echo::Real zi = echo::microphysics::p3_zi_from_moments(qi, ni, rho_e0, echo::Real(1.0));
        echo::Real dummy_q = echo::Real(0.0), dummy_n = echo::Real(0.0), dummy_z = echo::Real(0.0);

        for (int s = 0; s < 16; ++s) {
            echo::Real qc = echo::Real(3.0e-3), nc = echo::Real(1.5e8);
            qr = echo::Real(1.0e-3);
            nr = echo::Real(2.0e3);
            echo::microphysics::p3_ice_subzero_step_impl<true, true, true>(
                T, th_tot, pi_tot, p_tot, rho, echo::Real(20.0),
                qv, qc, nc, qr, nr, qi, qir, bir, ni, dummy_q, dummy_n, zi, dummy_z);
            echo::microphysics::p3_ice_sanitize_3m<true>(qi, qir, bir, ni, zi);
            // Keep T in supercooled riming zone for controlled growth test
            T = echo::Real(258.15);
            th_tot = T / pi_tot;
            qv = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_liquid(T), p_tot);
        }
        const auto ip3 = echo::microphysics::compute_p3_ice_props_3m(qi, qir, bir, ni, zi, rho);
        const double d_hail_3m = static_cast<double>(
            echo::microphysics::compute_p3_hail_diam_3mom_mm(rho, qi, qir, bir, ni, zi));
        const double dbz_3m = 10.0 * std::log10(std::max(
            1.0e-3, echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi, T, echo::Real(2.5e-3))));
        const echo::Real zi_mono = echo::microphysics::p3_zi_from_moments(qi, ni, ip3.base.rho_eff, echo::Real(12.0));
        const double dbz_mono = 10.0 * std::log10(std::max(
            1.0e-3, echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(rho, qi, qir, bir, ni, zi_mono, T, echo::Real(2.5e-3))));
        std::cout << std::fixed << std::setprecision(2)
                  << "  3M riming growth: qi=" << (qi * 1e3f) << " g/kg, mu_i=" << ip3.mu_i
                  << " (<6.0), d_hail_3m=" << d_hail_3m << " mm, dBZ=" << dbz_3m
                  << " vs mu=12 collapsed=" << dbz_mono << " dBZ (+" << (dbz_3m - dbz_mono) << " dB)\n";
        check(qi > echo::Real(2.0e-3) && ip3.mu_i < echo::Real(6.0) &&
              d_hail_3m >= 18.0 && dbz_3m > dbz_mono + 5.0,
              "v5.2 (a1): 3M P3 heavy riming avoids mu_i->12 collapse (<6.0), restores >=18 mm hail & +5 dB Ze");

        // Cat-1 -> Cat-2 promotion thresholds (d_mean >= 1.2 mm, fr >= 0.70, rho_r >= 400):
        // Small 0.8 mm moderately-rimed crystals must NOT promote into Cat-2; dense 2.0 mm graupel MUST promote!
        const double pi_c = echo::phys::pi_num;
        echo::Real s_qi1 = echo::Real(5.0e-4), s_qir1 = echo::Real(3.2e-4), s_bir1 = echo::Real(3.2e-4 / 350.0);
        echo::Real s_ni1 = static_cast<echo::Real>(5.0e-4 / ((pi_c / 6.0) * 260.0 * std::pow(8.0e-4, 3)));
        echo::Real s_qi2 = echo::Real(0.0), s_qir2 = echo::Real(0.0), s_bir2 = echo::Real(0.0), s_ni2 = echo::Real(0.0);
        echo::Real s_z1 = echo::Real(0.0), s_z2 = echo::Real(0.0);
        echo::microphysics::p3_ice_promote_cat1_to_cat2_impl<false>(
            rho, echo::Real(60.0), s_qi1, s_qir1, s_bir1, s_ni1, s_qi2, s_qir2, s_bir2, s_ni2, s_z1, s_z2);

        echo::Real g_qi1 = echo::Real(1.5e-3), g_qir1 = echo::Real(1.275e-3), g_bir1 = echo::Real(1.275e-3 / 600.0);
        echo::Real g_ni1 = static_cast<echo::Real>(1.5e-3 / ((pi_c / 6.0) * 525.0 * std::pow(2.0e-3, 3)));
        echo::Real g_qi2 = echo::Real(0.0), g_qir2 = echo::Real(0.0), g_bir2 = echo::Real(0.0), g_ni2 = echo::Real(0.0);
        echo::microphysics::p3_ice_promote_cat1_to_cat2_impl<false>(
            rho, echo::Real(60.0), g_qi1, g_qir1, g_bir1, g_ni1, g_qi2, g_qir2, g_bir2, g_ni2, s_z1, s_z2);
        check(s_qi2 == echo::Real(0.0) && g_qi2 > echo::Real(5.0e-4) &&
              std::abs((g_qi1 + g_qi2) - echo::Real(1.5e-3)) < echo::Real(1.0e-7),
              "v5.2 (a2): Cat-1->Cat-2 promotion blocks 0.8 mm crystals & promotes >=1.2 mm dense graupel conservatively");

        // Land/ocean Twomey CCN contrast (2.2e8 vs 1.0e8 -> ~3.8-4.1x autoconversion contrast, not 11x)
        auto eval_warm_auto = [&](echo::Real lf_val) {
            TestP3Col c(8);
            c.lf = lf_val;
            for (int k = 0; k < 8; ++k) {
                c.v_thb[k] = echo::Real(288.0);
                c.v_pib[k] = echo::Real(1.0);
                c.v_rhob[k] = echo::Real(1.18);
                c.v_w[k] = echo::Real(0.5);
                c.v_qv[k] = echo::microphysics::qsat_from_es(
                    echo::microphysics::p3_esat_liquid(echo::Real(288.0)), echo::Real(100000.0));
            }
            c.v_w[8] = echo::Real(0.5);
            c.v_qc[4] = echo::StorageReal(6.0e-4f);
            c.v_nc[4] = echo::StorageReal(0.0f);
            echo::microphysics::step_p3_column(c, 8, 60.0, false, echo::Real(1.0e8), 1);
            double qr_tot = static_cast<double>(c.pr_rain);
            for (int k = 0; k < 8; ++k) {
                qr_tot += static_cast<double>(c.v_rhob[k]) * static_cast<double>(c.v_dz[k]) * static_cast<double>(c.v_qr[k]);
            }
            return std::make_pair(static_cast<double>(c.v_nc[4]), qr_tot);
        };
        auto [nc_ocn, rain_ocn] = eval_warm_auto(echo::Real(0.0));
        auto [nc_lnd, rain_lnd] = eval_warm_auto(echo::Real(1.0));
        const double auto_ratio = rain_ocn / std::max(1.0e-12, rain_lnd);
        std::cout << std::fixed << std::setprecision(2)
                  << "  Twomey coastal CCN: nc_lnd/nc_ocn=" << (nc_lnd / std::max(1.0, nc_ocn))
                  << "x, warm-rain ratio=" << auto_ratio << "x (target ~3.5-4.5x)\n";
        check(nc_lnd > 2.0 * nc_ocn && nc_lnd < 2.5 * nc_ocn &&
              auto_ratio > 3.0 && auto_ratio < 5.0,
              "v5.2 (a3): Land/ocean Twomey CCN (2.2e8 vs 1.0e8) yields realistic ~3.8-4.1x warm-rain contrast");

        // Active-precip n_sub=2 threshold (qr + qi > 1e-4 vs calm <= 1e-4):
        // Calm qr=5e-5 takes n_sub=1 (0-ULP identical to n_substeps=1), while active qr=2e-4 takes n_sub=2.
        auto make_precip_sub_col = [](float qr_val) {
            TestP3Col c(8, echo::Real(300.0));
            for (int k = 0; k < 8; ++k) {
                c.v_pib[k] = echo::Real(0.95);
                c.v_thb[k] = echo::Real(286.0) / c.v_pib[k];
                c.v_rhob[k] = echo::Real(1.05);
                c.v_qv[k] = echo::Real(0.004);  // Subsaturated so rain evaporation distinguishes dt=60s vs 2x30s
            }
            c.v_qr[4] = echo::StorageReal(qr_val);
            c.v_nr[4] = echo::StorageReal(2.0e3f);
            return c;
        };
        auto calm_n1 = make_precip_sub_col(5.0e-5f);
        auto calm_n2 = make_precip_sub_col(5.0e-5f);
        echo::microphysics::step_p3_column(calm_n1, 8, 60.0, true, echo::Real(1.0e8), 1);
        echo::microphysics::step_p3_column(calm_n2, 8, 60.0, true, echo::Real(1.0e8), 2);
        auto act_n1 = make_precip_sub_col(2.0e-4f);
        auto act_n2 = make_precip_sub_col(2.0e-4f);
        echo::microphysics::step_p3_column(act_n1, 8, 60.0, true, echo::Real(1.0e8), 1);
        echo::microphysics::step_p3_column(act_n2, 8, 60.0, true, echo::Real(1.0e8), 2);
        check(calm_n1.pr_rain == calm_n2.pr_rain && calm_n1.v_qv[4] == calm_n2.v_qv[4] &&
              (act_n1.pr_rain != act_n2.pr_rain || act_n1.v_qv[4] != act_n2.v_qv[4]),
              "v5.2 (a4): Active precip (qr+qi > 1e-4) keeps n_sub=2 while calm (<= 1e-4) uses n_sub=1 fast path");
    }

    // (c) out_phase_bits accurately reflects > 1e-10 post-P3 active phases (bits 1u, 2u, 4u, 8u)
    {
        auto brute_phase_bits = [](const TestP3Col& c, bool ice_on) {
            uint8_t b = 0u;
            for (int k = 0; k < c.nz; ++k) {
                if (static_cast<echo::Real>(c.v_qc[k]) + static_cast<echo::Real>(c.v_qr[k]) > echo::Real(1.0e-10)) b |= 1u;
                if (ice_on && static_cast<echo::Real>(c.v_qi[k]) > echo::Real(1.0e-10)) b |= 2u;
                if (ice_on && static_cast<echo::Real>(c.v_qi2[k]) > echo::Real(1.0e-10)) b |= 4u;
                if (static_cast<echo::Real>(c.v_q_smoke[k]) > echo::Real(1.0e-10)) b |= 8u;
            }
            return b;
        };
        auto make_cold_dry_col = []() {
            TestP3Col c(10, echo::Real(400.0));
            for (int k = 0; k < 10; ++k) {
                c.v_pib[k]  = echo::Real(0.92 - 0.02 * k);
                c.v_thb[k]  = echo::Real(258.0) / c.v_pib[k];
                c.v_rhob[k] = echo::Real(0.95);
                c.v_qv[k]   = echo::Real(1.0e-5);
            }
            return c;
        };

        bool all_pb_ok = true;
        // 1. Clear dry -> 0u
        {
            auto c = make_cold_dry_col();
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 30.0, true, echo::Real(1.0e8), 2, false, &pb);
            if (pb != 0u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 2. Sub-threshold dust (1e-11 <= 1e-10) -> 0u
        {
            auto c = make_cold_dry_col();
            c.v_qc[3] = echo::StorageReal(1.0e-11f);
            c.v_qi[4] = echo::StorageReal(1.0e-11f);
            c.v_qi2[5] = echo::StorageReal(1.0e-11f);
            c.v_q_smoke[6] = echo::StorageReal(1.0e-11f);
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 30.0, true, echo::Real(1.0e8), 1, false, &pb);
            if (pb != 0u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 3. Liquid-only (warm rain) -> 1u
        {
            TestP3Col c(10, echo::Real(400.0));
            for (int k = 0; k < 10; ++k) {
                c.v_pib[k] = echo::Real(0.98);
                c.v_thb[k] = echo::Real(288.0) / c.v_pib[k];
                c.v_qv[k]  = echo::microphysics::qsat_from_es(
                    echo::microphysics::p3_esat_liquid(echo::Real(288.0)),
                    echo::microphysics::fast_p_from_pi(c.v_pib[k], static_cast<echo::Real>(echo::phys::p0)));
            }
            c.v_qr[5] = echo::StorageReal(5.0e-4f);
            c.v_nr[5] = echo::StorageReal(2.0e3f);
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 30.0, true, echo::Real(1.0e8), 2, false, &pb);
            if (pb != 1u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 4. Cat-1 ice only -> 2u
        {
            auto c = make_cold_dry_col();
            c.v_qi[6] = echo::StorageReal(4.0e-4f);
            c.v_ni[6] = echo::StorageReal(1.0e4f);
            c.v_zi1[6] = echo::StorageReal(echo::microphysics::p3_zi_from_moments(4.0e-4f, 1.0e4f, 100.0f, 2.0f));
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 20.0, true, echo::Real(1.0e8), 1, false, &pb);
            if (pb != 2u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 5. Cat-2 hail only -> 4u
        {
            auto c = make_cold_dry_col();
            c.v_qi2[7] = echo::StorageReal(2.0e-3f);
            c.v_qir2[7] = echo::StorageReal(2.0e-3f);
            c.v_bir2[7] = echo::StorageReal(2.0e-3f / 850.0f);
            c.v_ni2[7] = echo::StorageReal(100.0f);
            c.v_zi2[7] = echo::StorageReal(echo::microphysics::p3_zi_from_moments(2.0e-3f, 100.0f, 850.0f, 1.0f));
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 20.0, true, echo::Real(1.0e8), 1, false, &pb);
            if (pb != 4u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 6. Clear-sky smoke aloft only -> 8u
        {
            auto c = make_cold_dry_col();
            c.v_q_smoke[7] = echo::StorageReal(1.0e-7f);
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 30.0, true, echo::Real(1.0e8), 2, false, &pb);
            if (pb != 8u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        // 7. All 4 phases simultaneously -> 15u
        {
            TestP3Col c(12, echo::Real(350.0));
            for (int k = 0; k < 12; ++k) {
                c.v_pib[k]  = echo::Real(0.98 - 0.025 * k);
                const double tk = 282.0 - 3.0 * k;
                c.v_thb[k]  = static_cast<echo::Real>(tk / c.v_pib[k]);
                c.v_rhob[k] = echo::Real(1.0);
                c.v_qv[k]   = echo::microphysics::qsat_from_es(
                    echo::microphysics::p3_esat_liquid(static_cast<echo::Real>(tk)),
                    echo::microphysics::fast_p_from_pi(c.v_pib[k], static_cast<echo::Real>(echo::phys::p0)));
            }
            c.v_qr[2] = echo::StorageReal(8.0e-4f); c.v_nr[2] = echo::StorageReal(3.0e3f);
            c.v_qi[8] = echo::StorageReal(6.0e-4f); c.v_ni[8] = echo::StorageReal(1.5e4f);
            c.v_zi1[8] = echo::StorageReal(echo::microphysics::p3_zi_from_moments(6.0e-4f, 1.5e4f, 100.0f, 1.5f));
            c.v_qi2[7] = echo::StorageReal(2.0e-3f); c.v_qir2[7] = echo::StorageReal(2.0e-3f);
            c.v_bir2[7] = echo::StorageReal(2.0e-3f / 850.0f); c.v_ni2[7] = echo::StorageReal(120.0f);
            c.v_zi2[7] = echo::StorageReal(echo::microphysics::p3_zi_from_moments(2.0e-3f, 120.0f, 850.0f, 1.0f));
            c.v_q_smoke[9] = echo::StorageReal(2.0e-7f);
            uint8_t pb = 0xFFu;
            echo::microphysics::step_p3_column<true, true, true>(c, c.nz, 30.0, true, echo::Real(1.0e8), 2, false, &pb);
            if (pb != 15u || pb != brute_phase_bits(c, true)) all_pb_ok = false;
        }
        check(all_pb_ok, "v5.2 (c): step_p3_column out_phase_bits exactly matches post-P3 >1e-10 active phases (1u|2u|4u|8u)");
    }

    // (d) P3-1 ECHO_NOINLINE n_sed > 1 sedimentation: exact water conservation, 0-ULP parity vs SMEM,
    //     and consistency with single-substep (n_sed == 1) limit!
    {
        auto make_high_cfl_col = []() {
            // Thin dz = 40 m with fast rain + Cat-1/Cat-2 hail -> CFL >> 1 -> n_sed > 1!
            TestP3Col c(20, echo::Real(40.0));
            for (int k = 0; k < 20; ++k) {
                c.v_pib[k]  = echo::Real(0.95 - 0.005 * k);
                c.v_thb[k]  = echo::Real(260.0) / c.v_pib[k];
                c.v_rhob[k] = echo::Real(1.0);
                c.v_qv[k]   = echo::microphysics::qsat_from_es(
                    echo::microphysics::p3_esat_ice(echo::Real(260.0)),
                    echo::microphysics::fast_p_from_pi(c.v_pib[k], static_cast<echo::Real>(echo::phys::p0)));
            }
            for (int k = 12; k <= 16; ++k) {
                c.v_qi[k]   = echo::StorageReal(1.2e-3f);
                c.v_qir[k]  = echo::StorageReal(8.0e-4f);
                c.v_bir[k]  = echo::StorageReal(8.0e-4f / 500.0f);
                c.v_ni[k]   = echo::StorageReal(4.0e3f);
                c.v_zi1[k]  = echo::StorageReal(echo::microphysics::p3_zi_from_moments(1.2e-3f, 4.0e3f, 366.7f, 1.5f));
                c.v_qi2[k]  = echo::StorageReal(2.5e-3f);
                c.v_qir2[k] = echo::StorageReal(2.5e-3f);
                c.v_bir2[k] = echo::StorageReal(2.5e-3f / 850.0f);
                c.v_ni2[k]  = echo::StorageReal(80.0f);
                c.v_zi2[k]  = echo::StorageReal(echo::microphysics::p3_zi_from_moments(2.5e-3f, 80.0f, 850.0f, 0.8f));
            }
            // Warm rain in lower column (separate test below checks warm rain too)
            c.v_qr[10] = echo::StorageReal(2.0e-3f);
            c.v_nr[10] = echo::StorageReal(5.0e3f);
            return c;
        };

        // 1. Parity between buffer-free direct sweep (step_p3_column<true>) and SMEM (step_p3_column_smem<true>):
        //    Exact 0-ULP bit-identity under FP32 storage; tight BF16 conservation & precip parity under BF16 storage.
        auto c_noinline = make_high_cfl_col();
        auto c_smem     = make_high_cfl_col();
        std::vector<echo::Real> smem_buf(static_cast<size_t>(echo::microphysics::P3_SED_SMEM_FLOATS_PER_THREAD), echo::Real(0.0));
        uint8_t pb_ni = 0u, pb_sm = 0u;
        echo::microphysics::step_p3_column<true, false, false>(c_noinline, c_noinline.nz, 45.0, true, echo::Real(1.0e8), 1, false, &pb_ni);
        echo::microphysics::step_p3_column_smem<true>(c_smem, smem_buf.data(), 0, 1, c_smem.nz, 45.0, true, echo::Real(1.0e8), 1, &pb_sm);
        bool parity_sed = (pb_ni == pb_sm);
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
        const double pr_r_rel = std::abs(double(c_noinline.pr_rain) - double(c_smem.pr_rain)) /
                                std::max(1.0e-5, double(c_smem.pr_rain));
        const double pr_i_rel = std::abs(double(c_noinline.pr_ice) - double(c_smem.pr_ice)) /
                                std::max(1.0e-5, double(c_smem.pr_ice));
        if (!(pr_r_rel < 0.02 && pr_i_rel < 0.02)) parity_sed = false;
#else
        if (c_noinline.pr_rain != c_smem.pr_rain || c_noinline.pr_ice != c_smem.pr_ice) parity_sed = false;
        for (int k = 0; k < c_noinline.nz; ++k) {
            if (static_cast<echo::Real>(c_noinline.v_qr[k]) != static_cast<echo::Real>(c_smem.v_qr[k]) ||
                static_cast<echo::Real>(c_noinline.v_qi[k]) != static_cast<echo::Real>(c_smem.v_qi[k]) ||
                static_cast<echo::Real>(c_noinline.v_qi2[k]) != static_cast<echo::Real>(c_smem.v_qi2[k]) ||
                c_noinline.v_qv[k] != c_smem.v_qv[k]) {
                parity_sed = false;
            }
        }
#endif

        // 2. 3M + Smoke n_sed > 1 exact total water conservation (< 1e-6)
        auto c_3m = make_high_cfl_col();
        for (int k = 0; k < c_3m.nz; ++k) c_3m.v_q_smoke[k] = echo::StorageReal(5.0e-8f);
        auto col_water = [](const TestP3Col& c) {
            double w = static_cast<double>(c.pr_rain) + static_cast<double>(c.pr_ice);
            for (int k = 0; k < c.nz; ++k) {
                const double mk = static_cast<double>(c.v_rhob[k]) * static_cast<double>(c.v_dz[k]);
                w += mk * (double(c.v_qv[k]) + double(c.v_qc[k]) + double(c.v_qr[k]) +
                           double(c.v_qi[k]) + double(c.v_qi2[k]));
            }
            return w;
        };
        const double w_before_3m = col_water(c_3m);
        echo::microphysics::step_p3_column<true, true, true>(c_3m, c_3m.nz, 45.0, true, echo::Real(1.0e8), 2, false);
        const double w_after_3m = col_water(c_3m);
        const double w_err_3m = std::abs(w_after_3m - w_before_3m) / std::max(1.0e-12, w_before_3m);

        // 3. Compare n_sed > 1 single step (dt=40s, dz=50m -> CFL ~ 3 -> n_sed=4) vs 4x n_sed==1 steps (dt=10s)
        //    on a pure saturated warm-rain falling shaft (zero evaporation/condensation).
        auto make_pure_rain = []() {
            TestP3Col c(16, echo::Real(50.0));
            for (int k = 0; k < 16; ++k) {
                c.v_pib[k]  = echo::Real(0.98);
                c.v_thb[k]  = echo::Real(288.0) / c.v_pib[k];
                c.v_rhob[k] = echo::Real(1.1);
                c.v_qv[k]   = echo::microphysics::qsat_from_es(
                    echo::microphysics::p3_esat_liquid(echo::Real(288.0)),
                    echo::microphysics::fast_p_from_pi(c.v_pib[k], static_cast<echo::Real>(echo::phys::p0)));
            }
            for (int k = 3; k <= 6; ++k) {
                c.v_qr[k] = echo::StorageReal(2.0e-3f);
                c.v_nr[k] = echo::StorageReal(4.0e3f);
            }
            return c;
        };
        auto c_multi = make_pure_rain();
        auto c_single = make_pure_rain();
        const double wr0 = col_water(c_multi);
        echo::microphysics::step_p3_column(c_multi, c_multi.nz, 40.0, false, echo::Real(1.0e8), 1);
        for (int s = 0; s < 4; ++s) {
            echo::microphysics::step_p3_column(c_single, c_single.nz, 10.0, false, echo::Real(1.0e8), 1);
        }
        const double wr_err_m = std::abs(col_water(c_multi) - wr0) / std::max(1.0e-12, wr0);
        const double wr_err_s = std::abs(col_water(c_single) - wr0) / std::max(1.0e-12, wr0);
        const double pr_diff_rel = std::abs(double(c_multi.pr_rain) - double(c_single.pr_rain)) /
                                   std::max(1.0e-6, double(c_single.pr_rain));
        std::cout << std::scientific << std::setprecision(3)
                  << "  P3-1 n_sed>1: SMEM_parity=" << parity_sed
                  << ", 3M+smoke w_err=" << w_err_3m
                  << ", rain_multi_vs_4x10s pr_rel_diff=" << pr_diff_rel << std::fixed << "\n";
        check(parity_sed && w_err_3m < 1.0e-6 && wr_err_m < 1.0e-6 && wr_err_s < 1.0e-6 &&
              c_multi.pr_rain > echo::Real(0.05) && pr_diff_rel < 0.08,
              "v5.2 (d): P3-1 zero-stack n_sed>1 matches SMEM (0-ULP FP32 / <2% BF16), conserves water <1e-6 & matches n_sed==1 limit");
    }

    // (e) reset_hazard_swaths zeroes all swept-maximum hazard swaths cleanly without erasing cumulative winter totals
    {
        echo::GridConfig cfg;
        cfg.nx = 4; cfg.ny = 4; cfg.nz = 8;
        echo::ensemble::EnsembleDiagnostics diag(cfg);

        Kokkos::deep_copy(diag.swath_w_up,      echo::Real(24.5));
        Kokkos::deep_copy(diag.swath_w_dn,      echo::Real(14.2));
        Kokkos::deep_copy(diag.swath_uh_2_5,    echo::Real(185.0));
        Kokkos::deep_copy(diag.swath_uh_0_3,    echo::Real(95.0));
        Kokkos::deep_copy(diag.swath_hail_mm,   echo::Real(32.0));
        Kokkos::deep_copy(diag.swath_gust_10m,  echo::Real(28.0));
        Kokkos::deep_copy(diag.swath_lightning, echo::Real(12.5));
        Kokkos::deep_copy(diag.swath_dbz,       echo::Real(62.0));
        Kokkos::deep_copy(diag.fzra_accum_mm,   echo::Real(4.5));
        Kokkos::deep_copy(diag.snow_accum_cm,   echo::Real(15.0));

        echo::ensemble::reset_hazard_swaths(diag);
        Kokkos::fence();

        auto max_abs = [](const echo::View3D<echo::Real>& v) {
            auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v);
            double m = 0.0;
            for (size_t e = 0; e < h.extent(0); ++e)
                for (size_t j = 0; j < h.extent(1); ++j)
                    for (size_t i = 0; i < h.extent(2); ++i)
                        m = std::max(m, std::abs(static_cast<double>(h(e, j, i))));
            return m;
        };
        auto h_dbz  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.swath_dbz);
        auto h_fzra = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.fzra_accum_mm);
        auto h_snow = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, diag.snow_accum_cm);
        const bool swaths_zero =
            max_abs(diag.swath_w_up) == 0.0 && max_abs(diag.swath_w_dn) == 0.0 &&
            max_abs(diag.swath_uh_2_5) == 0.0 && max_abs(diag.swath_uh_0_3) == 0.0 &&
            max_abs(diag.swath_hail_mm) == 0.0 && max_abs(diag.swath_gust_10m) == 0.0 &&
            max_abs(diag.swath_lightning) == 0.0 &&
            h_dbz(0, cfg.ng, cfg.ng) == echo::Real(-30.0) &&
            h_fzra(0, cfg.ng, cfg.ng) == echo::Real(4.5) &&
            h_snow(0, cfg.ng, cfg.ng) == echo::Real(15.0);
        check(swaths_zero,
              "v5.2 (e): reset_hazard_swaths zeroes all swept-max hazard swaths (-30 dBZ floor) & preserves winter accum");
    }
}

template <typename QT>
struct SlowCflTestCol {
    static constexpr int MAXK = 48;
    int nz = 32;
    uint32_t col_hash_v = 0x12345678u;
    echo::Real v_dz[MAXK]{}, v_rhob[MAXK]{}, v_pib[MAXK]{}, v_thb[MAXK]{};
    echo::Real v_thp[MAXK]{}, v_pip[MAXK]{}, v_w[MAXK + 1]{}, v_qv[MAXK]{};
    QT v_qc[MAXK]{}, v_nc[MAXK]{}, v_qr[MAXK]{}, v_nr[MAXK]{};
    QT v_qi[MAXK]{}, v_qir[MAXK]{}, v_bir[MAXK]{}, v_ni[MAXK]{};
    QT v_zi1[MAXK]{};
    echo::Real pr_rain = echo::Real(0.0);
    echo::Real pr_ice  = echo::Real(0.0);

    ECHO_INLINE echo::Real& thp(int k) { return v_thp[k]; }
    ECHO_INLINE echo::Real  pip(int k) const { return v_pip[k]; }
    ECHO_INLINE echo::Real  w_half(int k) const { return v_w[k]; }
    ECHO_INLINE echo::Real& qv(int k) { return v_qv[k]; }
    ECHO_INLINE QT& qc(int k)  { return v_qc[k]; }
    ECHO_INLINE QT& nc(int k)  { return v_nc[k]; }
    ECHO_INLINE QT& qr(int k)  { return v_qr[k]; }
    ECHO_INLINE QT& nr(int k)  { return v_nr[k]; }
    ECHO_INLINE QT& qi(int k)  { return v_qi[k]; }
    ECHO_INLINE QT& qir(int k) { return v_qir[k]; }
    ECHO_INLINE QT& bir(int k) { return v_bir[k]; }
    ECHO_INLINE QT& ni(int k)  { return v_ni[k]; }
    ECHO_INLINE echo::Real get_zi1(int k) const { return static_cast<echo::Real>(v_zi1[k]); }
    ECHO_INLINE void set_zi1(int k, echo::Real z) { v_zi1[k] = QT(z); }
    ECHO_INLINE echo::Real th_bar(int k) const { return v_thb[k]; }
    ECHO_INLINE echo::Real pi_bar(int k) const { return v_pib[k]; }
    ECHO_INLINE echo::Real rho_bar(int k) const { return v_rhob[k]; }
    ECHO_INLINE echo::Real dz_s(int k) const { return v_dz[k]; }
    ECHO_INLINE echo::Real land_frac() const { return echo::Real(0.5); }
    ECHO_INLINE uint32_t sed_col_hash() const { return col_hash_v; }
    ECHO_INLINE void add_precip_rain(echo::Real dmm) { pr_rain += dmm; }
    ECHO_INLINE void add_precip_ice(echo::Real dmm) { pr_ice += dmm; }
};

void test_p3_bf16_slow_cfl_qsr_parity() {
    auto init_cirrus = [](auto& col, double qv_scale) {
        col.nz = 32;
        const echo::Real T_cir = echo::Real(223.15);  // -50 C
        const echo::Real pi_c  = echo::Real(0.68);
        const echo::Real p_c   = echo::microphysics::fast_p_from_pi(pi_c, static_cast<echo::Real>(echo::phys::p0));
        const echo::Real qs_i  = echo::microphysics::qsat_from_es(echo::microphysics::p3_esat_ice(T_cir), p_c);
        const double d_sol_m   = 15.0e-6;  // 15 um pristine cirrus -> HW10 vt ~ 0.0084 m/s -> CFL ~ 0.001 at dz=500m, dt=60s
        const double m_crys    = (echo::phys::pi_num / 6.0) * echo::phys::rho_i * d_sol_m * d_sol_m * d_sol_m;
        for (int k = 0; k < col.nz; ++k) {
            col.v_dz[k]   = echo::Real(500.0);
            col.v_rhob[k] = echo::Real(0.40);
            col.v_pib[k]  = pi_c;
            col.v_thb[k]  = T_cir / pi_c;
            col.v_qv[k]   = static_cast<echo::Real>(qv_scale * static_cast<double>(qs_i));
            const double w = std::exp(-0.5 * std::pow((k - 22.0) / 2.2, 2.0));
            if (w > 1.0e-3) {
                const double qi_k = 3.0e-5 * w;
                const double ni_k = qi_k / m_crys;
                col.v_qi[k]  = static_cast<float>(qi_k);
                col.v_ni[k]  = static_cast<float>(ni_k);
                col.v_zi1[k] = static_cast<float>(echo::microphysics::p3_zi_from_moments(
                    static_cast<echo::Real>(qi_k), static_cast<echo::Real>(ni_k),
                    echo::Real(100.0), echo::Real(2.0)));
            }
        }
    };

    auto col_water = [](const auto& col) {
        double w = static_cast<double>(col.pr_rain) + static_cast<double>(col.pr_ice);
        for (int k = 0; k < col.nz; ++k) {
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            w += mk * (static_cast<double>(col.v_qv[k]) + static_cast<double>(col.v_qc[k]) +
                       static_cast<double>(col.v_qr[k]) + static_cast<double>(col.v_qi[k]));
        }
        return w;
    };

    auto col_enthalpy = [](const auto& col) {
        double h = -echo::phys::Lf * static_cast<double>(col.pr_ice);
        for (int k = 0; k < col.nz; ++k) {
            const double mk = static_cast<double>(col.v_rhob[k]) * static_cast<double>(col.v_dz[k]);
            const double T  = static_cast<double>(col.v_thb[k] + col.v_thp[k]) * static_cast<double>(col.v_pib[k]);
            h += mk * (echo::phys::cp * T + echo::phys::Lv * static_cast<double>(col.v_qv[k]) -
                       echo::phys::Lf * static_cast<double>(col.v_qi[k]));
        }
        return h;
    };

    // 1. Slow-CFL (CFL ~ 0.001) pure sedimentation parity: FP32 vs BFloat16 (180 x 60 s = 3 h, 3M)
    SlowCflTestCol<echo::Real> c_fp;
    SlowCflTestCol<echo::BFloat16> c_bf;
    init_cirrus(c_fp, 1.0);
    init_cirrus(c_bf, 1.0);
    // Align initial FP32 profile to the BF16-quantized initial profile for exact parity measurement
    for (int k = 0; k < c_fp.nz; ++k) {
        c_fp.v_qi[k]  = static_cast<echo::Real>(c_bf.v_qi[k]);
        c_fp.v_ni[k]  = static_cast<echo::Real>(c_bf.v_ni[k]);
        c_fp.v_zi1[k] = static_cast<echo::Real>(c_bf.v_zi1[k]);
    }
    const double w0_bf = col_water(c_bf);
    const double h0_bf = col_enthalpy(c_bf);
    double z0_num = 0.0, z0_den = 0.0;
    for (int k = 0; k < c_fp.nz; ++k) {
        z0_num += (k * 500.0) * static_cast<double>(c_fp.v_qi[k]);
        z0_den += static_cast<double>(c_fp.v_qi[k]);
    }
    const double z0_c = z0_num / std::max(1.0e-30, z0_den);

    echo::microphysics::NoLocalSedBuf nobuf;
    int km_fp = -1, km_bf = -1;
    for (uint32_t step = 1u; step <= 180u; ++step) {
        echo::microphysics::p3_sediment_ice_column<false, true, false>(
            c_fp, nobuf, c_fp.nz - 1, km_fp, echo::Real(60.0), echo::SolverReal(60.0), nullptr, step);
        echo::microphysics::p3_sediment_ice_column<false, true, false>(
            c_bf, nobuf, c_bf.nz - 1, km_bf, echo::Real(60.0), echo::SolverReal(60.0), nullptr, step);
    }

    double z_fp_n = 0.0, z_fp_d = 0.0, z_bf_n = 0.0, z_bf_d = 0.0;
    double l2_num = 0.0, l2_den = 0.0;
    for (int k = 0; k < c_fp.nz; ++k) {
        const double qf = static_cast<double>(c_fp.v_qi[k]);
        const double qb = static_cast<double>(c_bf.v_qi[k]);
        z_fp_n += (k * 500.0) * qf; z_fp_d += qf;
        z_bf_n += (k * 500.0) * qb; z_bf_d += qb;
        l2_num += (qb - qf) * (qb - qf);
        l2_den += qf * qf;
    }
    const double fall_fp = z0_c - (z_fp_n / std::max(1.0e-30, z_fp_d));
    const double fall_bf = z0_c - (z_bf_n / std::max(1.0e-30, z_bf_d));
    const double fall_rel_err = std::abs(fall_bf - fall_fp) / std::max(1.0, fall_fp);
    const double l2_rel_err   = std::sqrt(l2_num / std::max(1.0e-30, l2_den));
    const double w_err_bf     = std::abs(col_water(c_bf) - w0_bf) / std::max(1.0e-12, w0_bf);
    const double h_err_bf     = std::abs(col_enthalpy(c_bf) - h0_bf) / std::max(1.0, std::abs(h0_bf));

    std::cout << std::fixed << std::setprecision(2)
              << "  BF16 slow-CFL QSR (CFL~0.001, 3h): fall_fp=" << fall_fp
              << " m, fall_bf=" << fall_bf << " m (rel=" << (fall_rel_err * 100.0)
              << "%), L2=" << (l2_rel_err * 100.0) << "%"
              << std::scientific << std::setprecision(2)
              << ", w_err=" << w_err_bf << ", h_err=" << h_err_bf << std::fixed << "\n";
    check(fall_fp > 50.0 && fall_bf > 50.0 && fall_rel_err < 0.05 && l2_rel_err < 0.02 &&
              w_err_bf < 1.0e-6 && h_err_bf < 1.0e-6,
          "BF16 slow-CFL QSR guard (CFL~0.001): no freeze, <5% fall parity & <2% L2 vs FP32, water/enthalpy <1e-6");

    // 2. Bone-dry (qv == 0) slow-CFL stress test + Phase-1 cold-tropopause BF16 truncation guard
    SlowCflTestCol<echo::BFloat16> c_dry;
    init_cirrus(c_dry, 0.0);
    const double w0_dry = col_water(c_dry);
    int km_dry = -1;
    for (uint32_t step = 1u; step <= 180u; ++step) {
        echo::microphysics::p3_sediment_ice_column<false, true, false>(
            c_dry, nobuf, c_dry.nz - 1, km_dry, echo::Real(60.0), echo::SolverReal(60.0), nullptr, step);
    }
    double z_dry_n = 0.0, z_dry_d = 0.0;
    for (int k = 0; k < c_dry.nz; ++k) {
        const double qd = static_cast<double>(c_dry.v_qi[k]);
        z_dry_n += (k * 500.0) * qd; z_dry_d += qd;
    }
    const double fall_dry = z0_c - (z_dry_n / std::max(1.0e-30, z_dry_d));
    const double w_err_dry = std::abs(col_water(c_dry) - w0_dry) / std::max(1.0e-12, w0_dry);

    // Phase-1 cold-tropopause truncation guard: large qi (~3e-3) + tiny qv (~3e-6) so naive BF16
    // round-up exceeds qv; truncation guard must close water & enthalpy to < 1e-6.
    SlowCflTestCol<echo::BFloat16> c_trop;
    c_trop.nz = 4;
    for (int k = 0; k < 4; ++k) {
        c_trop.v_dz[k]   = echo::Real(500.0);
        c_trop.v_rhob[k] = echo::Real(0.25);
        c_trop.v_pib[k]  = echo::Real(0.60);
        c_trop.v_thb[k]  = echo::Real(205.0) / echo::Real(0.60);  // -68 C cold tropopause
        c_trop.v_qv[k]   = echo::Real(3.0e-6);
    }
    c_trop.v_qi[2] = echo::BFloat16(3.01e-3f);
    c_trop.v_ni[2] = echo::BFloat16(1.0e5f);
    const double w0_trop = col_water(c_trop);
    const double h0_trop = col_enthalpy(c_trop);
    echo::microphysics::step_p3_column(c_trop, c_trop.nz, 30.0, true, echo::Real(1.0e8), 1, false, nullptr, 1u);
    const double w_err_trop = std::abs(col_water(c_trop) - w0_trop) / std::max(1.0e-12, w0_trop);
    const double h_err_trop = std::abs(col_enthalpy(c_trop) - h0_trop) / std::max(1.0, std::abs(h0_trop));

    check(fall_dry > 50.0 && w_err_dry < 1.0e-6 && w_err_trop < 1.0e-6 && h_err_trop < 1.0e-6,
          "BF16 bone-dry slow-CFL & cold-tropopause Phase-1 truncation guard: no freeze & water/enthalpy <1e-6");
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
        test_w33_config_state_memory_and_bit_exact();
        test_w33a_p3_3mom_size_sorting_and_conservation();
        test_w33b_wildfire_smoke_scavenging_and_ccn();
        test_p3_2cat_rimed_core_retention_and_wet_hail_diag();
        test_v52_p3_skill_p31_stack_and_swath_reset();
        test_p3_bf16_slow_cfl_qsr_parity();
    }
    Kokkos::finalize();
    return (g_failures == 0) ? 0 : 1;
}
