#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/dycore.hpp"
#include "dynamics/ffsl/ffsl_3d.hpp"
#include "dynamics/ffsl/ffsl_da.hpp"
#include "dynamics/ffsl/ffsl_hazards.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/cloud_soil_da.hpp"
#include "io/dual_res_envar.hpp"
#include "io/real_case_io.hpp"
#include "io/snapshot_writer.hpp"
#include "physics/surface/surface_layer.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace {

// Propagate cold-start 3D IC perturbations into top soil/skin temperature (zero-mean across members)
// and run zero-dt diagnostic MOST step_surface so every ensemble member carries physically consistent,
// flow-correlated (t2m, q2m, u10m, v10m) spread before MM-LETKF / LETKF assimilation.
void sync_surface_ic_diagnostics(const echo::Grid& grid,
                                 const echo::ReferenceState& ref,
                                 const echo::ModelConfig& mcfg,
                                 echo::State& state,
                                 bool perturb_soil) {
    if (!mcfg.enable_surface) return;
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    if (perturb_soil && ne > 1) {
        auto thp   = state.theta_p;
        auto pip   = state.pi_p;
        auto pib   = ref.pi_bar;
        auto land  = state.sfc.land_mask;
        auto swe   = state.sfc.snow_swe;
        auto tsoil = state.sfc.t_soil;
        auto tskin = state.sfc.t_skin;
        Kokkos::parallel_for(
            "main.sync_ic_soil_pert",
            Kokkos::MDRangePolicy<echo::ExecSpace,
                                  Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
                {ng, ng}, {ng + ny, ng + nx}),
            KOKKOS_LAMBDA(int j, int i) {
                const echo::Real f_land = Kokkos::max(echo::Real(0.0), Kokkos::min(echo::Real(1.0), land(j, i)));
                if (f_land <= echo::Real(0.01)) return;
                echo::Real thp_mean = echo::Real(0.0);
                for (int e = 0; e < ne; ++e) thp_mean += thp(e, 0, j, i);
                thp_mean /= static_cast<echo::Real>(ne);
                for (int e = 0; e < ne; ++e) {
                    const echo::Real pi0 = Kokkos::max(echo::Real(0.2), pib(0, j, i) + pip(e, 0, j, i));
                    const echo::Real dt0 = echo::Real(0.5) * (thp(e, 0, j, i) - thp_mean) * pi0;
                    const bool has_snow = (swe(e, j, i) > echo::Real(1.0));
                    const echo::Real soil_cap = has_snow ? echo::Real(273.15) : echo::Real(340.0);
                    const echo::Real skin_cap = (f_land > echo::Real(0.99)) ? soil_cap : echo::Real(340.0);
                    const echo::Real t0_old = tsoil(e, 0, j, i);
                    const echo::Real ts0 = Kokkos::max(echo::Real(200.0), Kokkos::min(soil_cap, t0_old + dt0));
                    tsoil(e, 0, j, i) = ts0;
                    tskin(e, j, i) = Kokkos::max(
                        echo::Real(200.0), Kokkos::min(skin_cap, tskin(e, j, i) + f_land * (ts0 - t0_old)));
                }
            });
    }

    echo::surface::step_surface(grid, ref, mcfg, state, 0.0);
    echo::bc::fill_2d_ens_halos_1(state.sfc.t2m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.q2m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.u10m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.v10m, grid.cfg);
}

echo::View3D<echo::Real> snapshot_k0_thp(const echo::State& state) {
    echo::View3D<echo::Real> out("main.bg_thp0", state.n_ens, state.ny_tot, state.nx_tot);
    auto thp = state.theta_p;
    Kokkos::parallel_for(
        "main.snap_thp0",
        echo::make_policy_3d({0, 0, 0}, {state.n_ens, state.ny_tot, state.nx_tot}),
        KOKKOS_LAMBDA(int e, int j, int i) { out(e, j, i) = thp(e, 0, j, i); });
    return out;
}

struct SoilSkinSnap {
    echo::View3D<echo::Real> tskin, tsoil0, tveg, tsnow0, tsnow1;
};

SoilSkinSnap snapshot_soil0_skin(const echo::State& state) {
    SoilSkinSnap snap;
    snap.tskin  = echo::View3D<echo::Real>("main.bg_tskin", state.n_ens, state.ny_tot, state.nx_tot);
    snap.tsoil0 = echo::View3D<echo::Real>("main.bg_tsoil0", state.n_ens, state.ny_tot, state.nx_tot);
    snap.tveg   = echo::View3D<echo::Real>("main.bg_tveg", state.n_ens, state.ny_tot, state.nx_tot);
    snap.tsnow0 = echo::View3D<echo::Real>("main.bg_tsnow0", state.n_ens, state.ny_tot, state.nx_tot);
    snap.tsnow1 = echo::View3D<echo::Real>("main.bg_tsnow1", state.n_ens, state.ny_tot, state.nx_tot);
    Kokkos::deep_copy(snap.tskin, state.sfc.t_skin);
    Kokkos::deep_copy(snap.tveg, state.sfc.t_veg);
    Kokkos::deep_copy(snap.tsnow0, state.sfc.t_snow0);
    Kokkos::deep_copy(snap.tsnow1, state.sfc.t_snow1);
    auto tsoil = state.sfc.t_soil;
    auto s_tsoil0 = snap.tsoil0;
    Kokkos::parallel_for(
        "main.snap_tsoil0",
        echo::make_policy_3d({0, 0, 0}, {state.n_ens, state.ny_tot, state.nx_tot}),
        KOKKOS_LAMBDA(int e, int j, int i) { s_tsoil0(e, j, i) = tsoil(e, 0, j, i); });
    return snap;
}

void restore_soil0_skin(const SoilSkinSnap& snap, echo::State& state) {
    Kokkos::deep_copy(state.sfc.t_skin, snap.tskin);
    Kokkos::deep_copy(state.sfc.t_veg, snap.tveg);
    Kokkos::deep_copy(state.sfc.t_snow0, snap.tsnow0);
    Kokkos::deep_copy(state.sfc.t_snow1, snap.tsnow1);
    auto tsoil = state.sfc.t_soil;
    auto s_tsoil0 = snap.tsoil0;
    Kokkos::parallel_for(
        "main.rest_tsoil0",
        echo::make_policy_3d({0, 0, 0}, {state.n_ens, state.ny_tot, state.nx_tot}),
        KOKKOS_LAMBDA(int e, int j, int i) { tsoil(e, 0, j, i) = s_tsoil0(e, j, i); });
}

struct PreRadarScreenSnap {
    echo::View3D<echo::Real> t2m, q2m, u10m, v10m, thp0, qv0, tskin;
    bool active = false;
};

PreRadarScreenSnap snapshot_pre_radar_screen(const echo::State& state) {
    PreRadarScreenSnap snap;
    snap.t2m   = echo::View3D<echo::Real>("main.pr_t2m", state.n_ens, state.ny_tot, state.nx_tot);
    snap.q2m   = echo::View3D<echo::Real>("main.pr_q2m", state.n_ens, state.ny_tot, state.nx_tot);
    snap.u10m  = echo::View3D<echo::Real>("main.pr_u10m", state.n_ens, state.ny_tot, state.nx_tot);
    snap.v10m  = echo::View3D<echo::Real>("main.pr_v10m", state.n_ens, state.ny_tot, state.nx_tot);
    snap.thp0  = echo::View3D<echo::Real>("main.pr_thp0", state.n_ens, state.ny_tot, state.nx_tot);
    snap.qv0   = echo::View3D<echo::Real>("main.pr_qv0", state.n_ens, state.ny_tot, state.nx_tot);
    snap.tskin = echo::View3D<echo::Real>("main.pr_tskin", state.n_ens, state.ny_tot, state.nx_tot);
    Kokkos::deep_copy(snap.t2m, state.sfc.t2m);
    Kokkos::deep_copy(snap.q2m, state.sfc.q2m);
    Kokkos::deep_copy(snap.u10m, state.sfc.u10m);
    Kokkos::deep_copy(snap.v10m, state.sfc.v10m);
    Kokkos::deep_copy(snap.tskin, state.sfc.t_skin);
    auto thp = state.theta_p;
    auto qv  = state.qv;
    auto s_thp0 = snap.thp0;
    auto s_qv0  = snap.qv0;
    Kokkos::parallel_for(
        "main.snap_pr_k0",
        echo::make_policy_3d({0, 0, 0}, {state.n_ens, state.ny_tot, state.nx_tot}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            s_thp0(e, j, i) = thp(e, 0, j, i);
            s_qv0(e, j, i)  = qv(e, 0, j, i);
        });
    snap.active = true;
    return snap;
}

void sync_surface_preserving_untouched(const echo::Grid& grid,
                                       const echo::ReferenceState& ref,
                                       const echo::ModelConfig& mcfg,
                                       const PreRadarScreenSnap& snap,
                                       echo::State& state) {
    if (!mcfg.enable_surface) return;
    sync_surface_ic_diagnostics(grid, ref, mcfg, state, /*perturb_soil=*/false);
    if (!snap.active) return;
    const int ne = grid.cfg.n_ens, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    auto thp     = state.theta_p;
    auto qv      = state.qv;
    auto tskin   = state.sfc.t_skin;
    auto t2m     = state.sfc.t2m;
    auto q2m     = state.sfc.q2m;
    auto u10m    = state.sfc.u10m;
    auto v10m    = state.sfc.v10m;
    auto s_thp0  = snap.thp0;
    auto s_qv0   = snap.qv0;
    auto s_tskin = snap.tskin;
    auto s_t2m   = snap.t2m;
    auto s_q2m   = snap.q2m;
    auto s_u10m  = snap.u10m;
    auto s_v10m  = snap.v10m;
    Kokkos::parallel_for(
        "main.restore_untouched_sfc",
        echo::make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const bool k0_same =
                (Kokkos::abs(thp(e, 0, j, i) - s_thp0(e, j, i)) < echo::Real(1.0e-6)) &&
                (Kokkos::abs(qv(e, 0, j, i) - s_qv0(e, j, i)) < echo::Real(1.0e-8)) &&
                (Kokkos::abs(tskin(e, j, i) - s_tskin(e, j, i)) < echo::Real(1.0e-6));
            if (k0_same) {
                t2m(e, j, i)  = s_t2m(e, j, i);
                q2m(e, j, i)  = s_q2m(e, j, i);
                u10m(e, j, i) = s_u10m(e, j, i);
                v10m(e, j, i) = s_v10m(e, j, i);
            }
        });
    echo::bc::fill_2d_ens_halos_1(state.sfc.t2m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.q2m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.u10m, grid.cfg);
    echo::bc::fill_2d_ens_halos_1(state.sfc.v10m, grid.cfg);
}

void stash_iau_bg(const echo::State& state, echo::da::IAUIncrement& iau_inc) {
    Kokkos::deep_copy(iau_inc.du, state.u);
    Kokkos::deep_copy(iau_inc.dv, state.v);
    Kokkos::deep_copy(iau_inc.dw, state.w);
    Kokkos::deep_copy(iau_inc.dtheta_p, state.theta_p);
    Kokkos::deep_copy(iau_inc.dpi_p, state.pi_p);
    Kokkos::deep_copy(iau_inc.dqv, state.qv);
}

bool can_fit_iau_buffer(const echo::GridConfig& gcfg, double extra_reserve_gib) {
    const double cell_bytes = static_cast<double>(gcfg.n_ens) * static_cast<double>(gcfg.nz) *
                              static_cast<double>(gcfg.ny_tot()) * static_cast<double>(gcfg.nx_tot()) *
                              static_cast<double>(sizeof(echo::Real));
    const double iau_bytes = 6.2 * cell_bytes;  // du, dv, dw, dtheta_p, dpi_p, dqv
#ifdef KOKKOS_ENABLE_CUDA
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const double reserve_b = extra_reserve_gib * (1024.0 * 1024.0 * 1024.0);
        if (static_cast<double>(free_b) < iau_bytes + reserve_b) {
            std::cout << "  [IAU-VRAM] Skipping IAU buffer (" << std::fixed << std::setprecision(2)
                      << (iau_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB + " << extra_reserve_gib
                      << " GiB DA headroom > " << (static_cast<double>(free_b) / (1024.0 * 1024.0 * 1024.0))
                      << " GiB free VRAM); applying balanced DA increment directly.\n";
            return false;
        }
    }
#else
    (void)iau_bytes;
    (void)extra_reserve_gib;
#endif
    return true;
}

struct Tier1CLIOptions {
    std::string lh_iau_radar_path;
    std::string lh_iau_radar_end_path;
    double      lh_iau_minutes        = -1.0;
    std::string obs_4d_path;
    bool        force_det_3dvar       = false;
    double      ls_blend_alpha        = 0.0;
    bool        enable_caldas_soil_da = false;
    bool        enable_cloud_analysis = false;
    double      hybrid_envar_beta     = 0.0;
    bool        enable_varbc          = true;
    bool        enable_mw_tb          = false;
    std::string varbc_file_path;
    std::string varbc_in_path;
    std::string varbc_out_path;
    bool        enable_morphing_letkf = true;
    bool        cmra_sup1_blend       = false;
    std::string boost_manifest_path;

    // W5.2 Dual-Resolution Flow-Dependent Hybrid EnVar (0 B VRAM when off!)
    bool        enable_dual_res_envar     = false;
    bool        enable_dual_res_4d        = true;
    double      dual_res_beta             = 0.5;
    int         dual_res_stride           = 5;
    int         dual_res_members          = 24;
    bool        dual_res_stride_explicit  = false;
    bool        dual_res_members_explicit = false;
    std::string dual_res_geps_path;

    // 2-Pass Multi-Scale Cascade (opt-in; default false keeps legacy 1-pass 0-ULP intact)
    bool        enable_multiscale_da      = false;
    bool        cloud_before_pass2        = true;

    // W5.4 / W5.5 Terrain/Coast B & Multi-Outer-Loop Huber VarQC
    double      var_topo_scale_m          = 350.0;
    bool        var_coast_block           = true;
    int         var_outer_loops           = 2;
    bool        varqc_huber               = true;
    double      varqc_huber_c             = 2.5;
};

void configure_3dvar_from_cli(const Tier1CLIOptions& t1,
                              echo::io::Balanced3DVarConfig& vcfg,
                              const echo::da::DualResEnVarOp* dual_res_op = nullptr) {
    vcfg.hybrid_beta      = t1.hybrid_envar_beta;
    vcfg.enable_varbc     = t1.enable_varbc;
    vcfg.enable_mw_tb     = t1.enable_mw_tb;
    vcfg.var_topo_scale_m = t1.var_topo_scale_m;
    vcfg.var_coast_block  = t1.var_coast_block;
    vcfg.var_outer_loops  = t1.var_outer_loops;
    vcfg.varqc_huber      = t1.varqc_huber;
    vcfg.varqc_huber_c    = t1.varqc_huber_c;
    if (t1.enable_dual_res_envar && dual_res_op != nullptr && t1.dual_res_beta > 0.0) {
        vcfg.dual_res_op        = dual_res_op;
        vcfg.dual_res_beta      = t1.dual_res_beta;
        vcfg.enable_dual_res_4d = t1.enable_dual_res_4d;
    }
}

void init_optional_dual_res_envar(const echo::Grid& grid,
                                  const echo::ReferenceState& ref,
                                  const echo::State& state,
                                  const Tier1CLIOptions& t1,
                                  std::unique_ptr<echo::da::DualResEnVarOp>& op_out,
                                  std::unique_ptr<echo::da::CoarseEnsembleStepper>& stepper_out) {
    op_out.reset();
    stepper_out.reset();
    if (!t1.enable_dual_res_envar || t1.dual_res_beta <= 1.0e-12) return;

    const int nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    const int stride_syn = (static_cast<int64_t>(ny) * static_cast<int64_t>(nx) > 1000000LL) ? 4 : 1;
    const int ny_s = (ny + stride_syn - 1) / stride_syn;
    const int nx_s = (nx + stride_syn - 1) / stride_syn;
    const int c_stride = std::max(2, t1.dual_res_stride);
    const int nx_c = std::min(nx_s, std::max(2, (nx + c_stride - 1) / c_stride));
    const int ny_c = std::min(ny_s, std::max(2, (ny + c_stride - 1) / c_stride));
    const int n_mem = std::max(2, t1.dual_res_members);

    echo::da::DualResConfig dcfg{};
    dcfg.nx_f = nx_s;
    dcfg.ny_f = ny_s;
    dcfg.nz   = nz;
    dcfg.nx_c = nx_c;
    dcfg.ny_c = ny_c;
    dcfg.stride_x = c_stride;
    dcfg.stride_y = c_stride;
    dcfg.dx_f = (nx * grid.cfg.dx) / static_cast<double>(nx_s);
    dcfg.dy_f = (ny * grid.cfg.dy) / static_cast<double>(ny_s);
    dcfg.enable_coastal_mask    = t1.var_coast_block;
    dcfg.enable_terrain_weights = (t1.var_topo_scale_m > 0.0);
    dcfg.elev_barrier_m         = (t1.var_topo_scale_m > 0.0) ? t1.var_topo_scale_m : 350.0;

    echo::View1D<double> z_lev("main.dualres_z", nz);
    {
        auto h_z  = Kokkos::create_mirror_view(z_lev);
        auto h_zs = grid.host_z_s();
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        for (int k = 0; k < nz; ++k) h_z(k) = static_cast<double>(h_zs(k, jc, ic));
        Kokkos::deep_copy(z_lev, h_z);
    }

    echo::View2D<echo::Real> lm_s, ht_s;
    if (dcfg.enable_coastal_mask || dcfg.enable_terrain_weights) {
        if (dcfg.enable_coastal_mask)    lm_s = echo::View2D<echo::Real>("main.dualres_lms", ny_s, nx_s);
        if (dcfg.enable_terrain_weights) ht_s = echo::View2D<echo::Real>("main.dualres_hts", ny_s, nx_s);
        const bool do_lm = dcfg.enable_coastal_mask;
        const bool do_ht = dcfg.enable_terrain_weights;
        auto v_lm = state.sfc.land_mask;
        auto v_ht = grid.h_topo;
        Kokkos::parallel_for(
            "main.dualres_sample_sfc",
            Kokkos::MDRangePolicy<echo::ExecSpace,
                                  Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
                {0, 0}, {ny_s, nx_s}),
            KOKKOS_LAMBDA(int js, int is) {
                const int jf = (ny_s <= 1 || ny <= 1) ? 0
                    : Kokkos::max(0, Kokkos::min(ny - 1, static_cast<int>(Kokkos::floor(
                        (static_cast<double>(js) + 0.5) * (static_cast<double>(ny) / static_cast<double>(ny_s))))));
                const int if_ = (nx_s <= 1 || nx <= 1) ? 0
                    : Kokkos::max(0, Kokkos::min(nx - 1, static_cast<int>(Kokkos::floor(
                        (static_cast<double>(is) + 0.5) * (static_cast<double>(nx) / static_cast<double>(nx_s))))));
                if (do_lm) lm_s(js, is) = v_lm(ng + jf, ng + if_);
                if (do_ht) ht_s(js, is) = v_ht(ng + jf, ng + if_);
            });
    }

    auto op = std::make_unique<echo::da::DualResEnVarOp>();
    op->initialize(dcfg, z_lev, lm_s, ht_s);

    bool loaded_geps = false;
    int loaded_nt = 1;
    if (!t1.dual_res_geps_path.empty()) {
        std::vector<double> ens_times_s;
        if (op->load_ensemble_netcdf_streaming(t1.dual_res_geps_path, grid, ref, n_mem, ens_times_s)) {
            loaded_geps = true;
            loaded_nt = std::max(1, static_cast<int>(ens_times_s.size()));
            std::cout << "  DualResNC : Streamed '" << t1.dual_res_geps_path << "' ("
                      << op->nx_c() << "x" << op->ny_c() << "x" << nz
                      << ", M=" << op->n_ens() << ", nt=" << loaded_nt
                      << ", 4D=" << (op->has_4d_endpoints() ? "READY" : "3D") << ")\n";
        } else {
            echo::da::CoarseEnsembleMembers geps_mem;
            if (echo::da::CoarseEnsembleStepper::load_geps_ensemble_netcdf(
                    t1.dual_res_geps_path, n_mem, nz, ny_c, nx_c, geps_mem)) {
                // Convert GEPS surface pressure from Pascals (> 1000 Pa) to dimensionless Exner pi
                // so xp_psfc_ matches VarPhys::f3(0, 0, ...) Exner units in apply_B_ens_dual_packed5!
                auto g_ps = geps_mem.psfc;
                const int g_ne = g_ps.extent_int(0);
                double max_ps = 0.0;
                Kokkos::parallel_reduce(
                    "main.dualres_geps_psmax",
                    echo::make_policy_3d({0, 0, 0}, {g_ne, ny_c, nx_c}),
                    KOKKOS_LAMBDA(int m, int jc, int ic, double& lmax) {
                        const double v = static_cast<double>(g_ps(m, jc, ic));
                        if (v > lmax) lmax = v;
                    },
                    Kokkos::Max<double>(max_ps));
                if (max_ps > 1000.0) {
                    const double p0_d  = double(echo::phys::p0);
                    const double rd_cp = double(echo::phys::Rd) / double(echo::phys::cp);
                    Kokkos::parallel_for(
                        "main.dualres_geps_ps2pi",
                        echo::make_policy_3d({0, 0, 0}, {g_ne, ny_c, nx_c}),
                        KOKKOS_LAMBDA(int m, int jc, int ic) {
                            const double ps_pa = Kokkos::max(1000.0, static_cast<double>(g_ps(m, jc, ic)));
                            g_ps(m, jc, ic) = static_cast<echo::Real>(Kokkos::pow(ps_pa / p0_d, rd_cp));
                        });
                }
                // P13-DA2: Convert GEPS sensible temperature T [K] -> potential temperature theta = T / pi_bar
                // and rotate Earth-relative (u, v) -> LCC grid-relative before build_perturbations.
                {
                    auto g_T = geps_mem.T;
                    auto g_u = geps_mem.u;
                    auto g_v = geps_mem.v;
                    auto pib = ref.pi_bar;
                    auto lon_v = grid.lon;
                    const auto proj = grid.proj;
                    const bool rot_lcc = grid.cfg.enable_map_factors;
                    Kokkos::parallel_for(
                        "main.dualres_geps_t2th_rot",
                        echo::make_policy_4d({0, 0, 0, 0}, {g_ne, nz, ny_c, nx_c}),
                        KOKKOS_LAMBDA(int m, int k, int jc, int ic) {
                            const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / ny_c);
                            const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nx_c);
                            const double pi_k = Kokkos::max(0.05, static_cast<double>(pib(k, gj, gi)));
                            g_T(m, k, jc, ic) = static_cast<echo::Real>(static_cast<double>(g_T(m, k, jc, ic)) / pi_k);
                            if (rot_lcc) {
                                echo::Real ug = echo::Real(0.0), vg = echo::Real(0.0);
                                proj.earth_to_grid_wind(g_u(m, k, jc, ic), g_v(m, k, jc, ic),
                                                        static_cast<double>(lon_v(gj, gi)), ug, vg);
                                g_u(m, k, jc, ic) = ug;
                                g_v(m, k, jc, ic) = vg;
                            }
                        });
                }
                op->build_perturbations(geps_mem);
                loaded_geps = true;
            } else {
                std::cerr << "[DualRes-EnVar] Warning: could not load ensemble file '" << t1.dual_res_geps_path
                          << "'; falling back to CoarseEnsembleStepper background perturbations.\n";
            }
        }
    }
    if (!loaded_geps) {
        if (state.n_ens >= 2 && stride_syn == 1) {
            op->build_perturbations_from_fine_state(grid, ref, state,
                                                    /*use_temperature_k=*/false,
                                                    /*use_psfc_pa=*/false);
        } else {
            echo::da::DualResFieldSet bg_c("main.dualres_bgc", nz, ny_c, nx_c);
            auto f3c = bg_c.f3d;
            auto psc = bg_c.psfc;
            auto thp = state.theta_p; auto pip = state.pi_p; auto qv = state.qv;
            auto u = state.u; auto v = state.v;
            Kokkos::parallel_for(
                "main.dualres_bgc_3d",
                echo::make_policy_3d({0, 0, 0}, {nz, ny_c, nx_c}),
                KOKKOS_LAMBDA(int k, int jc, int ic) {
                    const int gj = ng + Kokkos::min(ny - 1, (jc * ny) / ny_c);
                    const int gi = ng + Kokkos::min(nx - 1, (ic * nx) / nx_c);
                    f3c(echo::da::kVarT,  k, jc, ic) = static_cast<double>(thp(0, k, gj, gi));
                    f3c(echo::da::kVarQv, k, jc, ic) = static_cast<double>(qv(0, k, gj, gi));
                    f3c(echo::da::kVarU,  k, jc, ic) = 0.5 * static_cast<double>(u(0, k, gj, gi) + u(0, k, gj, gi + 1));
                    f3c(echo::da::kVarV,  k, jc, ic) = 0.5 * static_cast<double>(v(0, k, gj, gi) + v(0, k, gj + 1, gi));
                    if (k == 0) psc(jc, ic) = static_cast<double>(pip(0, 0, gj, gi));
                });
            echo::da::CoarseStepperConfig scfg{};
            scfg.n_ens = n_mem;
            // Convert 35 Pa default psfc perturbation std into dimensionless Exner pi units (~1.0e-4)
            // to match VarPhys::f3(0, 0, ...) Exner units in apply_B_ens_dual_packed5!
            scfg.amp_psfc_std_pa = 35.0 / ((double(echo::phys::cp) / double(echo::phys::Rd)) * double(echo::phys::p0));
            auto stepper = std::make_unique<echo::da::CoarseEnsembleStepper>();
            stepper->init_from_coarse_background(*op, bg_c, scfg);
            stepper->bind_to_operator(*op);
            stepper_out = std::move(stepper);
        }
    }
    const double vram_gib = static_cast<double>(op->allocated_vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
    std::cout << "  DualRes   : Active (" << op->nx_c() << "x" << op->ny_c() << "x" << nz
              << " -> " << nx_s << "x" << ny_s << ", M=" << op->n_ens()
              << ", nt=" << loaded_nt
              << ", beta=" << std::fixed << std::setprecision(2) << t1.dual_res_beta
              << ", 4D=" << (t1.enable_dual_res_4d ? "ON" : "OFF")
              << ", VRAM=" << std::setprecision(3) << vram_gib << " GiB)\n";
    op_out = std::move(op);
}

struct EnsembleMeanSnapshot {
    echo::View3D<echo::Real> u, v, w, theta_p, pi_p, qv;
    echo::View2D<echo::Real> t2m, q2m, u10m, v10m;
    bool has_sfc = false;
};

void compute_mean_4d_to_3d(const echo::View4D<echo::Real>& src, const echo::View3D<echo::Real>& dst) {
    const int ne = src.extent_int(0);
    const int n0 = src.extent_int(1);
    const int n1 = src.extent_int(2);
    const int n2 = src.extent_int(3);
    const double inv_ne = 1.0 / static_cast<double>(ne > 0 ? ne : 1);
    Kokkos::parallel_for(
        "main.ens_mean_4d",
        echo::make_policy_3d({0, 0, 0}, {n0, n1, n2}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double acc = 0.0;
            for (int e = 0; e < ne; ++e) acc += static_cast<double>(src(e, k, j, i));
            dst(k, j, i) = static_cast<echo::Real>(acc * inv_ne);
        });
}

void compute_mean_3d_to_2d(const echo::View3D<echo::Real>& src, const echo::View2D<echo::Real>& dst) {
    const int ne = src.extent_int(0);
    const int n0 = src.extent_int(1);
    const int n1 = src.extent_int(2);
    const double inv_ne = 1.0 / static_cast<double>(ne > 0 ? ne : 1);
    Kokkos::parallel_for(
        "main.ens_mean_3d",
        Kokkos::MDRangePolicy<echo::ExecSpace,
                              Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {n0, n1}),
        KOKKOS_LAMBDA(int j, int i) {
            double acc = 0.0;
            for (int e = 0; e < ne; ++e) acc += static_cast<double>(src(e, j, i));
            dst(j, i) = static_cast<echo::Real>(acc * inv_ne);
        });
}

void recenter_4d_to_mean(const echo::View3D<echo::Real>& target,
                         const echo::View4D<echo::Real>& field,
                         bool clamp_nonneg) {
    const int ne = field.extent_int(0);
    const int n0 = field.extent_int(1);
    const int n1 = field.extent_int(2);
    const int n2 = field.extent_int(3);
    const double inv_ne = 1.0 / static_cast<double>(ne > 0 ? ne : 1);
    Kokkos::parallel_for(
        "main.recenter_4d",
        echo::make_policy_3d({0, 0, 0}, {n0, n1, n2}),
        KOKKOS_LAMBDA(int k, int j, int i) {
            double cur = 0.0;
            for (int e = 0; e < ne; ++e) cur += static_cast<double>(field(e, k, j, i));
            cur *= inv_ne;
            const double shift = static_cast<double>(target(k, j, i)) - cur;
            for (int e = 0; e < ne; ++e) {
                double nv = static_cast<double>(field(e, k, j, i)) + shift;
                if (clamp_nonneg) nv = Kokkos::max(0.0, nv);
                field(e, k, j, i) = static_cast<echo::Real>(nv);
            }
        });
}

void recenter_3d_to_mean(const echo::View2D<echo::Real>& target,
                         const echo::View3D<echo::Real>& field,
                         bool clamp_nonneg) {
    const int ne = field.extent_int(0);
    const int n0 = field.extent_int(1);
    const int n1 = field.extent_int(2);
    const double inv_ne = 1.0 / static_cast<double>(ne > 0 ? ne : 1);
    Kokkos::parallel_for(
        "main.recenter_3d",
        Kokkos::MDRangePolicy<echo::ExecSpace,
                              Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>(
            {0, 0}, {n0, n1}),
        KOKKOS_LAMBDA(int j, int i) {
            double cur = 0.0;
            for (int e = 0; e < ne; ++e) cur += static_cast<double>(field(e, j, i));
            cur *= inv_ne;
            const double shift = static_cast<double>(target(j, i)) - cur;
            for (int e = 0; e < ne; ++e) {
                double nv = static_cast<double>(field(e, j, i)) + shift;
                if (clamp_nonneg) nv = Kokkos::max(0.0, nv);
                field(e, j, i) = static_cast<echo::Real>(nv);
            }
        });
}

EnsembleMeanSnapshot snapshot_ensemble_mean(const echo::State& state, bool include_sfc) {
    EnsembleMeanSnapshot snap;
    snap.u       = echo::View3D<echo::Real>("main.em_u", state.nz, state.ny_tot, state.nx_tot + 1);
    snap.v       = echo::View3D<echo::Real>("main.em_v", state.nz, state.ny_tot + 1, state.nx_tot);
    snap.w       = echo::View3D<echo::Real>("main.em_w", state.nz + 1, state.ny_tot, state.nx_tot);
    snap.theta_p = echo::View3D<echo::Real>("main.em_thp", state.nz, state.ny_tot, state.nx_tot);
    snap.pi_p    = echo::View3D<echo::Real>("main.em_pip", state.nz, state.ny_tot, state.nx_tot);
    snap.qv      = echo::View3D<echo::Real>("main.em_qv", state.nz, state.ny_tot, state.nx_tot);
    compute_mean_4d_to_3d(state.u, snap.u);
    compute_mean_4d_to_3d(state.v, snap.v);
    compute_mean_4d_to_3d(state.w, snap.w);
    compute_mean_4d_to_3d(state.theta_p, snap.theta_p);
    compute_mean_4d_to_3d(state.pi_p, snap.pi_p);
    compute_mean_4d_to_3d(state.qv, snap.qv);
    snap.has_sfc = include_sfc;
    if (include_sfc) {
        snap.t2m  = echo::View2D<echo::Real>("main.em_t2m", state.ny_tot, state.nx_tot);
        snap.q2m  = echo::View2D<echo::Real>("main.em_q2m", state.ny_tot, state.nx_tot);
        snap.u10m = echo::View2D<echo::Real>("main.em_u10m", state.ny_tot, state.nx_tot);
        snap.v10m = echo::View2D<echo::Real>("main.em_v10m", state.ny_tot, state.nx_tot);
        compute_mean_3d_to_2d(state.sfc.t2m, snap.t2m);
        compute_mean_3d_to_2d(state.sfc.q2m, snap.q2m);
        compute_mean_3d_to_2d(state.sfc.u10m, snap.u10m);
        compute_mean_3d_to_2d(state.sfc.v10m, snap.v10m);
    }
    return snap;
}

void recenter_ensemble_to_mean(const EnsembleMeanSnapshot& target,
                               echo::State& state,
                               bool include_w,
                               bool include_sfc,
                               bool include_q = true) {
    recenter_4d_to_mean(target.u, state.u, false);
    recenter_4d_to_mean(target.v, state.v, false);
    if (include_w) recenter_4d_to_mean(target.w, state.w, false);
    recenter_4d_to_mean(target.theta_p, state.theta_p, false);
    recenter_4d_to_mean(target.pi_p, state.pi_p, false);
    if (include_q) recenter_4d_to_mean(target.qv, state.qv, true);
    if (include_sfc && target.has_sfc) {
        recenter_3d_to_mean(target.t2m, state.sfc.t2m, false);
        if (include_q) recenter_3d_to_mean(target.q2m, state.sfc.q2m, true);
        recenter_3d_to_mean(target.u10m, state.sfc.u10m, false);
        recenter_3d_to_mean(target.v10m, state.sfc.v10m, false);
    }
}

bool has_cloud_obs(const std::vector<echo::da::Observation>& obs) {
    for (const auto& o : obs) {
        const auto tp = static_cast<echo::da::ObsType>(o.type);
        if (tp == echo::da::ObsType::Ceil || tp == echo::da::ObsType::ClrSky) return true;
    }
    return false;
}

void snapshot_screen_tq(const echo::State& state,
                        echo::View3D<echo::Real>& bg_t2m,
                        echo::View3D<echo::Real>& bg_q2m) {
    bg_t2m = echo::View3D<echo::Real>("main.bg_t2m", state.n_ens, state.ny_tot, state.nx_tot);
    bg_q2m = echo::View3D<echo::Real>("main.bg_q2m", state.n_ens, state.ny_tot, state.nx_tot);
    Kokkos::deep_copy(bg_t2m, state.sfc.t2m);
    Kokkos::deep_copy(bg_q2m, state.sfc.q2m);
}

void compute_screen_inc(const echo::Grid& grid,
                        const echo::View3D<echo::Real>& bg_t2m,
                        const echo::View3D<echo::Real>& bg_q2m,
                        const echo::State& state,
                        echo::View3D<echo::Real>& d_t2m,
                        echo::View3D<echo::Real>& d_q2m) {
    const int ne = grid.cfg.n_ens, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    d_t2m = echo::View3D<echo::Real>("main.d_t2m", ne, ny, nx);
    d_q2m = echo::View3D<echo::Real>("main.d_q2m", ne, ny, nx);
    auto t2 = state.sfc.t2m;
    auto q2 = state.sfc.q2m;
    Kokkos::parallel_for(
        "main.screen_inc",
        echo::make_policy_3d({0, 0, 0}, {ne, ny, nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            d_t2m(e, j, i) = t2(e, ng + j, ng + i) - bg_t2m(e, ng + j, ng + i);
            d_q2m(e, j, i) = q2(e, ng + j, ng + i) - bg_q2m(e, ng + j, ng + i);
        });
}

echo::View3D<echo::Real> compute_total_precip_mm(const echo::State& state) {
    if (state.precip_rain.size() == 0 && state.precip_ice.size() == 0) {
        return echo::View3D<echo::Real>{};
    }
    const int ne = state.n_ens, nyt = state.ny_tot, nxt = state.nx_tot;
    echo::View3D<echo::Real> ptot("main.precip_tot_mm", ne, nyt, nxt);
    const bool has_r = (state.precip_rain.size() > 0);
    const bool has_i = (state.precip_ice.size() > 0);
    auto pr = state.precip_rain;
    auto pi = state.precip_ice;
    Kokkos::parallel_for(
        "main.total_precip_mm",
        echo::make_policy_3d({0, 0, 0}, {ne, nyt, nxt}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            echo::Real v = echo::Real(0.0);
            if (has_r) v += Kokkos::max(echo::Real(0.0), pr(e, j, i));
            if (has_i) v += Kokkos::max(echo::Real(0.0), pi(e, j, i));
            ptot(e, j, i) = v;
        });
    return ptot;
}

echo::View3D<echo::Real> compute_precip_delta_mm(const echo::State& state,
                                                 const echo::View3D<echo::Real>& p0) {
    if (state.precip_rain.size() == 0 && state.precip_ice.size() == 0) {
        return echo::View3D<echo::Real>{};
    }
    const int ne = state.n_ens, nyt = state.ny_tot, nxt = state.nx_tot;
    const bool has_p0 = (p0.size() > 0 && p0.extent_int(0) == ne &&
                         p0.extent_int(1) == nyt && p0.extent_int(2) == nxt);
    echo::View3D<echo::Real> dp("main.precip_delta_mm", ne, nyt, nxt);
    const bool has_r = (state.precip_rain.size() > 0);
    const bool has_i = (state.precip_ice.size() > 0);
    auto pr = state.precip_rain;
    auto pi = state.precip_ice;
    Kokkos::parallel_for(
        "main.precip_delta_mm",
        echo::make_policy_3d({0, 0, 0}, {ne, nyt, nxt}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            echo::Real v = echo::Real(0.0);
            if (has_r) v += Kokkos::max(echo::Real(0.0), pr(e, j, i));
            if (has_i) v += Kokkos::max(echo::Real(0.0), pi(e, j, i));
            const echo::Real base = has_p0 ? p0(e, j, i) : echo::Real(0.0);
            dp(e, j, i) = Kokkos::max(echo::Real(0.0), v - base);
        });
    return dp;
}

bool run_cloud_analysis_if_enabled(const echo::Grid& grid,
                                   const echo::ReferenceState& ref,
                                   const std::string& mrms_goes_path,
                                   const std::string& fused_radar_path,
                                   const std::vector<echo::da::Observation>& obs,
                                   bool force_cloud,
                                   echo::State& state) {
    if (!force_cloud && mrms_goes_path.empty() && !has_cloud_obs(obs)) return false;
    echo::View2D<float> goes_bt;
    echo::View2D<uint8_t> echo_mask;
    if (!mrms_goes_path.empty() || !fused_radar_path.empty()) {
        echo::io::load_goes_ir_and_echo_mask(mrms_goes_path, grid, goes_bt, echo_mask, fused_radar_path);
    }
    auto cst = echo::io::apply_hrrr_cloud_analysis(grid, ref, state, goes_bt, echo_mask, obs);
    if (cst.n_goes_cleared_cols > 0 || cst.n_metar_cleared_cols > 0 || cst.n_stratus_built_cols > 0) {
        std::cout << "  CloudDA   : GSD Cloud Analysis (GOES_clr=" << cst.n_goes_cleared_cols
                  << ", METAR_clr=" << cst.n_metar_cleared_cols
                  << ", stratus_built=" << cst.n_stratus_built_cols << ")\n";
        return true;
    }
    return false;
}

void print_usage() {
    std::cout << "\nUsage:\n"
              << "  echo smoke [--rk3]                     Run 4-member ECHO (FFSL) smoke test (--rk3 for RK3-HEVI)\n"
              << "  echo info                              Print operational domain presets (incl. hrrr_hrdps_2km)\n"
              << "  echo config-init [options]             Generate a commented .toml config file\n"
              << "  echo config-check --config <file>      Validate a .toml config & print summary\n"
              << "  echo run [--config <file>] [options]   Run a real-case forecast / DA cycle\n"
              << "\nOptions for 'echo config-init':\n"
              << "  --preset <name>       hrrr_hrdps_2km | great_lakes_2km | north_america_stretched_gl2km |\n"
              << "                        north_america_6to12km | custom\n"
              << "  --out <file.toml>     Output path (prints to stdout if omitted)\n"
              << "\nOptions for 'echo config-check':\n"
              << "  --config <file.toml>  Path to ECHO TOML/INI config file\n"
              << "  --set <sec.key=val>   Apply inline override (repeatable)\n"
              << "\nOptions for 'echo run' (CLI flags override --config values):\n"
              << "  --config <file.toml>  Load full run configuration from TOML/INI file\n"
              << "  --dycore <name>       Dynamical core: ffsl (default) | rk3_hevi (reference baseline)\n"
              << "  --set <sec.key=val>   Inline config override, e.g. --set ffsl.enable_hazards=true (repeatable)\n"
              << "  --p3-2cat-ice         Enable Stage-B 2-category P3 ice (rimed graupel/hail + unrimed snow/cirrus)\n"
              << "  --p3-3mom-ice         Enable W3.3A 3-moment P3 ice reflectivity zi1/zi2 (dynamic shape mu_i)\n"
              << "  --smoke-aod           Enable W3.3B wildfire smoke tracer q_smoke (alias: --smoke-tracer)\n"
              << "  --smoke-rad           Enable W3.3B smoke SW/LW Delta-Eddington radiative feedback (implies --smoke-aod)\n"
              << "  --smoke-ccn           Enable W3.3B smoke CCN droplet-activation feedback (implies --smoke-aod)\n"
              << "  --surface-v5          Enable W3.1/W3.4 2-layer snow/canopy/FLake-lite/Urban surface physics\n"
              << "  --enable-spp / --no-spp  Toggle W4.2 GPU Stochastically Perturbed Parameterizations (SPP)\n"
              << "  --spec-nudge-tau <S>  Spectral nudging relaxation timescale [s] (default: 3600; enables nudging)\n"
              << "  --spec-nudge-per-member  Nudge each ensemble member individually instead of ensemble-mean-only\n"
              << "  --hybrid-envar <beta> Hybrid 3D/4D-EnVar ensemble covariance weight beta in [0, 1]\n"
              << "  --dual-res-envar      Enable W5.2 Dual-Resolution 10-20km->2km Hybrid EnVar (0 B VRAM when off)\n"
              << "  --dual-res-beta <B>   Dual-Res ensemble covariance weight beta in [0, 1] (default: 0.5)\n"
              << "  --dual-res-stride <S> Dual-Res coarse stride 5..10 (default: 5; auto-matched from NetCDF)\n"
              << "  --dual-res-members <N> Dual-Res coarse ensemble member count (default: 24)\n"
              << "  --dual-res-ens-nc <f> Coarse ECMWF ENS / GEPS NetCDF-4 for streaming 3D/4D DualRes-EnVar\n"
              << "  --dual-res-geps <f>   Alias for --dual-res-ens-nc\n"
              << "  --dual-res-4d / --no-dual-res-4d  Toggle true 4D-DualRes-EnVar on FGAT legs (default: ON)\n"
              << "  --multiscale-da       Enable 2-Pass Multi-Scale Cascade (Pass 1 synoptic + Pass 2 mesoscale)\n"
              << "  --multiscale-cascade  Alias for --multiscale-da\n"
              << "  --cloud-before-pass2 / --no-cloud-before-pass2  Run CloudDA before Pass 2 when cascade ON (default: ON)\n"
              << "  --var-topo-scale <m>  W5.4 3D-Var terrain-difference correlation scale [m] (default: 300; <=0 off)\n"
              << "  --no-var-coast-block  Disable W5.4 strict land/water coastline blocking in 3D-Var\n"
              << "  --var-outer-loops <N> W5.5 3D-Var nonlinear outer loops (default: 2)\n"
              << "  --no-varqc-huber      Disable W5.5 smooth Huber-norm Variational QC (VarQC)\n"
              << "  --varqc-huber-c <c>   W5.5 Huber VarQC transition cutoff [sigma] (default: 2.5)\n"
              << "  --varbc / --no-varbc  Toggle Online GOES ABI/MW Variational Bias Correction (VarBC, default: ON)\n"
              << "  --enable-mw-tb / --no-mw-tb  Toggle All-Sky Microwave Tb radiance DA (default: OFF)\n"
              << "  --varbc-file <path>   Load & persist VarBC JSON coefficients across cycles (read + write)\n"
              << "  --varbc-in <path>     Load initial VarBC JSON coefficients (defaults to <restart-in>.varbc.json)\n"
              << "  --varbc-out <path>    Save updated VarBC JSON coefficients (defaults to <restart-out>.varbc.json)\n"
              << "  --morphing-letkf / --no-morphing-letkf  Toggle Horizontal-SO(2) Morphing LETKF (default: ON)\n"
              << "  --cmra-sup1-blend     Enable CMRA V3.1 guarded two-way prior blend on support_class==1 gaps\n"
              << "  --out-profile <mode>  ForecastWriter output profile: full (default, ~56 vars) | core (~15 vars) | subhourly (6 vars)\n"
              << "  --init <file>         Input echo_init.nc (GDPS/RDPS/RAP/RRFS + WCPS/GLERL + DEM)\n"
              << "  --lbc <file>          Time-varying echo_lbc.nc for Davies boundary sponge & spectral nudging\n"
              << "  --obs <file>          SWOB-ML / buoy / sonde observations CSV\n"
              << "  --obs-4d <file>       Opt-in 4D-LETKF async obs CSV (recorded along leg, assimilated before restart-out)\n"
              << "  --det-3dvar           Force Deterministic Balanced GPU 3D-Var on cold-start / n_ens=1 runs\n"
              << "  --ls-blend-alpha <A>  Scale-selective 2D DCT-II parent blending weight on warm cycles [0..1]\n"
              << "  --caldas-soil-da      Enable CaLDAS/HRRR dRH2 -> root-zone q_soil & 3-layer T_soil feedback\n"
              << "  --cloud-analysis      Force GSD Cloud Analysis (GOES-IR + METAR Ceil/ClrSky, based on HRRR)\n"
              << "  --mrms-goes <file>    Full-domain MRMS+GOES NetCDF-4 (Pass A storm init + aloft clear-air)\n"
              << "  --lh-iau-radar <file> Guarded pre-forecast radar latent-heating IAU NetCDF-4 (pre-cycling only)\n"
              << "  --lh-iau-radar-end <f> Optional end-of-leg radar NetCDF-4 for moving-storm LH-IAU interpolation\n"
              << "  --lh-iau-minutes <M>  LH-IAU ramp duration [min] (default: min(duration, 15); hard cap <= 60)\n"
              << "  --boost-manifest <f>  JSON manifest for in-process causal sub-hourly FGAT pre-forecast boost legs\n"
              << "  --gridded-da <file>   Gridded DA: 4D multi-radar (u,v,dBZ,dual-pol) + Helmholtz balance (Pass B)\n"
              << "  --fused-radar <file>  Fused multi-radar CF-1.10 NetCDF-4 (u,v,w,dBZ,dual-pol)\n"
              << "  --radar-nudge         Enable Gridded DA (3D winds + dual-pol P3 + updraft/Helmholtz balance)\n"
              << "  --restart-in <file>   Warm-start ensemble state from previous cycle restart\n"
              << "  --restart-out <file>  Save ensemble restart state at end of run (15-min/1h cycling)\n"
              << "  --out <file>          Output CF-1.10 NetCDF-4 ensemble forecast (default: echo_forecast.nc)\n"
              << "  --subhourly-out <f>   Optional lean 6-var 2D subhourly NetCDF-4 (refl, t2m, q2m, p_sfc, pwat, gust)\n"
              << "  --subhourly-interval <sec>  Subhourly output cadence [s] (default: 900 = 15 min)\n"
              << "  --n-ens <N>           Ensemble member count (default: 16; 1 = deterministic)\n"
              << "  --hours <H>           Forecast duration in hours (default: 6.0)\n"
              << "  --minutes <M>         Forecast duration in minutes (overrides --hours)\n"
              << "  --dt <sec>            Macro-timestep [s] (default: 60.0 FFSL; 10.0 RK3-HEVI)\n"
              << "  --out-interval <sec>  Forecast output cadence [s] (default: 1800)\n"
              << "  --iau-steps <N>       IAU ramp steps after warm-cycle LETKF analysis (default: 10)\n"
              << "  --horiz-loc <m>       LETKF horizontal localization half-width [m] (default: 40000)\n"
              << "  --no-letkf            Skip LETKF / 4D-MM-LETKF assimilation even if obs are supplied\n"
              << "  --no-stochastic       Disable SPPT/SKEB stochastic perturbations\n"
              << "  --members-mode <mode> 4D member export mode: all (default) | radar | none\n"
              << "  --no-members          Alias for --members-mode none (PMM & 40 km NMEP still written)\n"
              << "  --compress <codec>    NetCDF-4 compression: deflate (default) | zstd | none\n"
              << "  --io-sync-interval <N> Call nc_sync every N output frames (default: 4; 0 = close only)\n"
              << "  --seed <int>          PRNG seed for ensemble IC & SPPT/SKEB (default: 424242)\n";
}

void print_config_summary(const echo::RunConfig& rcfg, const std::vector<std::string>& warnings) {
    auto est = echo::estimate_config_memory_mb(rcfg);
    std::cout << "\n[ECHO Config Summary]\n"
              << "  Preset    : " << rcfg.preset << "\n"
              << "  Grid      : " << rcfg.grid.nx << " x " << rcfg.grid.ny << " x " << rcfg.grid.nz
              << " (dx=" << std::fixed << std::setprecision(0) << rcfg.grid.dx
              << " m, z_top=" << rcfg.grid.z_top << " m, n_ens=" << rcfg.grid.n_ens
              << (rcfg.grid.enable_horiz_stretch ? ", C^2 stretched" : ", uniform") << ")\n"
              << "  Dynamics  : dycore=" << echo::to_string(rcfg.model.dycore)
              << ", dt=" << std::setprecision(1) << rcfg.model.dt << " s";
    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        std::cout << ", 0 acoustic substeps";
    } else {
        std::cout << ", n_acoustic=" << rcfg.model.n_acoustic;
    }
    std::cout << ", spectral_nudging=" << (rcfg.model.enable_spectral_nudging ? "ON" : "OFF") << "\n";

    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        const auto& g = rcfg.model.ffsl;
        std::cout << "  FFSL Core : alpha_si=" << std::setprecision(2) << g.alpha_si
                  << ", n_fast=" << g.n_fast_modes
                  << ", cheb=" << g.cheb_outer_iters << "x" << g.cheb_local_sweeps
                  << ", duhamel=" << (g.enable_duhamel ? "ON" : "OFF")
                  << ", qdeim=" << (g.enable_qdeim ? "ON" : "OFF")
                  << ", wet_p3=" << (g.enable_wet_p3_compaction ? "ON" : "OFF")
                  << ", hazards_500m=" << (g.enable_hazards ? "ON" : "OFF") << "\n";
    }

    std::cout << "  Physics   : turb=" << (rcfg.model.enable_turbulence ? "ON" : "OFF")
              << ", pbl=" << (rcfg.model.enable_pbl_tke ? "ON" : "OFF")
              << ", sfc=" << (rcfg.model.enable_surface ? "ON" : "OFF")
              << ", sfc_v5=" << (rcfg.model.enable_surface_v5 ? "ON" : "OFF")
              << ", rad=" << (rcfg.model.enable_radiation ? "ON" : "OFF")
              << ", p3=" << (rcfg.model.enable_microphysics ? "ON" : "OFF")
              << ", p3_2cat=" << (rcfg.model.enable_p3_2cat_ice ? "ON" : "OFF")
              << ", p3_3mom=" << (rcfg.model.enable_p3_3mom_ice ? "ON" : "OFF")
              << ", smoke=" << (rcfg.model.enable_smoke_tracer ? "ON" : "OFF") << "\n"
              << "  Ensemble  : sppt=" << (rcfg.model.enable_sppt ? "ON" : "OFF")
              << ", skeb=" << (rcfg.model.enable_skeb ? "ON" : "OFF")
              << ", spp=" << ((rcfg.model.enable_spp || rcfg.spp.enabled) ? "ON" : "OFF")
              << ", out_profile=" << echo::to_string(rcfg.io.out_profile) << "\n";

    std::cout << "  LETKF/IAU : " << (rcfg.letkf.enabled ? "ON" : "OFF")
              << " (iau_steps=" << rcfg.letkf.iau_steps
              << ", horiz_loc=" << std::setprecision(0) << rcfg.letkf.horiz_loc_m << " m)\n"
              << "  Horizon   : " << std::setprecision(2) << (rcfg.io.duration_s / 3600.0)
              << " h (output every " << std::setprecision(0) << rcfg.io.out_interval_s << " s)\n"
              << "  Est. Mem  : " << std::setprecision(1) << est.total_mb / 1024.0
              << " GiB total (" << std::setprecision(0) << est.bytes_per_cell
              << " B/cell: state=" << std::setprecision(1) << est.state_mb / 1024.0
              << ", grid+ref=" << est.grid_ref_mb / 1024.0
              << ", lbc=" << est.lbc_mb / 1024.0
              << ", dycore=" << est.dycore_mb / 1024.0 << " GiB)\n";

    for (const auto& w : warnings) {
        std::cout << "  [WARN] " << w << "\n";
    }
}

int run_config_init(int argc, char* argv[]) {
    std::string preset = "great_lakes_2km";
    std::string out_path;

    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--preset" && a + 1 < argc) {
            preset = argv[++a];
        } else if (arg == "--out" && a + 1 < argc) {
            out_path = argv[++a];
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "[ECHO] Unknown option for config-init: " << arg << "\n";
            return 1;
        }
    }

    echo::RunConfig cfg;
    if (!echo::make_preset_config(preset, cfg)) {
        std::cerr << "[ECHO] Unknown preset '" << preset << "'.\n";
        return 1;
    }

    if (out_path.empty()) {
        std::cout << "\n" << echo::serialize_config_toml(cfg);
        return 0;
    }

    std::string err;
    if (!echo::write_config_file(out_path, cfg, err)) {
        std::cerr << "[ECHO] " << err << "\n";
        return 1;
    }
    std::cout << "\n[ECHO] Wrote config preset '" << preset << "' -> " << out_path << "\n";
    return 0;
}

int run_config_check(int argc, char* argv[]) {
    std::string config_path;
    std::vector<std::string> overrides;

    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--config" && a + 1 < argc) {
            config_path = argv[++a];
        } else if (arg == "--set" && a + 1 < argc) {
            overrides.push_back(argv[++a]);
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        } else {
            std::cerr << "[ECHO] Unknown option for config-check: " << arg << "\n";
            return 1;
        }
    }

    if (config_path.empty()) {
        std::cerr << "[ECHO] --config <file.toml> is required for 'echo config-check'.\n";
        return 1;
    }

    echo::RunConfig cfg;
    echo::make_preset_config("great_lakes_2km", cfg);
    std::string err;
    if (!echo::load_config_file(config_path, cfg, err)) {
        std::cerr << "[ECHO] Config parse error: " << err << "\n";
        return 1;
    }
    for (const auto& ov : overrides) {
        if (!echo::apply_config_override(cfg, ov, err)) {
            std::cerr << "[ECHO] Override error: " << err << "\n";
            return 1;
        }
    }

    std::vector<std::string> warnings;
    if (!echo::validate_config(cfg, warnings, err)) {
        std::cerr << "[ECHO] Config validation FAILED: " << err << "\n";
        return 1;
    }

    print_config_summary(cfg, warnings);
    std::cout << "\n[ECHO] Config OK.\n";
    return 0;
}

bool should_use_det_3dvar(const std::vector<echo::da::Observation>& obs, bool force_det_3dvar) {
    if (force_det_3dvar) return true;
    for (const auto& o : obs) {
        const auto tp = static_cast<echo::da::ObsType>(o.type);
        if (tp == echo::da::ObsType::Psfc || tp == echo::da::ObsType::U3D ||
            tp == echo::da::ObsType::V3D || tp == echo::da::ObsType::T3D ||
            tp == echo::da::ObsType::Theta3D || tp == echo::da::ObsType::Qv3D ||
            tp == echo::da::ObsType::IPW || echo::da::is_col_jac_obs(tp)) {
            return true;
        }
    }
    return false;
}

int run_real_case_ffsl(const echo::RunConfig& rcfg,
                       const Tier1CLIOptions& t1 = Tier1CLIOptions{}) {
    const std::string& lh_iau_radar_path     = t1.lh_iau_radar_path;
    const std::string& lh_iau_radar_end_path = t1.lh_iau_radar_end_path;
    const double       lh_iau_minutes        = t1.lh_iau_minutes;
    const std::string& obs_4d_path           = t1.obs_4d_path;
    const bool         force_det_3dvar       = t1.force_det_3dvar;
    const double       ls_blend_alpha        = t1.ls_blend_alpha;
    const bool         enable_caldas_soil_da = t1.enable_caldas_soil_da;
    const bool         enable_cloud_analysis = t1.enable_cloud_analysis;
    const std::string& init_path        = rcfg.io.init_path;
    const std::string& lbc_path         = rcfg.io.lbc_path;
    const std::string& obs_path         = rcfg.io.obs_path;
    const std::string& mrms_goes_path   = rcfg.io.mrms_goes_path;
    const std::string& fused_radar_path = rcfg.io.fused_radar_path;
    const std::string& restart_in_path  = rcfg.io.restart_in_path;
    const std::string& restart_out_path = rcfg.io.restart_out_path;
    const std::string& out_path         = rcfg.io.out_path;

    const int      n_ens              = rcfg.grid.n_ens;
    const double   duration_s         = rcfg.io.duration_s;
    const double   dt                 = rcfg.model.dt;
    const double   out_interval_s     = rcfg.io.out_interval_s;
    const int      iau_steps          = rcfg.letkf.iau_steps;
    const bool     enable_letkf       = rcfg.letkf.enabled;
    const bool     enable_radar_nudge = rcfg.io.radar_nudge;
    const echo::MembersExportMode members_mode = rcfg.io.members_mode;
    const uint64_t seed               = rcfg.model.rng_seed;

    if (init_path.empty()) {
        std::cerr << "[ECHO] --init <echo_init.nc> (or [io] init in --config) is required for 'echo run'.\n";
        print_usage();
        return 1;
    }

    // 1. Load real-case init file (Grid + SLEVE + ReferenceState + State + SurfaceState)
    echo::io::CaseMetadata meta;
    std::unique_ptr<echo::Grid> grid;
    std::unique_ptr<echo::ReferenceState> ref;
    std::unique_ptr<echo::State> state;
    if (!echo::io::load_init_netcdf(init_path, n_ens, meta, grid, ref, state)) {
        return 1;
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_2cat_ice) {
        state->enable_p3_2cat_storage();
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_3mom_ice) {
        state->allocate_p3_3mom();
    }
    if (rcfg.model.enable_smoke_tracer) {
        state->allocate_smoke();
        state->allocate_smoke_dep();
    }

    std::cout << "\n[ECHO FFSL Run] Loaded " << init_path << " (" << meta.source_model << ", valid "
              << meta.valid_time_utc << ")\n";
    std::cout << "  Grid      : " << grid->cfg.nx << " x " << grid->cfg.ny << " x " << grid->cfg.nz
              << " (dx=" << std::fixed << std::setprecision(0) << grid->cfg.dx
              << " m, z_top=" << grid->cfg.z_top << " m, n_ens=" << grid->cfg.n_ens
              << ", state=" << std::setprecision(1) << state->memory_mb() << " MB)\n";

    // 2. Optional warm-cycling restart (stash compact n_ens=1 parent IC if --ls-blend-alpha > 0)
    bool warm_started = false;
    bool restart_has_sfc_diag = false;
    std::unique_ptr<echo::State> parent_ic;
    if (!restart_in_path.empty()) {
        if (ls_blend_alpha > 0.0) {
            // Allocate ONLY the 3-4 views read by apply_large_scale_blend (7.35 GiB vs 32.5 GiB full State!)
            parent_ic = std::make_unique<echo::State>();
            parent_ic->n_ens  = 1;
            parent_ic->nz     = state->nz;
            parent_ic->ny_tot = state->ny_tot;
            parent_ic->nx_tot = state->nx_tot;
            parent_ic->u = echo::View4D<echo::Real>("parent.u", 1, state->nz, state->ny_tot, state->nx_tot + 1);
            parent_ic->v = echo::View4D<echo::Real>("parent.v", 1, state->nz, state->ny_tot + 1, state->nx_tot);
            parent_ic->theta_p = echo::View4D<echo::Real>("parent.theta_p", 1, state->nz, state->ny_tot, state->nx_tot);
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->u, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->v, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            Kokkos::deep_copy(
                Kokkos::subview(parent_ic->theta_p, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                Kokkos::subview(state->theta_p, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            if (rcfg.model.enable_microphysics) {
                parent_ic->qv = echo::View4D<echo::Real>("parent.qv", 1, state->nz, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(
                    Kokkos::subview(parent_ic->qv, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL),
                    Kokkos::subview(state->qv, 0, Kokkos::ALL, Kokkos::ALL, Kokkos::ALL));
            }
        }
        if (echo::io::load_restart_netcdf(restart_in_path, *grid, *state, ref.get(), &restart_has_sfc_diag)) {
            warm_started = true;
            std::cout << "  Warm Start: Loaded restart state from " << restart_in_path
                      << " (t=" << state->sim_time_s << " s)\n";
            // P18-PIPE1: Zero cycle accumulators (precip_rain/ice, smoke_*_dep) on --restart-in handoff
            state->zero_cycle_accumulators();
            state->sim_time_s = 0.0;
        } else {
            parent_ic.reset();
            std::cerr << "[ECHO] Warning: Failed to load restart " << restart_in_path
                      << "; proceeding with cold start.\n";
        }
    }

    // 3. Finalize operational ModelConfig & FfslSettings from RunConfig + init metadata
    echo::ModelConfig mcfg = rcfg.model;
    mcfg.dycore = echo::DycoreType::FFSL;
    mcfg.start_day_of_year = static_cast<int>(std::lround(meta.day_of_year));
    mcfg.start_utc_seconds = meta.utc_hour * 3600.0;
    mcfg.enable_sppt = rcfg.model.enable_sppt && (n_ens > 1);
    mcfg.enable_skeb = rcfg.model.enable_skeb && (n_ens > 1);
    mcfg.enable_spp  = (rcfg.model.enable_spp || rcfg.spp.enabled) && (n_ens > 1);

    // Clamp n_fast_modes cleanly if the loaded init file has fewer vertical levels than preset
    echo::FfslSettings gcfg = mcfg.ffsl;
    gcfg.n_fast_modes = std::max(1, std::min(grid->cfg.nz, gcfg.n_fast_modes));

    // 4. Balanced zero-mean IC perturbations for cold-started ensembles
    if (n_ens > 1 && !warm_started) {
        echo::ensemble::StochasticEngine::add_ic_perturbations(
            *grid, *state, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), seed, 8, ref.get());
        echo::ffsl::hydrostatic_terrain_rebalance(*grid, *ref, *state, true);
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/true);
        std::cout << "  Ensemble  : Generated " << n_ens << " hydrostatically balanced IC members\n";
    } else if (!warm_started || !restart_has_sfc_diag) {
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
    }

    // 5. Load surface/upper-air obs CSV.
    //    - On cold starts (!warm_started) or deterministic runs (n_ens == 1 / --no-letkf):
    //      apply spread-preserving ensemble-mean Barnes/OI (eliminates GDPS surface bias, couples
    //      t_skin/t_soil/PBL, preserves 100% ensemble spread, and avoids redundant zero-spread cold LETKF).
    //    - On warm-started ensembles (warm_started && enable_letkf && n_ens >= 2):
    //      flow-dependent 4D-MM-LETKF runs BEFORE Gridded DA using genuine forecast error covariances.
    std::vector<echo::da::Observation> all_obs;
    int holdout_skipped = 0;
    if (!obs_path.empty()) {
        if (echo::io::load_obs_csv(obs_path, *grid, all_obs, &holdout_skipped)) {
            std::cout << "  Obs CSV   : Loaded " << all_obs.size() << " observations from " << obs_path
                      << " (" << holdout_skipped << " blind holdout stations excluded)\n";
        }
    }
    // 6. Initialize ECHO 3D semi-implicit FFSL dynamical core (with SPPT/SKEB/SPP & 3D SLEVE Helmholtz)
    echo::ffsl::Ffsl3DDycore dycore(*grid, *ref, mcfg, gcfg);
    if (mcfg.enable_spp && n_ens > 1) {
        echo::ensemble::SPPConfig spp_cfg{};
        spp_cfg.enable_spp     = true;
        spp_cfg.tau_s          = rcfg.spp.tau_s;
        spp_cfg.sigma_r_skin   = rcfg.spp.sigma_r_skin;
        spp_cfg.sigma_z0       = rcfg.spp.sigma_z0;
        spp_cfg.sigma_edmf_ent = rcfg.spp.sigma_edmf_ent;
        spp_cfg.sigma_p3_rime  = rcfg.spp.sigma_p3_rime;
        spp_cfg.sigma_p3_auto  = rcfg.spp.sigma_p3_auto;
        spp_cfg.log_cap        = rcfg.spp.log_cap;
        dycore.configure_spp(spp_cfg);
    }

    // 6a. Optional scale-selective 2D DCT-II parent large-scale blending BEFORE DA (warm cycles)
    if (warm_started && parent_ic && ls_blend_alpha > 0.0) {
        dycore.import_from_state(*state);
        dycore.apply_large_scale_blend(*state, *parent_ic, ls_blend_alpha);
        parent_ic.reset();
        std::cout << "  LS-Blend  : Applied 2D DCT-II large-scale parent blend (alpha="
                  << std::fixed << std::setprecision(2) << ls_blend_alpha << ", 600-1200 km)\n";
    } else {
        parent_ic.reset();
    }

    bool use_iau = false;
    bool caldas_iau_pending = false;
    echo::View3D<echo::Real> caldas_dt2m, caldas_dq2m;
    echo::da::IAUIncrement iau_inc;

    // Persistent Online GOES ABI VarBC state (explicit --varbc-in/--varbc-out/--varbc-file or restart sidecar)
    const std::string eff_varbc_in = !t1.varbc_in_path.empty()
                                         ? t1.varbc_in_path
                                         : (!t1.varbc_file_path.empty()
                                                ? t1.varbc_file_path
                                                : (!restart_in_path.empty() ? (restart_in_path + ".varbc.json") : ""));
    const std::string eff_varbc_out = !t1.varbc_out_path.empty()
                                          ? t1.varbc_out_path
                                          : (!t1.varbc_file_path.empty()
                                                 ? t1.varbc_file_path
                                                 : (!restart_out_path.empty() ? (restart_out_path + ".varbc.json") : ""));
    echo::io::VarBCState varbc_state{};
    varbc_state.enabled = t1.enable_varbc;
    bool varbc_loaded = false;
    bool varbc_updated = false;
    if (t1.enable_varbc && !eff_varbc_in.empty() && echo::io::load_varbc_state(eff_varbc_in, varbc_state)) {
        varbc_loaded = true;
        varbc_state.enabled = t1.enable_varbc;
        std::cout << "  VarBC     : Loaded persistent ABI bias state from " << eff_varbc_in
                  << " (c0=[" << std::fixed << std::setprecision(2)
                  << varbc_state.beta[0][0] << ", " << varbc_state.beta[1][0] << ", "
                  << varbc_state.beta[2][0] << ", " << varbc_state.beta[3][0] << "] K)\n";
    }
    auto save_varbc_now = [&](const char* tag) {
        if (!eff_varbc_out.empty() && t1.enable_varbc &&
            (varbc_updated || !t1.varbc_file_path.empty() || !t1.varbc_out_path.empty())) {
            if (echo::io::save_varbc_state(eff_varbc_out, varbc_state)) {
                std::cout << "  VarBC     : Saved ABI bias state (" << tag << ", beta0=["
                          << std::fixed << std::setprecision(2)
                          << varbc_state.beta[0][0] << ", " << varbc_state.beta[1][0] << ", "
                          << varbc_state.beta[2][0] << ", " << varbc_state.beta[3][0]
                          << "] K) -> " << eff_varbc_out << "\n";
            } else {
                std::cerr << "[ECHO] Warning: Failed to save VarBC state to " << eff_varbc_out << "\n";
            }
        }
    };

    // 6b. Open optional time-varying Davies LBC & spectral-nudging streamer early so any
    //     in-process Boost Period shares the exact same LBC stream aligned with init start time.
    echo::io::LBCStreamer lbc;
    if (!lbc_path.empty()) {
        if (!lbc.open(lbc_path, *grid, mcfg.davies_width) || !lbc.update(0.0, *ref, *state)) {
            std::cerr << "[ECHO FFSL] ERROR: Failed to load valid LBC stream from " << lbc_path << "\n";
            return 1;
        }
        std::cout << "  LBC Stream: Opened " << lbc_path << " (" << lbc.num_times() << " time levels)\n";
    }

    // 6c. Optional In-Process Causal Sub-Hourly Pre-Forecast Boost Period with FGAT (--boost-manifest)
    //     Zero restart I/O, zero extra VRAM; 0-cost no-op when --boost-manifest is omitted.
    double boost_offset_s = 0.0;
    std::string boost_last_mrms_goes;
    if (!t1.boost_manifest_path.empty()) {
        std::vector<echo::io::BoostLegConfig> boost_legs;
        echo::io::BoostManifestMeta boost_meta{};
        if (!echo::io::load_boost_manifest(t1.boost_manifest_path, boost_legs, &boost_meta)) {
            std::cerr << "[ECHO] Failed to load boost manifest: " << t1.boost_manifest_path << "\n";
            return 1;
        }
        Tier1CLIOptions boost_t1 = t1;
        if (boost_t1.dual_res_geps_path.empty() && !boost_meta.ecmwf_ens_path.empty()) {
            boost_t1.dual_res_geps_path = boost_meta.ecmwf_ens_path;
            if (!boost_t1.dual_res_stride_explicit && boost_meta.ecmwf_ens_stride >= 2) {
                boost_t1.dual_res_stride = boost_meta.ecmwf_ens_stride;
            }
            if (!boost_t1.dual_res_members_explicit && boost_meta.ecmwf_ens_members >= 2) {
                boost_t1.dual_res_members = boost_meta.ecmwf_ens_members;
            }
        }
        std::cout << "\n[Boost Period] Running " << boost_legs.size()
                  << " causal in-process pre-forecast legs from " << t1.boost_manifest_path;
        if (boost_t1.enable_multiscale_da) {
            std::cout << " [2-Pass Multiscale Cascade"
                      << (boost_t1.cloud_before_pass2 ? " + CloudDA-before-Pass2" : "") << "]";
        }
        std::cout << "\n";
        dycore.import_from_state(*state);

        // Persist DualRes-EnVar operator, CoarseEnsembleStepper & static 2D surface norm caches
        // across boost legs (all freed before free forecast starts -> 0 B extra free-forecast VRAM).
        std::unique_ptr<echo::da::DualResEnVarOp> boost_dual_op;
        std::unique_ptr<echo::da::CoarseEnsembleStepper> boost_dual_stepper;
        echo::io::StaticSfcVarCache boost_sfc_cache;
        echo::io::StaticSfcVarCache boost_sfc_cache_p2;
        const echo::io::MultiscaleCascadeConfig cascade_cfg{};
        bool abi_varbc_started = (warm_started || varbc_loaded);
        bool mw_varbc_started  = (warm_started || varbc_loaded);

        for (size_t lidx = 0; lidx < boost_legs.size(); ++lidx) {
            const auto& leg = boost_legs[lidx];
            const auto rr = echo::io::compute_rapid_refresh_scale(leg);
            const double leg_dur_s = std::max(0.0, leg.duration_min * 60.0);
            const int leg_steps = std::max(0, static_cast<int>(std::llround(leg_dur_s / dt)));
            const double leg_start_t_s = state->sim_time_s;
            std::cout << "  [Boost Leg " << (lidx + 1) << "/" << boost_legs.size()
                      << "] duration=" << std::fixed << std::setprecision(1) << leg.duration_min
                      << " min (" << leg_steps << " steps), fgat=" << (leg.use_fgat ? "ON" : "OFF");
            if (rr.is_rapid_refresh) std::cout << ", rapid_refresh=ON";
            if (!leg.obs_csv.empty()) std::cout << ", obs=" << leg.obs_csv;
            if (!leg.mrms_goes.empty()) std::cout << ", mrms=" << leg.mrms_goes;
            if (!leg.lh_iau_radar.empty()) std::cout << ", lh_iau=" << leg.lh_iau_radar;
            std::cout << "\n" << std::flush;

            // Ensure DualRes operator is ready BEFORE leg integration so Mode B can snapshot t_start
            Tier1CLIOptions leg_t1 = boost_t1;
            if (!leg.ecmwf_ens_path.empty()) {
                leg_t1.dual_res_geps_path = leg.ecmwf_ens_path;
            }
            if (leg_t1.enable_dual_res_envar && leg_t1.dual_res_beta > 1.0e-12) {
                const bool need_fine_refresh =
                    (boost_dual_op && !boost_dual_stepper && leg_t1.dual_res_geps_path.empty());
                if (!boost_dual_op || need_fine_refresh) {
                    init_optional_dual_res_envar(*grid, *ref, *state, leg_t1, boost_dual_op, boost_dual_stepper);
                }
                if (boost_dual_stepper && boost_dual_op && leg_dur_s > 0.0) {
                    boost_dual_op->snapshot_start_endpoint();
                }
            }

            std::vector<echo::da::Observation> leg_obs;
            echo::da::EnsembleObsTrajectory fgat_traj;
            bool fgat_end_relative = false;
            if (!leg.obs_csv.empty()) {
                int leg_ho = 0;
                if (echo::io::load_obs_csv(leg.obs_csv, *grid, leg_obs, &leg_ho) && !leg_obs.empty()) {
                    std::cout << "    Obs CSV : Loaded " << leg_obs.size() << " obs (" << leg_ho << " holdout skipped)\n";
                    if (leg.use_fgat && leg_steps > 0) {
                        echo::io::ObsPreprocessConfig pcfg{};
                        auto leg_obs_qc = echo::io::preprocess_and_qc_obs(*grid, *ref, *state, leg_obs, pcfg, nullptr);
                        if (!leg_obs_qc.empty()) {
                            double min_obs_t = 0.0;
                            for (const auto& ob : leg_obs_qc) {
                                const double ot = static_cast<double>(ob.time_s);
                                if (std::isfinite(ot)) min_obs_t = std::min(min_obs_t, ot);
                            }
                            fgat_end_relative = (min_obs_t < -0.5 * dt);
                            fgat_traj = echo::da::EnsembleObsTrajectory(leg_obs_qc, n_ens);
                            const double t_rec0 = fgat_end_relative ? (0.0 - leg_dur_s) : 0.0;
                            (void)echo::da::record_obs_slot(*grid, *ref, *state, t_rec0, 0.5 * dt, fgat_traj);
                        }
                    }
                }
            }

            echo::io::RadarLatentHeatingIAU leg_lh_iau;
            const bool has_leg_waypoints = !leg.lh_iau_radar_waypoints.empty();
            if ((!leg.lh_iau_radar.empty() || has_leg_waypoints) && leg_steps > 0) {
                echo::io::LatentHeatingIAUConfig lh_cfg;
                const bool has_moving_end = !leg.lh_iau_radar_end.empty() || (leg.lh_iau_radar_waypoints.size() >= 2u);
                const double default_lh_min = has_moving_end ? 60.0 : 15.0;
                const double req_min = (leg.lh_iau_minutes >= 0.0)
                                           ? leg.lh_iau_minutes
                                           : std::min(leg.duration_min, default_lh_min);
                lh_cfg.duration_s = std::max(0.0, std::min(60.0, req_min)) * 60.0;
                lh_cfg.end_time_s = leg_dur_s;
                // Warm-leg de-stacking: on warm Legs 3-4 (or warm-started cycles), keep moisture-only
                // sub-freezing stratiform maintenance (0 K stratiform warming, tau=3600 s, T < 0 C only)
                // and trim cumulative convective warming cap 0.95 -> 0.65 K.
                if (warm_started || lidx >= 2) {
                    lh_cfg.enable_stratiform_maint = true;
                    lh_cfg.strat_rate_scale        = 0.0;
                    lh_cfg.strat_max_cum_dth_k     = 0.0;
                    lh_cfg.strat_qv_tau_s          = 3600.0;
                    lh_cfg.strat_qv_cold_only      = true;
                    lh_cfg.max_cum_dth_k           = 0.65;
                }
                if (rr.is_rapid_refresh) {
                    lh_cfg.max_cum_dth_k *= rr.lh_iau_dth_scale;
                }
                bool loaded_end = false;
                bool lh_ok = false;
                if (has_leg_waypoints) {
                    std::vector<std::pair<double, std::string>> wp_s;
                    wp_s.reserve(leg.lh_iau_radar_waypoints.size());
                    const size_t n_wp = leg.lh_iau_radar_waypoints.size();
                    for (size_t wi = 0; wi < n_wp; ++wi) {
                        const auto& wp = leg.lh_iau_radar_waypoints[wi];
                        if (wp.path.empty()) continue;
                        const double t_s = (wp.time_min >= 0.0)
                                               ? (wp.time_min * 60.0)
                                               : ((n_wp > 1u)
                                                      ? (leg_dur_s * static_cast<double>(wi) / static_cast<double>(n_wp - 1u))
                                                      : 0.0);
                        wp_s.emplace_back(t_s, wp.path);
                    }
                    if (!wp_s.empty() && leg_lh_iau.init_waypoints(wp_s, *grid, lh_cfg)) {
                        lh_ok = true;
                        loaded_end = leg_lh_iau.has_end_reflectivity();
                    }
                }
                if (!lh_ok && !leg.lh_iau_radar.empty()) {
                    if (leg_lh_iau.init(leg.lh_iau_radar, *grid, lh_cfg)) {
                        lh_ok = true;
                        if (!leg.lh_iau_radar_end.empty()) {
                            loaded_end = leg_lh_iau.set_end_reflectivity(leg.lh_iau_radar_end, *grid);
                        }
                    }
                }
                if (lh_ok && leg_lh_iau.is_active()) {
                    std::cout << "    LH-IAU  : Active (" << std::fixed << std::setprecision(1)
                              << (leg_lh_iau.duration_s() / 60.0) << " min, echo_cells="
                              << leg_lh_iau.num_echo_cells() << ", moving_end="
                              << (loaded_end ? "ON" : "OFF");
                    if (rr.is_rapid_refresh) {
                        std::cout << ", dth_cap=" << std::setprecision(3) << lh_cfg.max_cum_dth_k << " K";
                    }
                    if (leg_lh_iau.num_waypoints() >= 3u) {
                        std::cout << ", waypoints=" << leg_lh_iau.num_waypoints();
                    }
                    std::cout << ")\n";
                }
            }

            echo::View3D<echo::Real> leg_p0_mm;
            if (enable_caldas_soil_da && mcfg.enable_surface && leg_steps > 0 && !leg.obs_csv.empty()) {
                leg_p0_mm = compute_total_precip_mm(*state);
            }

            for (int s = 1; s <= leg_steps; ++s) {
                const double leg_t_before = static_cast<double>(s - 1) * dt;
                if (lbc.is_open()) {
                    lbc.update(state->sim_time_s, *ref, *state);
                }
                if (leg_lh_iau.is_active() && leg_lh_iau.apply_step(leg_t_before, dt, *grid, *ref, *state)) {
                    dycore.invalidate_halos();
                }
                dycore.step(*state, dt);
                if (leg.use_fgat && fgat_traj.n_obs > 0) {
                    const double leg_t_after = static_cast<double>(s) * dt;
                    const double t_rec = fgat_end_relative ? (leg_t_after - leg_dur_s) : leg_t_after;
                    (void)echo::da::record_obs_slot(*grid, *ref, *state, t_rec, 0.5 * dt, fgat_traj);
                }
            }
            leg_lh_iau = echo::io::RadarLatentHeatingIAU{};  // Release LH-IAU buffers before leg-end DA
            const double leg_end_t_s = state->sim_time_s;

            // Refresh steering winds, advance CoarseEnsembleStepper & configure 4D-DualRes leg window
            if (boost_dual_stepper && boost_dual_op && leg_dur_s > 0.0) {
                boost_dual_stepper->refresh_bg_winds(*grid, *state);
                boost_dual_stepper->step(leg_dur_s);
                boost_dual_stepper->bind_to_operator(*boost_dual_op);
            }
            if (boost_dual_op) {
                boost_dual_op->set_leg_4d_window(leg_start_t_s, leg_end_t_s);
            }

            // Helper lambda for Pass-A MRMS + Pass-B GriddedDA + CloudDA (reused in both legacy & cascade ordering)
            auto run_leg_radar_and_cloud_da = [&]() {
                const bool leg_has_rad_or_cld = (!leg.mrms_goes.empty() || !leg.fused_radar.empty() ||
                                                 enable_cloud_analysis || has_cloud_obs(leg_obs));
                PreRadarScreenSnap leg_pr_snap;
                if (leg_has_rad_or_cld && mcfg.enable_surface) {
                    leg_pr_snap = snapshot_pre_radar_screen(*state);
                }
                bool leg_rad_mod = false;
                if (!leg.mrms_goes.empty()) {
                    echo::io::FusedRadarConfig mcfg_rad;
                    const bool is_warm_leg = (warm_started || lidx > 0);
                    mcfg_rad.nudge_weight =
                        (!is_warm_leg) ? 0.85
                                       : ((lidx + 1 < boost_legs.size()) ? rr.mrms_interm_weight : 0.52);
                    if (is_warm_leg) {
                        mcfg_rad.stratiform_qv_weight = 0.0;
                        mcfg_rad.core_qv_weight       = 0.25;
                    }
                    mcfg_rad.clear_air_z_min_m   = 800.0;
                    mcfg_rad.clear_air_qv_cap_rh = 0.85;
                    if (echo::io::apply_fused_radar_nudging(leg.mrms_goes, *grid, *ref, mcfg_rad, *state)) {
                        leg_rad_mod = true;
                    }
                }
                if (!leg.fused_radar.empty()) {
                    echo::io::GriddedDAConfig gda_cfg;
                    gda_cfg.projection_dt_s         = dt;
                    gda_cfg.enable_sup1_prior_blend = leg_t1.cmra_sup1_blend;
                    echo::io::GriddedDAStats gda_st;
                    if (echo::io::apply_gridded_radar_da(
                            leg.fused_radar, *grid, *ref, gda_cfg, *state, &dycore.helmholtz(), &gda_st,
                            &dycore.scratch_rhs(), &dycore.scratch_dphi())) {
                        leg_rad_mod = true;
                    }
                }
                if (run_cloud_analysis_if_enabled(*grid, *ref, leg.mrms_goes, leg.fused_radar, leg_obs,
                                                  enable_cloud_analysis, *state)) {
                    leg_rad_mod = true;
                }
                if (leg_rad_mod && mcfg.enable_surface) {
                    sync_surface_preserving_untouched(*grid, *ref, mcfg, leg_pr_snap, *state);
                }
            };

            const bool run_cascade_leg = (leg_t1.enable_multiscale_da && !leg_obs.empty());
            const bool cloud_before_p2_leg = (run_cascade_leg && leg_t1.cloud_before_pass2);

            // Leg-end balanced 3D-Var / 4D-DualRes-EnVar (1-pass legacy OR 2-Pass Multi-Scale Cascade)
            if (!leg_obs.empty()) {
                const bool use_fgat_now = (leg.use_fgat && fgat_traj.n_obs > 0 && fgat_traj.count_recorded() > 0);
                echo::View3D<echo::Real> b_t2m, b_q2m, b_thp0;
                SoilSkinSnap b_sfc_snap;
                if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, b_t2m, b_q2m);
                if (mcfg.enable_surface) {
                    b_sfc_snap = snapshot_soil0_skin(*state);
                    b_thp0 = snapshot_k0_thp(*state);
                }

                echo::io::Balanced3DVarConfig vcfg{};
                configure_3dvar_from_cli(leg_t1, vcfg, boost_dual_op.get());
                vcfg.leg_duration_s = leg_dur_s;
                if (rr.is_rapid_refresh) {
                    vcfg.fgat_syn_b_scale *= rr.fgat_b_var_scale;
                    vcfg.fgat_sfc_b_scale *= rr.fgat_b_var_scale;
                }
                const double leg_cloud_frac =
                    (!warm_started && !varbc_loaded && lidx == 0 && leg.duration_min <= 0.0)
                        ? echo::io::compute_domain_cloud_fraction(*grid, *ref, *state)
                        : 1.0;
                const auto vbc_spin = echo::io::configure_cold_varbc_spinup(
                    warm_started, varbc_loaded, lidx, leg.duration_min, leg_cloud_frac,
                    abi_varbc_started, mw_varbc_started, varbc_state, vcfg);
                if (vbc_spin.defer_abi) {
                    std::cout << "    VarBC   : Deferred cold-start ABI spin-up on cloud-free Leg 1 "
                              << "(cloud_frac=" << std::fixed << std::setprecision(2)
                              << (100.0 * leg_cloud_frac) << "%)\n";
                }
                const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;

                int n_ass_tot = 0;
                if (!run_cascade_leg) {
                    // Legacy 1-pass ordering (0-ULP preserved when --multiscale-da is OFF)
                    vcfg.sfc_var_cache = &boost_sfc_cache;
                    echo::io::Balanced3DVarStats vstats{};
                    n_ass_tot = echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, leg_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                        &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        ens_bg_ptr, use_fgat_now ? &fgat_traj : nullptr, &varbc_state);
                    if (vbc_spin.active) echo::io::restore_default_varbc_bg_std(varbc_state);
                    if (!vbc_spin.defer_abi && vstats.n_abi_used > 0) abi_varbc_started = true;
                    if (vstats.n_mw_used > 0) mw_varbc_started = true;
                    const bool any_vbc_active = ((!vbc_spin.defer_abi && vstats.n_abi_used > 0) || vstats.n_mw_used > 0);
                    if (n_ass_tot > 0 && any_vbc_active && leg_t1.enable_varbc) {
                        varbc_updated = true;
                        save_varbc_now("boost-leg");
                    }
                } else {
                    // 2-Pass Multi-Scale Cascade:
                    //   Pass 1 (synoptic + ABI/ATMS/UA/IPW + 4D-DualRes-EnVar, variance-split)
                    //   -> optional Pass-A/B + CloudDA BEFORE Pass 2 (cloud-consistent screen state)
                    //   -> Pass 2 (native 2 km sfc + 4 km lower-trop PBL with stability-aware L_z)
                    echo::io::Balanced3DVarConfig vcfg_p1 = echo::io::make_pass1_cascade_config(vcfg, cascade_cfg);
                    vcfg_p1.sfc_var_cache = &boost_sfc_cache;

                    echo::da::EnsembleObsTrajectory eval_before_p1;
                    echo::da::EnsembleObsTrajectory fgat_traj_p1;
                    std::vector<echo::da::Observation> p1_obs;
                    if (use_fgat_now) {
                        eval_before_p1 = echo::io::evaluate_obs_trajectory_snapshot(*grid, *ref, *state, fgat_traj.obs_host);
                        fgat_traj_p1 = fgat_traj;
                        fgat_traj_p1.obs_host = echo::io::prepare_pass1_variance_split_obs(
                            *grid, *ref, *state, fgat_traj.obs_host, vcfg, cascade_cfg, /*is_fgat=*/true);
                    } else {
                        p1_obs = echo::io::prepare_pass1_variance_split_obs(
                            *grid, *ref, *state, leg_obs, vcfg, cascade_cfg, /*is_fgat=*/false);
                    }

                    echo::io::Balanced3DVarStats vstats_p1{};
                    const int n_ass_p1 = echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, use_fgat_now ? leg_obs : p1_obs, *state, &dycore.helmholtz(),
                        vcfg_p1, &vstats_p1, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        ens_bg_ptr, use_fgat_now ? &fgat_traj_p1 : nullptr, &varbc_state);
                    n_ass_tot += n_ass_p1;
                    if (vbc_spin.active) echo::io::restore_default_varbc_bg_std(varbc_state);
                    if (!vbc_spin.defer_abi && vstats_p1.n_abi_used > 0) abi_varbc_started = true;
                    if (vstats_p1.n_mw_used > 0) mw_varbc_started = true;
                    const bool any_vbc_active = ((!vbc_spin.defer_abi && vstats_p1.n_abi_used > 0) || vstats_p1.n_mw_used > 0);
                    if (n_ass_p1 > 0 && any_vbc_active && leg_t1.enable_varbc) {
                        varbc_updated = true;
                        save_varbc_now("boost-leg");
                    }
                    fgat_traj_p1 = echo::da::EnsembleObsTrajectory{};

                    // CloudDA-Before-Pass2: run Pass-A MRMS + Pass-B GriddedDA + CloudDA BEFORE Pass 2
                    // so Pass 2 T2m/Q2m is 100% self-consistent with analyzed cloud radiative state!
                    if (cloud_before_p2_leg) {
                        run_leg_radar_and_cloud_da();
                    }

                    echo::io::Balanced3DVarConfig vcfg_p2 = echo::io::make_pass2_cascade_config(vcfg, cascade_cfg);
                    vcfg_p2.sfc_var_cache = &boost_sfc_cache_p2;
                    echo::io::Balanced3DVarStats vstats_p2{};
                    int n_ass_p2 = 0;
                    if (use_fgat_now) {
                        auto eval_after_p1 = echo::io::evaluate_obs_trajectory_snapshot(*grid, *ref, *state, fgat_traj.obs_host);
                        echo::da::EnsembleObsTrajectory fgat_traj_p2;
                        if (echo::io::build_pass2_shifted_fgat_trajectory(
                                *grid, fgat_traj, eval_before_p1, eval_after_p1, fgat_traj_p2, cascade_cfg) &&
                            fgat_traj_p2.count_recorded() > 0) {
                            n_ass_p2 = echo::io::apply_balanced_3dvar_deterministic(
                                *grid, *ref, fgat_traj_p2.obs_host, *state, &dycore.helmholtz(),
                                vcfg_p2, &vstats_p2, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                                nullptr, &fgat_traj_p2, nullptr);
                        }
                    } else {
                        auto p2_obs = echo::io::filter_pass2_mesoscale_obs(*grid, leg_obs, cascade_cfg);
                        if (!p2_obs.empty()) {
                            n_ass_p2 = echo::io::apply_balanced_3dvar_deterministic(
                                *grid, *ref, p2_obs, *state, &dycore.helmholtz(),
                                vcfg_p2, &vstats_p2, &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                                nullptr, nullptr, nullptr);
                        }
                    }
                    n_ass_tot += n_ass_p2;
                }

                if (n_ass_tot > 0 && mcfg.enable_surface) {
                    restore_soil0_skin(b_sfc_snap, *state);
                    if (enable_caldas_soil_da) {
                        echo::View3D<echo::Real> d_t2, d_q2;
                        compute_screen_inc(*grid, b_t2m, b_q2m, *state, d_t2, d_q2);
                        const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s) / 3600.0;
                        auto leg_p1h = compute_precip_delta_mm(*state, leg_p0_mm);
                        auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                            *grid, *ref, d_t2, d_q2, *state, leg_p1h,
                            echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                        std::cout << "    CaLDAS  : Updated " << cst.n_thermal_cols
                                  << " thermal cols, " << cst.n_soil_cols << " q_soil cols"
                                  << " (noct=" << cst.n_noct_soil_cols << ")\n";
                    } else {
                        echo::io::couple_soil_from_bg_thp0(*grid, *ref, b_thp0, *state, 1.0);
                    }
                    sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
                }
            }
            fgat_traj = echo::da::EnsembleObsTrajectory{};

            // Legacy ordering (or cascade with --no-cloud-before-pass2): Pass-A/B radar + CloudDA after 3D-Var
            if (!cloud_before_p2_leg) {
                run_leg_radar_and_cloud_da();
            }
            dycore.import_from_state(*state);
        }

        // Release boost-period DualRes-EnVar & static surface cache buffers before free forecast (0 B free-forecast VRAM)
        boost_dual_op.reset();
        boost_dual_stepper.reset();
        boost_sfc_cache.reset();
        boost_sfc_cache_p2.reset();

        // Seamless Boost -> Free-Forecast handoff: zero forecast QPF accum, reset sim_time_s = 0,
        // keep LBC & solar clock offset aligned with init start time, advance ForecastWriter metadata,
        // and reset EnsembleDiagnostics hazard swaths at forecast t0 (step 9 below, zero extra Boost VRAM).
        boost_offset_s = state->sim_time_s;
        if (!boost_legs.empty()) boost_last_mrms_goes = boost_legs.back().mrms_goes;
        state->zero_cycle_accumulators();
        state->sim_time_s = 0.0;
        echo::io::advance_case_metadata_time(meta, boost_offset_s);
        warm_started = true;
        if (lbc.is_open()) {
            lbc.update(boost_offset_s, *ref, *state);
        }
        std::cout << "[Boost Period] Complete (" << std::fixed << std::setprecision(1)
                  << (boost_offset_s / 60.0) << " min spun up; forecast t0=" << meta.valid_time_utc
                  << ", LBC offset=" << std::setprecision(0) << boost_offset_s << " s)\n\n" << std::flush;
    }

    const bool has_radar_da = (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge));
    const bool run_warm_letkf = (warm_started && enable_letkf && n_ens >= 2);
    const bool run_hybrid_envar_warm = (run_warm_letkf && t1.hybrid_envar_beta > 0.0 && !all_obs.empty());
    const bool will_run_radar_letkf = (enable_letkf && n_ens >= 2 && !fused_radar_path.empty() && !enable_radar_nudge);

    if (!run_warm_letkf && !all_obs.empty()) {
        const bool use_3dvar = should_use_det_3dvar(all_obs, force_det_3dvar);
        echo::View3D<echo::Real> bg_t2m, bg_q2m;
        if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, bg_t2m, bg_q2m);
        if (use_3dvar) {
            // Never rewind 3D-Var back to stale bg underneath Pass-A/Pass-B radar DA (avoids bg+dx_radar+dx_3dvar!).
            const bool arm_3dvar_iau = (iau_steps > 0 && !will_run_radar_letkf && !has_radar_da &&
                                        can_fit_iau_buffer(grid->cfg, 5.5));
            if (iau_steps > 0 && has_radar_da) {
                std::cout << "  DA-Order  : Radar DA active; applying balanced 3D-Var/EnVar directly before Pass A/B (no IAU rewind)\n";
            }
            echo::View3D<echo::Real> bg_thp0;
            SoilSkinSnap bg_sfc_snap;
            if (mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
            if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
                stash_iau_bg(*state, iau_inc);
            } else if (mcfg.enable_surface) {
                bg_thp0 = snapshot_k0_thp(*state);
            }
            echo::io::Balanced3DVarConfig vcfg{};
            std::unique_ptr<echo::da::DualResEnVarOp> cold_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> cold_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, cold_dual_op, cold_dual_stepper);
            configure_3dvar_from_cli(t1, vcfg, cold_dual_op.get());
            const double cold_cloud_frac =
                (!warm_started && !varbc_loaded)
                    ? echo::io::compute_domain_cloud_fraction(*grid, *ref, *state)
                    : 1.0;
            const auto cold_vbc_spin = echo::io::configure_cold_varbc_spinup(
                warm_started, varbc_loaded, /*lidx=*/0, /*leg_duration_min=*/0.0, cold_cloud_frac,
                /*abi_varbc_started=*/(warm_started || varbc_loaded),
                /*mw_varbc_started=*/(warm_started || varbc_loaded),
                varbc_state, vcfg);
            if (cold_vbc_spin.defer_abi) {
                std::cout << "  VarBC     : Deferred cold-start ABI spin-up on cloud-free init "
                          << "(cloud_frac=" << std::fixed << std::setprecision(2)
                          << (100.0 * cold_cloud_frac) << "%)\n";
            }
            const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;
            echo::io::Balanced3DVarStats vstats{};
            int n_assimilated = 0;
            if (!t1.enable_multiscale_da) {
                n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                    *grid, *ref, all_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                    ens_bg_ptr, nullptr, &varbc_state);
            } else {
                const echo::io::MultiscaleCascadeConfig cascade_cfg{};
                auto vcfg_p1 = echo::io::make_pass1_cascade_config(vcfg, cascade_cfg);
                auto p1_obs  = echo::io::prepare_pass1_variance_split_obs(
                    *grid, *ref, *state, all_obs, vcfg, cascade_cfg, /*is_fgat=*/false);
                n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                    *grid, *ref, p1_obs, *state, &dycore.helmholtz(), vcfg_p1, &vstats,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                    ens_bg_ptr, nullptr, &varbc_state);
                auto p2_obs = echo::io::filter_pass2_mesoscale_obs(*grid, all_obs, cascade_cfg);
                if (!p2_obs.empty()) {
                    auto vcfg_p2 = echo::io::make_pass2_cascade_config(vcfg, cascade_cfg);
                    echo::io::Balanced3DVarStats vstats_p2{};
                    n_assimilated += echo::io::apply_balanced_3dvar_deterministic(
                        *grid, *ref, p2_obs, *state, &dycore.helmholtz(), vcfg_p2, &vstats_p2,
                        &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                        nullptr, nullptr, nullptr);
                }
            }
            if (cold_vbc_spin.active) {
                echo::io::restore_default_varbc_bg_std(varbc_state);
            }
            cold_dual_op.reset();
            cold_dual_stepper.reset();
            if (n_assimilated > 0) {
                const bool any_vbc_active = ((!cold_vbc_spin.defer_abi && vstats.n_abi_used > 0) || vstats.n_mw_used > 0);
                if (any_vbc_active && t1.enable_varbc) varbc_updated = true;
                save_varbc_now("post-3DVar");
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (arm_3dvar_iau) {
                    if (enable_caldas_soil_da && mcfg.enable_surface) {
                        compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                        caldas_iau_pending = true;
                    }
                    echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
                    use_iau = true;
                } else if (mcfg.enable_surface) {
                    if (enable_caldas_soil_da) {
                        compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                        const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                        auto cur_p1h = compute_total_precip_mm(*state);
                        auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                            *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                            echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                        std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                                  << " thermal cols, " << cst.n_soil_cols
                                  << " q_soil cols (noct=" << cst.n_noct_soil_cols
                                  << ", mean|dw|=" << std::scientific << std::setprecision(2)
                                  << cst.mean_abs_dw << std::fixed << ")\n";
                    } else {
                        echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
                    }
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            } else if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement();
            }
        } else {
            SoilSkinSnap bg_sfc_snap;
            if (enable_caldas_soil_da && mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
            const int n_assimilated = echo::io::apply_surface_obs_oi(*grid, *ref, all_obs, *state);
            if (n_assimilated > 0) {
                if (enable_caldas_soil_da && mcfg.enable_surface) {
                    restore_soil0_skin(bg_sfc_snap, *state);
                    compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                    const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                    auto cur_p1h = compute_total_precip_mm(*state);
                    auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                        *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                        echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                    std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                              << " thermal cols, " << cst.n_soil_cols
                              << " q_soil cols (noct=" << cst.n_noct_soil_cols
                              << ", mean|dw|=" << std::scientific << std::setprecision(2)
                              << cst.mean_abs_dw << std::fixed << ")\n";
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
        }
    }
    dycore.import_from_state(*state);

    // 7. Run Horizontal-SO(2) 4D-MM-LETKF (and optional Recentered Hybrid EnVar mean update)
    //    BEFORE Pass A/B radar assimilation (warm cycles, or legacy --fused-radar superob mode
    //    without --gridded-da/--radar-nudge).
    //    Always skip RadarDBZ & 3D wind superobs when Gridded DA is active so MM-LETKF never
    //    double-assimilates winds or warps radar-locked storms.
    std::vector<echo::da::Observation> letkf_obs;
    if (run_warm_letkf) {
        letkf_obs.reserve(all_obs.size());
        for (const auto& o : all_obs) {
            const auto tp = static_cast<echo::da::ObsType>(o.type);
            if (tp != echo::da::ObsType::Ceil && tp != echo::da::ObsType::ClrSky) {
                letkf_obs.push_back(o);
            }
        }
    }
    if (will_run_radar_letkf) {
        echo::io::FusedRadarConfig radar_cfg;
        size_t before = letkf_obs.size();
        if (echo::io::load_fused_radar_obs(fused_radar_path, *grid, radar_cfg, letkf_obs)) {
            std::cout << "  FusedRadar: Extracted " << (letkf_obs.size() - before)
                      << " support-weighted (u,v,w,dBZ) superobs from " << fused_radar_path << "\n";
        }
    }

    if ((enable_letkf && n_ens >= 2 && !letkf_obs.empty()) || run_hybrid_envar_warm) {
        // Never rewind LETKF/Hybrid-EnVar back to stale bg underneath Pass-A/Pass-B radar DA.
        const bool arm_letkf_iau = (iau_steps > 0 && !has_radar_da && can_fit_iau_buffer(grid->cfg, 6.0));
        if (iau_steps > 0 && has_radar_da) {
            std::cout << "  DA-Order  : Radar DA active; applying ensemble DA directly before Pass A/B (no IAU rewind)\n";
        }
        echo::View3D<echo::Real> bg_thp0, bg_t2m, bg_q2m;
        SoilSkinSnap bg_sfc_snap;
        if (enable_caldas_soil_da && mcfg.enable_surface) snapshot_screen_tq(*state, bg_t2m, bg_q2m);
        if (mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
        if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
            stash_iau_bg(*state, iau_inc);
        } else if (mcfg.enable_surface) {
            bg_thp0 = snapshot_k0_thp(*state);
        }

        // 7a. Recentered Hybrid EnVar mean update on warm ensemble (beta > 0):
        //     Computes optimal balanced mean via B_hyb = (1-beta) B_s + beta P_ens (with K_bal,
        //     GPS-IPW, All-Sky GOES ABI + Online VarBC), stashes the 1-member analysis mean,
        //     then restores exact prior mean before Morphing LETKF so zero obs are double-counted!
        bool has_hybrid_mean = false;
        int hybrid_psfc_used = 0;
        int hybrid_obs_used  = 0;
        EnsembleMeanSnapshot envar_mean;
        if (run_hybrid_envar_warm) {
            const bool need_prior_restore = !letkf_obs.empty();
            EnsembleMeanSnapshot prior_mean;
            echo::View4D<echo::Real> prior_qv;
            echo::View3D<echo::Real> prior_q2m;
            if (need_prior_restore) {
                prior_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                // Snapshot exact member-wise qv & q2m before 3D/EnVar because apply_3dvar_increments_gpu
                // nonlinearly clamps qv in [0, 0.94*qsat] & q2m >= 0; mean-shifting cannot undo clipping.
                prior_qv = echo::View4D<echo::Real>(
                    "main.prior_qv", state->n_ens, state->nz, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(prior_qv, state->qv);
                if (mcfg.enable_surface) {
                    prior_q2m = echo::View3D<echo::Real>(
                        "main.prior_q2m", state->n_ens, state->ny_tot, state->nx_tot);
                    Kokkos::deep_copy(prior_q2m, state->sfc.q2m);
                }
            }
            echo::io::Balanced3DVarConfig vcfg{};
            std::unique_ptr<echo::da::DualResEnVarOp> warm_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> warm_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, warm_dual_op, warm_dual_stepper);
            configure_3dvar_from_cli(t1, vcfg, warm_dual_op.get());
            echo::io::Balanced3DVarStats vstats{};
            hybrid_obs_used = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, all_obs, *state, &dycore.helmholtz(), vcfg, &vstats,
                &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                state.get(), nullptr, &varbc_state);
            warm_dual_op.reset();
            warm_dual_stepper.reset();
            if (hybrid_obs_used > 0) {
                has_hybrid_mean = true;
                hybrid_psfc_used = vstats.n_psfc_used;
                if ((vstats.n_abi_used > 0 || vstats.n_mw_used > 0) && t1.enable_varbc) varbc_updated = true;
                save_varbc_now("post-HybridEnVar");
                envar_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (need_prior_restore) {
                    // Restore exact unclipped member moisture + linear prior means before Morphing LETKF
                    Kokkos::deep_copy(state->qv, prior_qv);
                    if (mcfg.enable_surface) Kokkos::deep_copy(state->sfc.q2m, prior_q2m);
                    recenter_ensemble_to_mean(prior_mean, *state, true, mcfg.enable_surface, /*include_q=*/false);
                }
            }
            // prior_mean, prior_qv, prior_q2m destruct immediately at block exit before LETKF allocates!
        }

        int letkf_assimilated = 0;
        int letkf_psfc_used   = 0;
        double morph_shift_m  = 0.0;
        if (enable_letkf && n_ens >= 2 && !letkf_obs.empty()) {
            echo::ffsl::MorphLETKFConfig mda_cfg;
            mda_cfg.letkf_cfg.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
            mda_cfg.letkf_cfg.vert_loc_m            = rcfg.letkf.vert_loc_m;
            mda_cfg.letkf_cfg.mult_inflation        = rcfg.letkf.mult_inflation;
            mda_cfg.letkf_cfg.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
            mda_cfg.letkf_cfg.rtps_alpha            = rcfg.letkf.rtps_alpha;
            mda_cfg.letkf_cfg.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
            mda_cfg.letkf_cfg.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
            mda_cfg.letkf_cfg.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
            mda_cfg.letkf_cfg.weight_stride_z       = rcfg.letkf.weight_stride_z;
            mda_cfg.letkf_cfg.adaptive_obs_loc      = true;
            bool has_w3d_obs = false;
            for (const auto& o : letkf_obs) {
                if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { has_w3d_obs = true; break; }
            }
            mda_cfg.letkf_cfg.assimilate_w          = has_w3d_obs;
            mda_cfg.enable_hydrostatic_rebalance    = rcfg.letkf.hydrostatic_rebalance;
            mda_cfg.enable_continuity_projection    = true;
            mda_cfg.projection_dt_s                 = dt;
            if (!t1.enable_morphing_letkf) {
                mda_cfg.max_shift_m  = 0.0;
                mda_cfg.refine_iters = 0;
            }

            auto t_da0 = std::chrono::steady_clock::now();
            auto mstats = echo::ffsl::FfslMorphingLETKF::assimilate(
                *grid, *ref, dycore.helmholtz(), mda_cfg, letkf_obs, *state,
                &dycore.scratch_rhs(), &dycore.scratch_dphi());
            Kokkos::fence();
            double da_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_da0).count();

            letkf_assimilated = mstats.letkf_stats.assimilated_obs;
            letkf_psfc_used   = mstats.letkf_stats.assimilated_psfc;
            morph_shift_m     = mstats.mean_shift_mag_m;

            std::cout << "  MM-LETKF  : " << mstats.letkf_stats.assimilated_obs << "/"
                      << mstats.letkf_stats.total_obs << " assimilated ("
                      << mstats.letkf_stats.rejected_qc << " QC rejected) in "
                      << std::setprecision(2) << da_s << " s | RMSE " << std::setprecision(3)
                      << mstats.prior_obs_rmse << " -> " << mstats.posterior_obs_rmse
                      << " | shift=" << std::setprecision(0) << mstats.mean_shift_mag_m
                      << " m | min_detJ=" << std::setprecision(3) << mstats.min_jacobian_det << "\n";

            // Recenter Morphing LETKF posterior perturbations onto the balanced Hybrid EnVar mean!
            if (has_hybrid_mean) {
                recenter_ensemble_to_mean(envar_mean, *state, /*include_w=*/(morph_shift_m <= 100.0), mcfg.enable_surface);
                envar_mean = EnsembleMeanSnapshot{};
                if (rcfg.letkf.hydrostatic_rebalance) {
                    echo::ffsl::hydrostatic_terrain_rebalance(
                        *grid, *ref, *state, true, /*anchor_surface=*/(hybrid_psfc_used > 0 || letkf_psfc_used > 0));
                }
                echo::ffsl::sturm_liouville_continuity_project(
                    *grid, *ref, dycore.helmholtz(), *state, dt,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi());
                echo::bc::fill_dynamics_halos(*state, grid->cfg);
                echo::bc::fill_moisture_halos(*state, grid->cfg);
                std::cout << "  HybridDA  : Recentered " << n_ens
                          << " Morphing-LETKF perturbations onto Hybrid EnVar mean (beta="
                          << std::fixed << std::setprecision(2) << t1.hybrid_envar_beta << ")\n";
            }
        }

        const bool any_ens_da = (letkf_assimilated > 0 || hybrid_obs_used > 0);
        if (arm_letkf_iau && any_ens_da) {
            if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
            if (enable_caldas_soil_da && mcfg.enable_surface) {
                compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                caldas_iau_pending = true;
            }
            echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
            use_iau = true;
            if (mcfg.enable_surface) sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        } else if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement();
        } else if (any_ens_da && mcfg.enable_surface) {
            restore_soil0_skin(bg_sfc_snap, *state);
            if (enable_caldas_soil_da) {
                compute_screen_inc(*grid, bg_t2m, bg_q2m, *state, caldas_dt2m, caldas_dq2m);
                const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                auto cur_p1h = compute_total_precip_mm(*state);
                auto cst = echo::io::apply_caldas_soil_moisture_feedback(
                    *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                    echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                std::cout << "  CaLDAS    : Updated " << cst.n_thermal_cols
                          << " thermal cols, " << cst.n_soil_cols
                          << " q_soil cols (noct=" << cst.n_noct_soil_cols
                          << ", mean|dw|=" << std::scientific << std::setprecision(2)
                          << cst.mean_abs_dw << std::fixed << ")\n";
            } else {
                echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
            }
            sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        }
    }

    // 7b. Pass A: Full-domain MRMS+GOES storm seeding & strictly gated aloft clear-air suppression
    //     (runs AFTER balanced 3D-Var/EnVar/MM-LETKF with zero IAU rewind underneath!)
    {
        const bool may_modify_rad_or_cld =
            (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge) ||
             enable_cloud_analysis || has_cloud_obs(all_obs));
        PreRadarScreenSnap pr_snap;
        if (may_modify_rad_or_cld && mcfg.enable_surface) {
            pr_snap = snapshot_pre_radar_screen(*state);
        }
        bool radar_or_cloud_modified = false;
        if (!mrms_goes_path.empty()) {
            echo::io::FusedRadarConfig mrms_cfg;
            mrms_cfg.nudge_weight        = warm_started ? 0.52 : 0.85;
            if (warm_started) mrms_cfg.stratiform_qv_weight = 0.0;
            mrms_cfg.clear_air_z_min_m   = 800.0;
            mrms_cfg.clear_air_qv_cap_rh = 0.85;
            if (echo::io::apply_fused_radar_nudging(mrms_goes_path, *grid, *ref, mrms_cfg, *state)) {
                radar_or_cloud_modified = true;
                std::cout << "  MRMS+GOES : Applied Pass-A full-domain P3 & aloft clear-air analysis from "
                          << mrms_goes_path << "\n";
            }
        }

        // 7c. Pass B: Regional 4D multi-radar Gridded DA (3D u/v + exact P3 inverse + updraft balance + SLEVE Helmholtz)
        if (!fused_radar_path.empty() && enable_radar_nudge) {
            echo::io::GriddedDAConfig gda_cfg;
            gda_cfg.projection_dt_s         = dt;
            gda_cfg.enable_sup1_prior_blend = t1.cmra_sup1_blend;
            echo::io::GriddedDAStats gda_st;
            if (echo::io::apply_gridded_radar_da(
                    fused_radar_path, *grid, *ref, gda_cfg, *state, &dycore.helmholtz(), &gda_st,
                    &dycore.scratch_rhs(), &dycore.scratch_dphi())) {
                radar_or_cloud_modified = true;
                const bool assimilated_winds = (gda_st.n_uv_cells > 0 || gda_st.n_w_levels > 0);
                dycore.invalidate_halos();
                std::cout << "  GriddedDA : Assimilated 4D multi-radar analysis from " << fused_radar_path
                          << " (uv=" << gda_st.n_uv_cells << " [sup2=" << gda_st.n_sup2_cells
                          << ", sup1=" << gda_st.n_sup1_cells << "], w=" << gda_st.n_w_levels
                          << ", wet=" << gda_st.n_wet_cells << ", updraft=" << gda_st.n_updraft_cells;
                if (assimilated_winds) {
                    std::cout << ", helm_res=" << std::scientific << std::setprecision(2)
                              << gda_st.max_helm_rel_res << std::fixed;
                }
                std::cout << ")\n";
            }
        }
        // 7c2. GSD Cloud Analysis (based on NOAA/GSD HRRR; auto-enabled with --mrms-goes, Ceil/ClrSky obs, or --cloud-analysis)
        if (run_cloud_analysis_if_enabled(*grid, *ref, mrms_goes_path, fused_radar_path, all_obs, enable_cloud_analysis, *state)) {
            radar_or_cloud_modified = true;
        }
        // Refresh screen-level surface diagnostics AFTER Pass A/B & CloudDA while preserving 3D-Var
        // t2m/q2m/u10m/v10m analysis on every column untouched by radar or cloud modifications!
        if (radar_or_cloud_modified && mcfg.enable_surface) {
            sync_surface_preserving_untouched(*grid, *ref, mcfg, pr_snap, *state);
        }
    }
    dycore.import_from_state(*state);

    // 7d. Optional Guarded Pre-Forecast Radar Latent Heating IAU (pre-cycling only; 0 B / 0 ms when omitted)
    //     RAD-DA3: After a Boost Period handoff, arm a strictly causal 20-min half-cosine t0 LH-IAU decay
    //     using ONLY boost_legs.back().mrms_goes (t0 analysis, 0 post-t0 data) and release buffers at t=20 min.
    echo::io::RadarLatentHeatingIAU lh_iau;
    if (!lh_iau_radar_path.empty()) {
        echo::io::LatentHeatingIAUConfig lh_cfg;
        const double dur_min = duration_s / 60.0;
        const double req_min = (lh_iau_minutes >= 0.0) ? lh_iau_minutes : std::min(dur_min, 15.0);
        lh_cfg.duration_s = std::max(0.0, std::min(60.0, req_min)) * 60.0;
        if (lh_iau.init(lh_iau_radar_path, *grid, lh_cfg)) {
            if (!lh_iau_radar_end_path.empty()) {
                lh_iau.set_end_reflectivity(lh_iau_radar_end_path, *grid);
            }
            std::cout << "  LH-IAU    : Guarded pre-forecast radar heating from " << lh_iau_radar_path
                      << " (window=" << std::fixed << std::setprecision(1) << lh_iau.duration_s() / 60.0
                      << " min, echo_cells=" << lh_iau.num_echo_cells()
                      << ", moving_end=" << (lh_iau.has_end_reflectivity() ? "ON" : "OFF")
                      << ", Q_max=" << std::setprecision(4) << lh_cfg.max_rate_k_s
                      << " K/s, dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k << " K)\n";
        }
    } else if (boost_offset_s > 0.0 && !boost_last_mrms_goes.empty()) {
        // v5.4.1: Post-t0 boost-handoff LH-IAU disabled (duration_s = 0.0, matching v5.3.7).
        echo::io::LatentHeatingIAUConfig lh_cfg;
        lh_cfg.duration_s          = 0.0;
        lh_cfg.decay_from_t0       = true;
        lh_cfg.max_cum_dth_k       = 0.20;
        lh_cfg.strat_max_cum_dth_k = 0.07;
        if (lh_iau.init(boost_last_mrms_goes, *grid, lh_cfg)) {
            std::cout << "  LH-IAU    : Causal t0 boost-handoff decay from " << boost_last_mrms_goes
                      << " (window=" << std::fixed << std::setprecision(1) << lh_iau.duration_s() / 60.0
                      << " min, echo_cells=" << lh_iau.num_echo_cells()
                      << ", dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k
                      << " K, strat_cap=" << lh_cfg.strat_max_cum_dth_k << " K)\n";
        }
    }

    // 7e. Optional opt-in 4D-LETKF asynchronous observation trajectory (recorded along forecast leg)
    echo::da::EnsembleObsTrajectory obs_4d_traj;
    if (!obs_4d_path.empty() && enable_letkf && n_ens >= 2) {
        std::vector<echo::da::Observation> obs_4d_host;
        int holdout_4d = 0;
        if (echo::io::load_obs_csv(obs_4d_path, *grid, obs_4d_host, &holdout_4d) && !obs_4d_host.empty()) {
            obs_4d_traj = echo::da::EnsembleObsTrajectory(obs_4d_host, n_ens);
            const int rec0 = echo::da::record_obs_slot(*grid, *ref, *state, 0.0, 0.5 * dt, obs_4d_traj);
            std::cout << "  4D-LETKF  : Armed async trajectory from " << obs_4d_path
                      << " (" << obs_4d_host.size() << " obs, " << holdout_4d
                      << " holdout excluded, t=0 recorded=" << rec0 << ")\n";
        }
    }

    // 8. LBC streamer already opened in step 6b; ensure it is synced at forecast t0 (boost_offset_s).
    if (lbc.is_open()) {
        lbc.update(boost_offset_s, *ref, *state);
    }

    // 9. Initialize sparse 500 m active-storm hazard canvas, P3 hail tracker, and CF-1.10 ForecastWriter
    echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
    if (boost_offset_s > 0.0) {
        // Explicit Boost Period -> Free Forecast handoff (sim_time_s = 0): clear swept-max hazard swaths
        // so boost-window spin-up transients never lock free-forecast swath_w_up_max / swath_hail_mm_max.
        echo::ensemble::reset_hazard_swaths(ens_diag);
    }
    echo::ffsl::FfslHailTracker hail_tracker;
    echo::ffsl::SparseHazardCanvas500m hazard_canvas;
    if (gcfg.enable_hazards) {
        hazard_canvas.init(grid->cfg.nx, grid->cfg.ny, grid->cfg.dx, grid->cfg.dy,
                           grid->cfg.bc_x == echo::BoundaryType::Periodic,
                           grid->cfg.bc_y == echo::BoundaryType::Periodic);
    }

    echo::io::ForecastWriter writer;
    echo::io::ForecastWriterOptions fw_opts;
    fw_opts.members_mode  = members_mode;
    fw_opts.compress      = rcfg.io.compress;
    fw_opts.out_profile   = rcfg.io.out_profile;
    fw_opts.sync_interval = rcfg.io.sync_interval;
    bool has_writer = writer.create(out_path, meta, *grid, *state, fw_opts);
    if (has_writer) {
        std::cout << "  ForecastIO: " << out_path << " (profile=" << echo::to_string(writer.active_out_profile())
                  << ", compress=" << echo::to_string(writer.active_compression())
                  << ", sync_interval=" << fw_opts.sync_interval
                  << ", members=" << echo::to_string(members_mode) << ")\n";
        writer.append_step(0.0, *grid, *ref, *state, ens_diag);
    }

    echo::io::ForecastWriter subhourly_writer;
    bool has_subhourly = false;
    const double subhourly_interval_s = std::max(dt, rcfg.io.subhourly_interval_s);
    const int subhourly_stride = std::max(1, static_cast<int>(std::llround(subhourly_interval_s / dt)));
    if (!rcfg.io.subhourly_out_path.empty()) {
        echo::io::ForecastWriterOptions sh_opts;
        sh_opts.members_mode  = echo::MembersExportMode::None;
        sh_opts.compress      = rcfg.io.compress;
        sh_opts.out_profile   = echo::OutputProfile::Subhourly;
        sh_opts.sync_interval = rcfg.io.sync_interval;
        has_subhourly = subhourly_writer.create(rcfg.io.subhourly_out_path, meta, *grid, *state, sh_opts);
        if (has_subhourly) {
            std::cout << "  Subhourly : " << rcfg.io.subhourly_out_path
                      << " (profile=subhourly, every " << std::setprecision(0) << std::fixed
                      << subhourly_interval_s << " s, compress=" << echo::to_string(subhourly_writer.active_compression())
                      << ")\n";
            subhourly_writer.append_step(0.0, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
        }
    }

    const int total_steps  = static_cast<int>(std::llround(duration_s / dt));
    const int out_stride   = std::max(1, static_cast<int>(std::llround(out_interval_s / dt)));
    const int swath_stride = std::max(1, static_cast<int>(std::llround(300.0 / dt)));
    dycore.set_diag_interval(out_stride);
    std::cout << "\nIntegrating " << total_steps << " ECHO semi-implicit FFSL steps ("
              << std::setprecision(2) << duration_s / 3600.0 << " h, dt=" << dt
              << " s, output every " << out_interval_s << " s)...\n" << std::flush;

    auto t_run0 = std::chrono::steady_clock::now();
    auto t_last_log = t_run0;
    int last_hail_step = 0;
    for (int step = 1; step <= total_steps; ++step) {
        if (use_iau && step <= iau_steps) {
            echo::da::apply_iau_step(*grid, iau_inc, *state, step);
            if (mcfg.enable_surface) {
                if (!caldas_iau_pending) {
                    const double w_iau = echo::da::iau_hann_weight(step, iau_steps);
                    echo::io::couple_soil_to_da_increment(*grid, *ref, iau_inc.dtheta_p, *state, w_iau);
                } else if (step == std::min(iau_steps, total_steps)) {
                    const double cur_utc_hr = (mcfg.start_utc_seconds + state->sim_time_s + boost_offset_s) / 3600.0;
                    auto cur_p1h = compute_total_precip_mm(*state);
                    echo::io::apply_caldas_soil_moisture_feedback(
                        *grid, *ref, caldas_dt2m, caldas_dq2m, *state, cur_p1h,
                        echo::Real(0.10), echo::Real(0.36), mcfg.start_day_of_year, cur_utc_hr);
                    caldas_dt2m = echo::View3D<echo::Real>{};
                    caldas_dq2m = echo::View3D<echo::Real>{};
                    caldas_iau_pending = false;
                }
            }
            // Note: iau_inc is already hydrostatically & Sturm-Liouville continuity balanced at t=0;
            // avoid re-running full-domain rebalance/projection at step==iau_steps against live Davies LBCs.
            dycore.sync_rho_dry_after_iau(*state);
        }
        const double abs_time_s = state->sim_time_s + boost_offset_s;
        if (lbc.is_open()) {
            lbc.update(abs_time_s, *ref, *state);
        }
        if (lh_iau.is_active()) {
            if (state->sim_time_s >= lh_iau.duration_s()) {
                lh_iau = echo::io::RadarLatentHeatingIAU{};
            } else if (lh_iau.apply_step(state->sim_time_s, dt, *grid, *ref, *state)) {
                dycore.invalidate_halos();
            }
        }

        if (boost_offset_s > 0.0) state->sim_time_s = abs_time_s;
        dycore.step(*state, dt);
        if (boost_offset_s > 0.0) state->sim_time_s -= boost_offset_s;

        if (obs_4d_traj.n_obs > 0) {
            echo::da::record_obs_slot(*grid, *ref, *state, state->sim_time_s, 0.5 * dt, obs_4d_traj);
        }

        if (step % swath_stride == 0 || step % out_stride == 0 || step == total_steps) {
            echo::ensemble::update_hazard_swaths(*grid, *ref, *state, ens_diag);
            if (gcfg.enable_hazards) {
                // P11-HAZ1: Pass elapsed time (step - last_hail_step) * dt to Lagrangian hail tracker
                const double dt_hail = static_cast<double>(std::max(1, step - last_hail_step)) * dt;
                hail_tracker.seed_embryos(*grid, *ref, *state, 0);
                hail_tracker.step(*grid, *ref, *state, dt_hail, hazard_canvas, 0);
                hazard_canvas.update_convective_swaths(*grid, *ref, *state, 0);
                last_hail_step = step;
            }
        }

        const bool is_out_step = (step % out_stride == 0 || step == total_steps);
        const bool is_subhourly_step = has_subhourly && (step % subhourly_stride == 0 || step == total_steps);
        const auto t_now = std::chrono::steady_clock::now();
        const double since_log_s = std::chrono::duration<double>(t_now - t_last_log).count();
        const bool is_heartbeat = (step == 1 || since_log_s >= 5.0);

        if (is_out_step) {
            if (has_writer) {
                writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_subhourly_step) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
            }
            auto d0 = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
            const auto& gst = dycore.last_stats();
            const double elapsed_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_run0).count();
            const double avg_ms = (elapsed_s * 1000.0) / static_cast<double>(step);
            const double eta_s = (elapsed_s / static_cast<double>(step)) * static_cast<double>(total_steps - step);
            std::cout << "  [step " << std::setw(4) << step << "/" << total_steps
                      << " | NWP t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] max|w|=" << std::setprecision(2) << d0.max_abs_w
                      << " m/s | max|u|=" << d0.max_abs_u
                      << " m/s | max_qr=" << d0.max_qr * 1000.0
                      << " g/kg | max_qi=" << d0.max_qi * 1000.0
                      << " g/kg | helm=" << std::scientific << std::setprecision(1) << gst.helm_rel_res
                      << std::fixed << " | " << std::setprecision(0) << avg_ms << " ms/step"
                      << " (ETA " << std::setprecision(0) << eta_s << " s)";
            if (gcfg.enable_hazards) {
                std::cout << " | hail500m=" << std::setprecision(1) << hazard_canvas.max_hail_diam_mm() << " mm";
            }
            std::cout << "\n" << std::flush;
            t_last_log = std::chrono::steady_clock::now();
        } else {
            if (is_subhourly_step) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_heartbeat) {
            const auto& gst = dycore.last_stats();
            const double elapsed_s = std::chrono::duration<double>(t_now - t_run0).count();
            const double avg_ms = (elapsed_s * 1000.0) / static_cast<double>(step);
            const double eta_s = (elapsed_s / static_cast<double>(step)) * static_cast<double>(total_steps - step);
            std::cout << "  [step " << std::setw(4) << step << "/" << total_steps
                      << " | NWP t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] helm=" << std::scientific << std::setprecision(1) << gst.helm_rel_res
                      << std::fixed << " | step=" << std::setprecision(0) << gst.step_wall_ms
                      << " ms (avg " << avg_ms << " ms/step, ETA " << eta_s << " s)\n" << std::flush;
            t_last_log = t_now;
            }
        }
    }
    Kokkos::fence();
    double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    writer.close();
    if (has_subhourly) subhourly_writer.close();

    if (obs_4d_traj.n_obs > 0 && obs_4d_traj.count_recorded() > 0) {
        echo::View3D<echo::Real> bg_thp0_4d;
        SoilSkinSnap bg_sfc_4d;
        if (mcfg.enable_surface) {
            bg_thp0_4d = snapshot_k0_thp(*state);
            bg_sfc_4d = snapshot_soil0_skin(*state);
        }

        // Optional 4D-EnVar mean update when --hybrid-envar <beta> > 0 (recentered onto 4D-LETKF perturbations!)
        bool has_4denvar_mean = false;
        int psfc_4denvar = 0;
        EnsembleMeanSnapshot envar4d_mean;
        if (t1.hybrid_envar_beta > 0.0) {
            EnsembleMeanSnapshot prior4d_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
            echo::View4D<echo::Real> prior4d_qv(
                "main.prior4d_qv", state->n_ens, state->nz, state->ny_tot, state->nx_tot);
            Kokkos::deep_copy(prior4d_qv, state->qv);
            echo::View3D<echo::Real> prior4d_q2m;
            if (mcfg.enable_surface) {
                prior4d_q2m = echo::View3D<echo::Real>(
                    "main.prior4d_q2m", state->n_ens, state->ny_tot, state->nx_tot);
                Kokkos::deep_copy(prior4d_q2m, state->sfc.q2m);
            }
            echo::io::Balanced3DVarConfig vcfg_4d{};
            std::unique_ptr<echo::da::DualResEnVarOp> dual_4d_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> dual_4d_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1, dual_4d_op, dual_4d_stepper);
            configure_3dvar_from_cli(t1, vcfg_4d, dual_4d_op.get());
            echo::io::Balanced3DVarStats vstats_4d{};
            const int n_4de = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, obs_4d_traj.obs_host, *state, &dycore.helmholtz(), vcfg_4d, &vstats_4d,
                &dycore.scratch_rhs(), &dycore.scratch_dphi(),
                state.get(), &obs_4d_traj, &varbc_state);
            dual_4d_op.reset();
            dual_4d_stepper.reset();
            if (n_4de > 0) {
                has_4denvar_mean = true;
                psfc_4denvar = vstats_4d.n_psfc_used;
                if ((vstats_4d.n_abi_used > 0 || vstats_4d.n_mw_used > 0) && t1.enable_varbc) varbc_updated = true;
                envar4d_mean = snapshot_ensemble_mean(*state, mcfg.enable_surface);
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_4d, *state);
                Kokkos::deep_copy(state->qv, prior4d_qv);
                if (mcfg.enable_surface) Kokkos::deep_copy(state->sfc.q2m, prior4d_q2m);
                recenter_ensemble_to_mean(prior4d_mean, *state, true, mcfg.enable_surface, /*include_q=*/false);
            }
            // prior4d_mean, prior4d_qv, prior4d_q2m destruct before assimilate_4d_letkf allocates!
        }

        echo::da::LETKFConfig lcfg_4d;
        lcfg_4d.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
        lcfg_4d.vert_loc_m            = rcfg.letkf.vert_loc_m;
        lcfg_4d.mult_inflation        = rcfg.letkf.mult_inflation;
        lcfg_4d.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
        lcfg_4d.rtps_alpha            = rcfg.letkf.rtps_alpha;
        lcfg_4d.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
        lcfg_4d.hydrostatic_rebalance = false;
        lcfg_4d.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
        lcfg_4d.weight_stride_z       = rcfg.letkf.weight_stride_z;
        lcfg_4d.adaptive_obs_loc      = true;
        lcfg_4d.assimilate_w          = false;
        for (const auto& o : obs_4d_traj.obs_host) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { lcfg_4d.assimilate_w = true; break; }
        }
        auto st4d = echo::da::assimilate_4d_letkf(*grid, *ref, lcfg_4d, obs_4d_traj, *state);
        if (has_4denvar_mean) {
            recenter_ensemble_to_mean(envar4d_mean, *state, true, mcfg.enable_surface);
            envar4d_mean = EnsembleMeanSnapshot{};
            echo::bc::fill_dynamics_halos(*state, grid->cfg);
            echo::bc::fill_moisture_halos(*state, grid->cfg);
        }
        if (st4d.assimilated_obs > 0 || has_4denvar_mean) {
            if (mcfg.enable_surface) {
                restore_soil0_skin(bg_sfc_4d, *state);
                echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0_4d, *state, 1.0);
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
            if (rcfg.letkf.hydrostatic_rebalance) {
                echo::ffsl::hydrostatic_terrain_rebalance(
                    *grid, *ref, *state, true,
                    /*anchor_surface=*/(st4d.assimilated_psfc > 0 || psfc_4denvar > 0));
            }
            echo::ffsl::sturm_liouville_continuity_project(
                *grid, *ref, dycore.helmholtz(), *state, dt,
                &dycore.scratch_rhs(), &dycore.scratch_dphi());
            dycore.sync_rho_dry_after_iau(*state);
        }
        std::cout << (has_4denvar_mean ? "  4D-Hybrid : " : "  4D-LETKF  : ")
                  << "Assimilated " << st4d.assimilated_obs << "/" << st4d.total_obs
                  << " (" << st4d.rejected_qc << " QC rej) | RMSE " << std::setprecision(3)
                  << st4d.prior_rmse << " -> " << st4d.posterior_rmse
                  << " | rho=" << std::setprecision(2) << st4d.applied_inflation << "\n";
    }

    if (!eff_varbc_out.empty() && t1.enable_varbc &&
        (varbc_updated || !t1.varbc_file_path.empty() || !t1.varbc_out_path.empty())) {
        if (echo::io::save_varbc_state(eff_varbc_out, varbc_state)) {
            std::cout << "  VarBC     : Saved ABI bias state -> " << eff_varbc_out << "\n";
        } else {
            std::cerr << "[ECHO] Warning: Failed to save VarBC state to " << eff_varbc_out << "\n";
        }
    }

    if (!restart_out_path.empty()) {
        if (echo::io::save_restart_netcdf(restart_out_path, *grid, *state, ref.get())) {
            std::cout << "  Restart   : Saved warm-cycling checkpoint to " << restart_out_path << "\n";
        }
    }

    if (gcfg.enable_hazards) {
        const auto hrep = hazard_canvas.memory_report();
        std::cout << "  Hazards500: active_tiles=" << hrep.active_tiles << "/" << hrep.total_tiles
                  << " (" << std::setprecision(1) << hrep.active_fraction * 100.0
                  << "%), max_hail=" << hazard_canvas.max_hail_diam_mm()
                  << " mm, max_UH=" << hazard_canvas.max_uh_2_5() << " m^2/s^2\n";
    }

    double mcups = (run_s > 0.0)
                       ? (static_cast<double>(grid->cfg.n_ens) * grid->cfg.nx * grid->cfg.ny *
                          grid->cfg.nz * total_steps / (run_s * 1.0e6))
                       : 0.0;
    std::cout << "\nCompleted ECHO FFSL forecast in " << std::setprecision(2) << run_s
              << " s (" << mcups << " MCUPS) -> " << out_path << "\n";
    return 0;
}

int run_real_case(int argc, char* argv[]) {
    echo::RunConfig rcfg;
    echo::make_preset_config("great_lakes_2km", rcfg);
    bool explicit_stoch_override = false;
    bool cli_stoch_val = true;
    Tier1CLIOptions t1_opts;

    // Pass 1: load optional --config <file.toml> first so CLI flags cleanly override it
    std::string config_path;
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        if (arg == "--config" && a + 1 < argc) {
            config_path = argv[++a];
        }
    }
    if (!config_path.empty()) {
        std::string err;
        if (!echo::load_config_file(config_path, rcfg, err)) {
            std::cerr << "[ECHO] Config error in " << config_path << ": " << err << "\n";
            return 1;
        }
        std::cout << "\n[ECHO Config] Loaded " << config_path << " (preset=" << rcfg.preset << ")\n";
    }

    // Pass 2: apply --set overrides and direct CLI flags in order
    for (int a = 2; a < argc; ++a) {
        std::string arg = argv[a];
        bool missing_val = false;
        auto next_val = [&](const std::string& flag) -> std::string {
            if (a + 1 >= argc) {
                std::cerr << "[ECHO] Missing argument for " << flag << "\n";
                missing_val = true;
                return "";
            }
            return argv[++a];
        };
        try {
            if (arg == "--config")            { (void)next_val(arg); }
            else if (arg == "--ffsl" || arg == "--gale") {
                rcfg.model.dycore = echo::DycoreType::FFSL;
            }
            else if (arg == "--dycore") {
                std::string dv = next_val(arg);
                if (missing_val) return 1;
                std::string err;
                if (!echo::apply_config_override(rcfg, "dynamics.dycore=" + dv, err)) {
                    std::cerr << "[ECHO] " << err << "\n";
                    return 1;
                }
                if (rcfg.model.dycore == echo::DycoreType::RK3Hevi && rcfg.model.dt > 36.0) {
                    rcfg.model.dt = 10.0;
                    rcfg.model.n_acoustic = 6;
                }
            }
            else if (arg == "--set") {
                std::string ov = next_val(arg);
                if (missing_val) return 1;
                std::string err;
                if (!echo::apply_config_override(rcfg, ov, err)) {
                    std::cerr << "[ECHO] " << err << "\n";
                    return 1;
                }
            }
            else if (arg == "--p3-2cat-ice") {
                rcfg.model.enable_p3_2cat_ice = true;
            }
            else if (arg == "--p3-3mom-ice") {
                rcfg.model.enable_p3_3mom_ice = true;
            }
            else if (arg == "--smoke-aod" || arg == "--smoke-tracer") {
                rcfg.model.enable_smoke_tracer = true;
            }
            else if (arg == "--smoke-rad") {
                rcfg.model.enable_smoke_tracer = true;
                rcfg.model.smoke_rad_feedback  = true;
            }
            else if (arg == "--smoke-ccn") {
                rcfg.model.enable_smoke_tracer = true;
                rcfg.model.smoke_ccn_feedback  = true;
            }
            else if (arg == "--surface-v5") {
                rcfg.model.enable_surface_v5 = true;
            }
            else if (arg == "--enable-spp") {
                rcfg.model.enable_spp = true;
                rcfg.spp.enabled      = true;
            }
            else if (arg == "--no-spp") {
                rcfg.model.enable_spp = false;
                rcfg.spp.enabled      = false;
            }
            else if (arg == "--spec-nudge-tau") {
                const double tau_s = std::max(0.0, std::stod(next_val(arg)));
                rcfg.model.spectral_nudge_tau = tau_s;
                rcfg.model.spec_nudge_tau_s   = static_cast<echo::Real>(tau_s);
                rcfg.model.enable_spectral_nudging = (tau_s > 0.0);
            }
            else if (arg == "--spec-nudge-per-member") {
                rcfg.model.spec_nudge_ens_mean_only = false;
            }
            else if (arg == "--hybrid-envar") {
                t1_opts.hybrid_envar_beta = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
                if (t1_opts.hybrid_envar_beta > 0.0) t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-envar") {
                t1_opts.enable_dual_res_envar = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-beta") {
                t1_opts.dual_res_beta = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
                if (t1_opts.dual_res_beta > 0.0) {
                    t1_opts.enable_dual_res_envar = true;
                    t1_opts.force_det_3dvar = true;
                }
            }
            else if (arg == "--dual-res-stride") {
                t1_opts.dual_res_stride = std::max(2, std::min(16, std::stoi(next_val(arg))));
                t1_opts.dual_res_stride_explicit = true;
            }
            else if (arg == "--dual-res-members") {
                t1_opts.dual_res_members = std::max(2, std::min(64, std::stoi(next_val(arg))));
                t1_opts.dual_res_members_explicit = true;
            }
            else if (arg == "--dual-res-ens-nc" || arg == "--dual-res-geps") {
                t1_opts.dual_res_geps_path = next_val(arg);
                t1_opts.enable_dual_res_envar = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--dual-res-4d") {
                t1_opts.enable_dual_res_4d = true;
            }
            else if (arg == "--no-dual-res-4d") {
                t1_opts.enable_dual_res_4d = false;
            }
            else if (arg == "--multiscale-da" || arg == "--multiscale-cascade") {
                t1_opts.enable_multiscale_da = true;
                t1_opts.force_det_3dvar = true;
            }
            else if (arg == "--cloud-before-pass2") {
                t1_opts.cloud_before_pass2 = true;
            }
            else if (arg == "--no-cloud-before-pass2") {
                t1_opts.cloud_before_pass2 = false;
            }
            else if (arg == "--var-topo-scale") {
                t1_opts.var_topo_scale_m = std::stod(next_val(arg));
            }
            else if (arg == "--no-var-coast-block") {
                t1_opts.var_coast_block = false;
            }
            else if (arg == "--var-outer-loops") {
                t1_opts.var_outer_loops = std::max(1, std::stoi(next_val(arg)));
            }
            else if (arg == "--no-varqc-huber") {
                t1_opts.varqc_huber = false;
            }
            else if (arg == "--varqc-huber-c") {
                t1_opts.varqc_huber_c = std::max(0.5, std::stod(next_val(arg)));
            }
            else if (arg == "--varbc")            t1_opts.enable_varbc = true;
            else if (arg == "--no-varbc")         t1_opts.enable_varbc = false;
            else if (arg == "--enable-mw-tb")     t1_opts.enable_mw_tb = true;
            else if (arg == "--no-mw-tb")         t1_opts.enable_mw_tb = false;
            else if (arg == "--varbc-file")       t1_opts.varbc_file_path = next_val(arg);
            else if (arg == "--varbc-in")         t1_opts.varbc_in_path = next_val(arg);
            else if (arg == "--varbc-out")        t1_opts.varbc_out_path = next_val(arg);
            else if (arg == "--morphing-letkf")   t1_opts.enable_morphing_letkf = true;
            else if (arg == "--no-morphing-letkf") t1_opts.enable_morphing_letkf = false;
            else if (arg == "--cmra-sup1-blend")  t1_opts.cmra_sup1_blend = true;
            else if (arg == "--out-profile") {
                std::string pv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : pv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (pv == "core") {
                    rcfg.io.out_profile = echo::OutputProfile::Core;
                } else if (pv == "full") {
                    rcfg.io.out_profile = echo::OutputProfile::Full;
                } else if (pv == "subhourly") {
                    rcfg.io.out_profile = echo::OutputProfile::Subhourly;
                } else {
                    std::cerr << "[ECHO] Invalid --out-profile '" << pv << "' (expected: full | core | subhourly)\n";
                    return 1;
                }
            }
            else if (arg == "--init")         rcfg.io.init_path = next_val(arg);
            else if (arg == "--lbc")          rcfg.io.lbc_path = next_val(arg);
            else if (arg == "--obs")          rcfg.io.obs_path = next_val(arg);
            else if (arg == "--obs-4d")       t1_opts.obs_4d_path = next_val(arg);
            else if (arg == "--det-3dvar")    t1_opts.force_det_3dvar = true;
            else if (arg == "--ls-blend-alpha") t1_opts.ls_blend_alpha = std::max(0.0, std::min(1.0, std::stod(next_val(arg))));
            else if (arg == "--caldas-soil-da") t1_opts.enable_caldas_soil_da = true;
            else if (arg == "--cloud-analysis") t1_opts.enable_cloud_analysis = true;
            else if (arg == "--mrms-goes")    rcfg.io.mrms_goes_path = next_val(arg);
            else if (arg == "--lh-iau-radar") t1_opts.lh_iau_radar_path = next_val(arg);
            else if (arg == "--lh-iau-radar-end") t1_opts.lh_iau_radar_end_path = next_val(arg);
            else if (arg == "--lh-iau-minutes") t1_opts.lh_iau_minutes = std::max(0.0, std::min(60.0, std::stod(next_val(arg))));
            else if (arg == "--boost-manifest") t1_opts.boost_manifest_path = next_val(arg);
            else if (arg == "--gridded-da")   { rcfg.io.fused_radar_path = next_val(arg); rcfg.io.radar_nudge = true; }
            else if (arg == "--fused-radar")  rcfg.io.fused_radar_path = next_val(arg);
            else if (arg == "--restart-in")   rcfg.io.restart_in_path = next_val(arg);
            else if (arg == "--restart-out")  rcfg.io.restart_out_path = next_val(arg);
            else if (arg == "--out")          rcfg.io.out_path = next_val(arg);
            else if (arg == "--subhourly-out") rcfg.io.subhourly_out_path = next_val(arg);
            else if (arg == "--subhourly-interval") rcfg.io.subhourly_interval_s = std::max(1.0, std::stod(next_val(arg)));
            else if (arg == "--n-ens")        rcfg.grid.n_ens = std::max(1, std::stoi(next_val(arg)));
            else if (arg == "--hours")        rcfg.io.duration_s = std::max(0.0, std::stod(next_val(arg)) * 3600.0);
            else if (arg == "--minutes")      rcfg.io.duration_s = std::max(0.0, std::stod(next_val(arg)) * 60.0);
            else if (arg == "--dt")           rcfg.model.dt = std::max(0.5, std::stod(next_val(arg)));
            else if (arg == "--out-interval") rcfg.io.out_interval_s = std::max(1.0, std::stod(next_val(arg)));
            else if (arg == "--iau-steps")    rcfg.letkf.iau_steps = std::max(0, std::stoi(next_val(arg)));
            else if (arg == "--horiz-loc")    rcfg.letkf.horiz_loc_m = std::max(1000.0, std::stod(next_val(arg)));
            else if (arg == "--no-letkf")     rcfg.letkf.enabled = false;
            else if (arg == "--no-stochastic") { explicit_stoch_override = true; cli_stoch_val = false; }
            else if (arg == "--radar-nudge")  rcfg.io.radar_nudge = true;
            else if (arg == "--members-mode") {
                std::string mv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : mv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (mv == "none" || mv == "off") {
                    rcfg.io.members_mode = echo::MembersExportMode::None;
                    rcfg.io.save_members = false;
                } else if (mv == "radar") {
                    rcfg.io.members_mode = echo::MembersExportMode::Radar;
                    rcfg.io.save_members = true;
                } else if (mv == "all") {
                    rcfg.io.members_mode = echo::MembersExportMode::All;
                    rcfg.io.save_members = true;
                } else {
                    std::cerr << "[ECHO] Invalid --members-mode '" << mv << "' (expected: all | radar | none)\n";
                    return 1;
                }
            }
            else if (arg == "--no-members")   { rcfg.io.save_members = false; rcfg.io.members_mode = echo::MembersExportMode::None; }
            else if (arg == "--compress") {
                std::string cv = next_val(arg);
                if (missing_val) return 1;
                for (char& c : cv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (cv == "none" || cv == "off") {
                    rcfg.io.compress = echo::ForecastCompression::None;
                } else if (cv == "deflate" || cv == "zlib") {
                    rcfg.io.compress = echo::ForecastCompression::Deflate;
                } else if (cv == "zstd" || cv == "zstandard") {
                    rcfg.io.compress = echo::ForecastCompression::Zstd;
                } else {
                    std::cerr << "[ECHO] Invalid --compress '" << cv << "' (expected: deflate | zstd | none)\n";
                    return 1;
                }
            }
            else if (arg == "--io-sync-interval") {
                rcfg.io.sync_interval = std::max(0, std::stoi(next_val(arg)));
            }
            else if (arg == "--seed")         rcfg.model.rng_seed = std::stoull(next_val(arg));
            else if (arg == "--help" || arg == "-h") {
                print_usage();
                return 0;
            } else {
                std::cerr << "[ECHO] Unknown option: " << arg << "\n";
                return 1;
            }
            if (missing_val) return 1;
        } catch (const std::exception& ex) {
            std::cerr << "[ECHO] Invalid value for " << arg << ": " << ex.what() << "\n";
            return 1;
        }
    }

    if (explicit_stoch_override) {
        rcfg.model.enable_sppt = cli_stoch_val;
        rcfg.model.enable_skeb = cli_stoch_val;
        rcfg.model.enable_spp  = cli_stoch_val;
        rcfg.spp.enabled       = cli_stoch_val;
    }

    std::vector<std::string> warnings;
    std::string val_err;
    if (!echo::validate_config(rcfg, warnings, val_err)) {
        std::cerr << "[ECHO] Invalid configuration: " << val_err << "\n";
        return 1;
    }
    for (const auto& w : warnings) {
        std::cout << "[ECHO] Warning: " << w << "\n";
    }

    if (rcfg.model.dycore == echo::DycoreType::FFSL) {
        return run_real_case_ffsl(rcfg, t1_opts);
    }

    const std::string& lh_iau_radar_path     = t1_opts.lh_iau_radar_path;
    const std::string& lh_iau_radar_end_path = t1_opts.lh_iau_radar_end_path;
    const double       lh_iau_minutes        = t1_opts.lh_iau_minutes;
    const std::string& obs_4d_path           = t1_opts.obs_4d_path;
    const bool         force_det_3dvar       = t1_opts.force_det_3dvar;
    const bool         enable_cloud_analysis = t1_opts.enable_cloud_analysis;

    const std::string& init_path = rcfg.io.init_path;
    const std::string& lbc_path = rcfg.io.lbc_path;
    const std::string& obs_path = rcfg.io.obs_path;
    const std::string& mrms_goes_path = rcfg.io.mrms_goes_path;
    const std::string& fused_radar_path = rcfg.io.fused_radar_path;
    const std::string& restart_in_path = rcfg.io.restart_in_path;
    const std::string& restart_out_path = rcfg.io.restart_out_path;
    const std::string& out_path = rcfg.io.out_path;

    const int n_ens = rcfg.grid.n_ens;
    const double duration_s = rcfg.io.duration_s;
    const double dt = rcfg.model.dt;
    const double out_interval_s = rcfg.io.out_interval_s;
    const int iau_steps = rcfg.letkf.iau_steps;
    const bool enable_letkf = rcfg.letkf.enabled;
    const bool enable_radar_nudge = rcfg.io.radar_nudge;
    const echo::MembersExportMode members_mode = rcfg.io.members_mode;
    const uint64_t seed = rcfg.model.rng_seed;

    if (init_path.empty()) {
        std::cerr << "[ECHO] --init <echo_init.nc> (or [io] init in --config) is required for 'echo run'.\n";
        print_usage();
        return 1;
    }

    // 1. Load real-case init file (Grid + SLEVE + ReferenceState + State + SurfaceState)
    echo::io::CaseMetadata meta;
    std::unique_ptr<echo::Grid> grid;
    std::unique_ptr<echo::ReferenceState> ref;
    std::unique_ptr<echo::State> state;
    if (!echo::io::load_init_netcdf(init_path, n_ens, meta, grid, ref, state)) {
        return 1;
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_2cat_ice) {
        state->enable_p3_2cat_storage();
    }
    if (rcfg.model.enable_microphysics && rcfg.model.enable_p3_ice && rcfg.model.enable_p3_3mom_ice) {
        state->allocate_p3_3mom();
    }
    if (rcfg.model.enable_smoke_tracer) {
        state->allocate_smoke();
        state->allocate_smoke_dep();
    }

    std::cout << "\n[ECHO Run] Loaded " << init_path << " (" << meta.source_model << ", valid "
              << meta.valid_time_utc << ")\n";
    std::cout << "  Grid      : " << grid->cfg.nx << " x " << grid->cfg.ny << " x " << grid->cfg.nz
              << " (dx=" << grid->cfg.dx << " m, n_ens=" << grid->cfg.n_ens
              << ", state=" << std::fixed << std::setprecision(1) << state->memory_mb() << " MB)\n";

    // Optional warm-cycling restart
    bool warm_started = false;
    bool restart_has_sfc_diag = false;
    if (!restart_in_path.empty()) {
        if (echo::io::load_restart_netcdf(restart_in_path, *grid, *state, ref.get(), &restart_has_sfc_diag)) {
            warm_started = true;
            std::cout << "  Warm Start: Loaded restart state from " << restart_in_path
                      << " (t=" << state->sim_time_s << " s)\n";
            // P18-PIPE1: Zero cycle accumulators (precip_rain/ice, smoke_*_dep) on --restart-in handoff
            state->zero_cycle_accumulators();
            state->sim_time_s = 0.0;
        } else {
            std::cerr << "[ECHO] Warning: Failed to load restart " << restart_in_path
                      << "; proceeding with cold start.\n";
        }
    }

    // 2. Finalize operational ModelConfig from RunConfig + init metadata
    echo::ModelConfig mcfg = rcfg.model;
    mcfg.start_day_of_year = static_cast<int>(std::lround(meta.day_of_year));
    mcfg.start_utc_seconds = meta.utc_hour * 3600.0;
    mcfg.enable_sppt = rcfg.model.enable_sppt && (n_ens > 1);
    mcfg.enable_skeb = rcfg.model.enable_skeb && (n_ens > 1);
    mcfg.enable_spp  = (rcfg.model.enable_spp || rcfg.spp.enabled) && (n_ens > 1);

    // 3. Add balanced zero-mean initial-condition perturbations for cold-started ensembles
    if (n_ens > 1 && !warm_started) {
        echo::ensemble::StochasticEngine::add_ic_perturbations(
            *grid, *state, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), seed, 8, ref.get());
        echo::da::hydrostatic_rebalance(*grid, *ref, *state);
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/true);
        std::cout << "  Ensemble  : Generated " << n_ens << " hydrostatically balanced IC members\n";
    } else if (!warm_started || !restart_has_sfc_diag) {
        sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
    }

    // 4. Load surface/upper-air obs CSV; cold starts & deterministic runs use spread-preserving Mean-OI;
    //    warm-started ensembles run GPU LETKF + IAU BEFORE Pass A/B radar assimilation.
    std::vector<echo::da::Observation> all_obs;
    int holdout_skipped = 0;
    if (!obs_path.empty()) {
        if (echo::io::load_obs_csv(obs_path, *grid, all_obs, &holdout_skipped)) {
            std::cout << "  Obs CSV   : Loaded " << all_obs.size() << " observations from " << obs_path
                      << " (" << holdout_skipped << " blind holdout stations excluded)\n";
        }
    }
    bool use_iau = false;
    echo::da::IAUIncrement iau_inc;
    const bool has_radar_da = (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge));
    const bool run_warm_letkf = (warm_started && enable_letkf && n_ens >= 2);
    const bool will_run_radar_letkf = (enable_letkf && n_ens >= 2 && !fused_radar_path.empty() && !enable_radar_nudge);
    const std::string eff_varbc_in = !t1_opts.varbc_in_path.empty()
                                         ? t1_opts.varbc_in_path
                                         : (!t1_opts.varbc_file_path.empty()
                                                ? t1_opts.varbc_file_path
                                                : (!restart_in_path.empty() ? (restart_in_path + ".varbc.json") : ""));
    const std::string eff_varbc_out = !t1_opts.varbc_out_path.empty()
                                          ? t1_opts.varbc_out_path
                                          : (!t1_opts.varbc_file_path.empty()
                                                 ? t1_opts.varbc_file_path
                                                 : (!restart_out_path.empty() ? (restart_out_path + ".varbc.json") : ""));
    echo::io::VarBCState varbc_state{};
    varbc_state.enabled = t1_opts.enable_varbc;
    bool varbc_updated = false;
    if (t1_opts.enable_varbc && !eff_varbc_in.empty() && echo::io::load_varbc_state(eff_varbc_in, varbc_state)) {
        varbc_state.enabled = t1_opts.enable_varbc;
    }
    if (!run_warm_letkf && !all_obs.empty()) {
        const bool use_3dvar = should_use_det_3dvar(all_obs, force_det_3dvar);
        if (use_3dvar) {
            const bool arm_3dvar_iau = (iau_steps > 0 && !will_run_radar_letkf && !has_radar_da &&
                                        can_fit_iau_buffer(grid->cfg, 5.5));
            echo::View3D<echo::Real> bg_thp0;
            SoilSkinSnap bg_sfc_snap;
            if (mcfg.enable_surface) bg_sfc_snap = snapshot_soil0_skin(*state);
            if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
                stash_iau_bg(*state, iau_inc);
            } else if (mcfg.enable_surface) {
                bg_thp0 = snapshot_k0_thp(*state);
            }
            echo::io::Balanced3DVarConfig vcfg{};
            std::unique_ptr<echo::da::DualResEnVarOp> rk3_dual_op;
            std::unique_ptr<echo::da::CoarseEnsembleStepper> rk3_dual_stepper;
            init_optional_dual_res_envar(*grid, *ref, *state, t1_opts, rk3_dual_op, rk3_dual_stepper);
            configure_3dvar_from_cli(t1_opts, vcfg, rk3_dual_op.get());
            const echo::State* ens_bg_ptr = (n_ens >= 2 && vcfg.hybrid_beta > 0.0) ? state.get() : nullptr;
            echo::io::Balanced3DVarStats vstats{};
            const int n_assimilated = echo::io::apply_balanced_3dvar_deterministic(
                *grid, *ref, all_obs, *state, nullptr, vcfg, &vstats, nullptr, nullptr,
                ens_bg_ptr, nullptr, &varbc_state);
            rk3_dual_op.reset();
            rk3_dual_stepper.reset();
            if (n_assimilated > 0) {
                if ((vstats.n_abi_used > 0 || vstats.n_mw_used > 0) && t1_opts.enable_varbc) varbc_updated = true;
                if (!eff_varbc_out.empty() && t1_opts.enable_varbc &&
                    (varbc_updated || !t1_opts.varbc_file_path.empty() || !t1_opts.varbc_out_path.empty())) {
                    (void)echo::io::save_varbc_state(eff_varbc_out, varbc_state);
                }
                if (mcfg.enable_surface) restore_soil0_skin(bg_sfc_snap, *state);
                if (arm_3dvar_iau) {
                    echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
                    use_iau = true;
                } else if (mcfg.enable_surface) {
                    echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
                }
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            } else if (arm_3dvar_iau) {
                iau_inc = echo::da::IAUIncrement();
            }
        } else {
            const int n_assimilated = echo::io::apply_surface_obs_oi(*grid, *ref, all_obs, *state);
            if (n_assimilated > 0) {
                sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
            }
        }
    }

    std::vector<echo::da::Observation> letkf_obs;
    if (run_warm_letkf) {
        letkf_obs.reserve(all_obs.size());
        for (const auto& o : all_obs) {
            const auto tp = static_cast<echo::da::ObsType>(o.type);
            if (tp != echo::da::ObsType::Ceil && tp != echo::da::ObsType::ClrSky) {
                letkf_obs.push_back(o);
            }
        }
    }
    if (will_run_radar_letkf) {
        echo::io::FusedRadarConfig radar_cfg;
        size_t before = letkf_obs.size();
        if (echo::io::load_fused_radar_obs(fused_radar_path, *grid, radar_cfg, letkf_obs)) {
            std::cout << "  FusedRadar: Extracted " << (letkf_obs.size() - before)
                      << " support-weighted (u,v,w,dBZ) superobs from " << fused_radar_path << "\n";
        }
    }

    if (enable_letkf && n_ens >= 2 && !letkf_obs.empty()) {
        const bool arm_letkf_iau = (iau_steps > 0 && !has_radar_da && can_fit_iau_buffer(grid->cfg, 5.5));
        echo::View3D<echo::Real> bg_thp0;
        if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement(grid->cfg, iau_steps);
            stash_iau_bg(*state, iau_inc);
        } else if (mcfg.enable_surface) {
            bg_thp0 = snapshot_k0_thp(*state);
        }

        echo::da::LETKFConfig lcfg;
        lcfg.horiz_loc_m = rcfg.letkf.horiz_loc_m;
        lcfg.vert_loc_m = rcfg.letkf.vert_loc_m;
        lcfg.mult_inflation = rcfg.letkf.mult_inflation;
        lcfg.adaptive_inflation = rcfg.letkf.adaptive_inflation;
        lcfg.rtps_alpha = rcfg.letkf.rtps_alpha;
        lcfg.mask_aware_surface = rcfg.letkf.mask_aware_surface;
        lcfg.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
        lcfg.weight_stride_xy = rcfg.letkf.weight_stride_xy;
        lcfg.weight_stride_z = rcfg.letkf.weight_stride_z;
        lcfg.adaptive_obs_loc = true;
        bool has_w3d_obs = false;
        for (const auto& o : letkf_obs) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { has_w3d_obs = true; break; }
        }
        lcfg.assimilate_w = has_w3d_obs;

        auto t_da0 = std::chrono::steady_clock::now();
        auto stats = echo::da::assimilate_letkf(*grid, *ref, lcfg, letkf_obs, *state);
        Kokkos::fence();
        double da_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_da0).count();

        std::cout << "  LETKF DA  : " << stats.assimilated_obs << "/" << stats.total_obs
                  << " assimilated (" << stats.rejected_qc << " QC rejected) in "
                  << std::setprecision(2) << da_s << " s | RMSE " << std::setprecision(3)
                  << stats.prior_rmse << " -> " << stats.posterior_rmse
                  << " | Spread " << stats.mean_prior_spread << " -> " << stats.mean_posterior_spread << "\n";

        if (arm_letkf_iau && stats.assimilated_obs > 0) {
            echo::da::init_iau_from_analysis(*grid, *state, iau_inc);
            use_iau = true;
        } else if (arm_letkf_iau) {
            iau_inc = echo::da::IAUIncrement();
        } else if (stats.assimilated_obs > 0 && mcfg.enable_surface) {
            echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0, *state, 1.0);
            sync_surface_ic_diagnostics(*grid, *ref, mcfg, *state, /*perturb_soil=*/false);
        }
    }

    // 5a. Pass A: Full-domain MRMS+GOES storm seeding & strictly gated aloft clear-air suppression
    {
        const bool may_modify_rad_or_cld =
            (!mrms_goes_path.empty() || (!fused_radar_path.empty() && enable_radar_nudge) ||
             enable_cloud_analysis || has_cloud_obs(all_obs));
        PreRadarScreenSnap pr_snap;
        if (may_modify_rad_or_cld && mcfg.enable_surface) {
            pr_snap = snapshot_pre_radar_screen(*state);
        }
        bool radar_or_cloud_modified = false;
        if (!mrms_goes_path.empty()) {
            echo::io::FusedRadarConfig mrms_cfg;
            mrms_cfg.nudge_weight        = warm_started ? 0.52 : 0.85;
            if (warm_started) mrms_cfg.stratiform_qv_weight = 0.0;
            mrms_cfg.clear_air_z_min_m   = 800.0;
            mrms_cfg.clear_air_qv_cap_rh = 0.85;
            if (echo::io::apply_fused_radar_nudging(mrms_goes_path, *grid, *ref, mrms_cfg, *state)) {
                radar_or_cloud_modified = true;
                std::cout << "  MRMS+GOES : Applied Pass-A full-domain P3 & aloft clear-air analysis from "
                          << mrms_goes_path << "\n";
            }
        }

        // 5b. Pass B: Regional Gridded DA (4D multi-radar winds + exact P3 inverse + updraft balance; RK3-HEVI)
        if (!fused_radar_path.empty() && enable_radar_nudge) {
            echo::io::GriddedDAConfig gda_cfg;
            gda_cfg.enable_helmholtz_project = false;
            gda_cfg.enable_sup1_prior_blend  = t1_opts.cmra_sup1_blend;
            echo::io::GriddedDAStats gda_st;
            if (echo::io::apply_gridded_radar_da(
                    fused_radar_path, *grid, *ref, gda_cfg, *state, nullptr, &gda_st)) {
                radar_or_cloud_modified = true;
                std::cout << "  GriddedDA : Assimilated 4D multi-radar analysis from " << fused_radar_path
                          << " (uv=" << gda_st.n_uv_cells << " [sup2=" << gda_st.n_sup2_cells
                          << ", sup1=" << gda_st.n_sup1_cells << "], w=" << gda_st.n_w_levels
                          << ", wet=" << gda_st.n_wet_cells << ", updraft=" << gda_st.n_updraft_cells
                          << ", rk3_hevi)\n";
            }
        }

        // 5b2. GSD Cloud Analysis (based on NOAA/GSD HRRR; RK3-HEVI)
        if (run_cloud_analysis_if_enabled(*grid, *ref, mrms_goes_path, fused_radar_path, all_obs, enable_cloud_analysis, *state)) {
            radar_or_cloud_modified = true;
        }
        if (radar_or_cloud_modified && mcfg.enable_surface) {
            sync_surface_preserving_untouched(*grid, *ref, mcfg, pr_snap, *state);
        }
    }
    if (!eff_varbc_out.empty() && t1_opts.enable_varbc &&
        (varbc_updated || !t1_opts.varbc_file_path.empty() || !t1_opts.varbc_out_path.empty())) {
        (void)echo::io::save_varbc_state(eff_varbc_out, varbc_state);
    }

    // 5c. Optional Guarded Pre-Forecast Radar Latent Heating IAU (pre-cycling only; 0 B / 0 ms when omitted)
    echo::io::RadarLatentHeatingIAU lh_iau;
    if (!lh_iau_radar_path.empty()) {
        echo::io::LatentHeatingIAUConfig lh_cfg;
        const double dur_min = duration_s / 60.0;
        const double req_min = (lh_iau_minutes >= 0.0) ? lh_iau_minutes : std::min(dur_min, 15.0);
        lh_cfg.duration_s = std::max(0.0, std::min(60.0, req_min)) * 60.0;
        if (lh_iau.init(lh_iau_radar_path, *grid, lh_cfg)) {
            if (!lh_iau_radar_end_path.empty()) {
                lh_iau.set_end_reflectivity(lh_iau_radar_end_path, *grid);
            }
            std::cout << "  LH-IAU    : Guarded pre-forecast radar heating from " << lh_iau_radar_path
                      << " (window=" << std::fixed << std::setprecision(1) << lh_iau.duration_s() / 60.0
                      << " min, echo_cells=" << lh_iau.num_echo_cells()
                      << ", moving_end=" << (lh_iau.has_end_reflectivity() ? "ON" : "OFF")
                      << ", Q_max=" << std::setprecision(4) << lh_cfg.max_rate_k_s
                      << " K/s, dth_cap=" << std::setprecision(2) << lh_cfg.max_cum_dth_k << " K, rk3_hevi)\n";
        }
    }

    // 5d. Optional opt-in 4D-LETKF asynchronous observation trajectory (RK3-HEVI)
    echo::da::EnsembleObsTrajectory obs_4d_traj;
    if (!obs_4d_path.empty() && enable_letkf && n_ens >= 2) {
        std::vector<echo::da::Observation> obs_4d_host;
        int holdout_4d = 0;
        if (echo::io::load_obs_csv(obs_4d_path, *grid, obs_4d_host, &holdout_4d) && !obs_4d_host.empty()) {
            obs_4d_traj = echo::da::EnsembleObsTrajectory(obs_4d_host, n_ens);
            const int rec0 = echo::da::record_obs_slot(*grid, *ref, *state, 0.0, 0.5 * dt, obs_4d_traj);
            std::cout << "  4D-LETKF  : Armed async trajectory from " << obs_4d_path
                      << " (" << obs_4d_host.size() << " obs, " << holdout_4d
                      << " holdout excluded, t=0 recorded=" << rec0 << ", rk3_hevi)\n";
        }
    }

    // 6. Open optional time-varying Davies LBC streamer
    echo::io::LBCStreamer lbc;
    if (!lbc_path.empty()) {
        if (!lbc.open(lbc_path, *grid, mcfg.davies_width) || !lbc.update(0.0, *ref, *state)) {
            std::cerr << "[ECHO] ERROR: Failed to load valid LBC stream from " << lbc_path << "\n";
            return 1;
        }
        std::cout << "  LBC Stream: Opened " << lbc_path << " (" << lbc.num_times() << " time levels)\n";
    }

    // 7. Create CF-1.10 ensemble forecast writer & run forecast integration
    echo::Dycore dycore(*grid, *ref, mcfg);
    if (mcfg.enable_spp && n_ens > 1) {
        echo::ensemble::SPPConfig spp_cfg{};
        spp_cfg.enable_spp     = true;
        spp_cfg.tau_s          = rcfg.spp.tau_s;
        spp_cfg.sigma_r_skin   = rcfg.spp.sigma_r_skin;
        spp_cfg.sigma_z0       = rcfg.spp.sigma_z0;
        spp_cfg.sigma_edmf_ent = rcfg.spp.sigma_edmf_ent;
        spp_cfg.sigma_p3_rime  = rcfg.spp.sigma_p3_rime;
        spp_cfg.sigma_p3_auto  = rcfg.spp.sigma_p3_auto;
        spp_cfg.log_cap        = rcfg.spp.log_cap;
        dycore.configure_spp(spp_cfg);
    }
    echo::ensemble::EnsembleDiagnostics ens_diag(grid->cfg);
    echo::io::ForecastWriter writer;
    echo::io::ForecastWriterOptions fw_opts;
    fw_opts.members_mode  = members_mode;
    fw_opts.compress      = rcfg.io.compress;
    fw_opts.out_profile   = rcfg.io.out_profile;
    fw_opts.sync_interval = rcfg.io.sync_interval;
    bool has_writer = writer.create(out_path, meta, *grid, *state, fw_opts);
    if (has_writer) {
        std::cout << "  ForecastIO: " << out_path << " (profile=" << echo::to_string(writer.active_out_profile())
                  << ", compress=" << echo::to_string(writer.active_compression())
                  << ", sync_interval=" << fw_opts.sync_interval
                  << ", members=" << echo::to_string(members_mode) << ")\n";
        writer.append_step(0.0, *grid, *ref, *state, ens_diag);
    }

    echo::io::ForecastWriter subhourly_writer;
    bool has_subhourly = false;
    const double subhourly_interval_s = std::max(dt, rcfg.io.subhourly_interval_s);
    const int subhourly_stride = std::max(1, static_cast<int>(std::llround(subhourly_interval_s / dt)));
    if (!rcfg.io.subhourly_out_path.empty()) {
        echo::io::ForecastWriterOptions sh_opts;
        sh_opts.members_mode  = echo::MembersExportMode::None;
        sh_opts.compress      = rcfg.io.compress;
        sh_opts.out_profile   = echo::OutputProfile::Subhourly;
        sh_opts.sync_interval = rcfg.io.sync_interval;
        has_subhourly = subhourly_writer.create(rcfg.io.subhourly_out_path, meta, *grid, *state, sh_opts);
        if (has_subhourly) {
            std::cout << "  Subhourly : " << rcfg.io.subhourly_out_path
                      << " (profile=subhourly, every " << std::setprecision(0) << std::fixed
                      << subhourly_interval_s << " s, compress=" << echo::to_string(subhourly_writer.active_compression())
                      << ")\n";
            subhourly_writer.append_step(0.0, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
        }
    }

    const int total_steps = static_cast<int>(std::llround(duration_s / dt));
    const int out_stride = std::max(1, static_cast<int>(std::llround(out_interval_s / dt)));
    const int swath_stride = std::max(1, static_cast<int>(std::llround(60.0 / dt)));  // Track swaths every 60 s
    std::cout << "\nIntegrating " << total_steps << " RK3 steps (" << std::setprecision(2)
              << duration_s / 3600.0 << " h, dt=" << dt << " s, output every "
              << out_interval_s << " s)...\n";

    auto t_run0 = std::chrono::steady_clock::now();
    for (int step = 1; step <= total_steps; ++step) {
        if (use_iau && step <= iau_steps) {
            echo::da::apply_iau_step(*grid, iau_inc, *state, step);
            if (mcfg.enable_surface) {
                const double w_iau = echo::da::iau_hann_weight(step, iau_steps);
                echo::io::couple_soil_to_da_increment(*grid, *ref, iau_inc.dtheta_p, *state, w_iau);
            }
        }
        if (lbc.is_open() && (step % 6 == 1 || step == total_steps)) {
            lbc.update(state->sim_time_s, *ref, *state);
        }
        if (lh_iau.is_active()) {
            lh_iau.apply_step(state->sim_time_s, dt, *grid, *ref, *state);
        }
        dycore.step(*state, dt);

        if (obs_4d_traj.n_obs > 0) {
            echo::da::record_obs_slot(*grid, *ref, *state, state->sim_time_s, 0.5 * dt, obs_4d_traj);
        }

        if (step % swath_stride == 0 || step % out_stride == 0 || step == total_steps) {
            echo::ensemble::update_hazard_swaths(*grid, *ref, *state, ens_diag);
        }

        const bool is_out_rk3 = (step % out_stride == 0 || step == total_steps);
        const bool is_sh_rk3 = has_subhourly && (step % subhourly_stride == 0 || step == total_steps);
        if (is_out_rk3) {
            if (has_writer) {
                writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
            }
            if (is_sh_rk3) {
                subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag, /*skip_diag_compute=*/has_writer);
            }
            auto d0 = echo::io::compute_diagnostics(*grid, *ref, *state, 0);
            std::cout << "  [t=" << std::setw(6) << std::fixed << std::setprecision(0) << state->sim_time_s
                      << " s] max|w|=" << std::setprecision(2) << d0.max_abs_w
                      << " m/s | max|u|=" << d0.max_abs_u
                      << " m/s | max_qr=" << std::setprecision(2) << d0.max_qr * 1000.0
                      << " g/kg | max_qi=" << d0.max_qi * 1000.0 << " g/kg\n";
        } else if (is_sh_rk3) {
            subhourly_writer.append_step(state->sim_time_s, *grid, *ref, *state, ens_diag);
        }
    }
    Kokkos::fence();
    double run_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_run0).count();
    writer.close();
    if (has_subhourly) subhourly_writer.close();

    if (obs_4d_traj.n_obs > 0 && obs_4d_traj.count_recorded() > 0) {
        echo::da::LETKFConfig lcfg_4d;
        lcfg_4d.horiz_loc_m           = rcfg.letkf.horiz_loc_m;
        lcfg_4d.vert_loc_m            = rcfg.letkf.vert_loc_m;
        lcfg_4d.mult_inflation        = rcfg.letkf.mult_inflation;
        lcfg_4d.adaptive_inflation    = rcfg.letkf.adaptive_inflation;
        lcfg_4d.rtps_alpha            = rcfg.letkf.rtps_alpha;
        lcfg_4d.mask_aware_surface    = rcfg.letkf.mask_aware_surface;
        lcfg_4d.hydrostatic_rebalance = rcfg.letkf.hydrostatic_rebalance;
        lcfg_4d.weight_stride_xy      = rcfg.letkf.weight_stride_xy;
        lcfg_4d.weight_stride_z       = rcfg.letkf.weight_stride_z;
        lcfg_4d.adaptive_obs_loc      = true;
        lcfg_4d.assimilate_w          = false;
        for (const auto& o : obs_4d_traj.obs_host) {
            if (o.type == static_cast<int>(echo::da::ObsType::W3D)) { lcfg_4d.assimilate_w = true; break; }
        }
        echo::View3D<echo::Real> bg_thp0_4d;
        if (mcfg.enable_surface) bg_thp0_4d = snapshot_k0_thp(*state);
        auto st4d = echo::da::assimilate_4d_letkf(*grid, *ref, lcfg_4d, obs_4d_traj, *state);
        if (st4d.assimilated_obs > 0 && mcfg.enable_surface) {
            echo::io::couple_soil_from_bg_thp0(*grid, *ref, bg_thp0_4d, *state, 1.0);
        }
        std::cout << "  4D-LETKF  : Assimilated " << st4d.assimilated_obs << "/" << st4d.total_obs
                  << " (" << st4d.rejected_qc << " QC rej) | RMSE " << std::setprecision(3)
                  << st4d.prior_rmse << " -> " << st4d.posterior_rmse
                  << " | rho=" << std::setprecision(2) << st4d.applied_inflation << "\n";
    }

    if (!restart_out_path.empty()) {
        if (echo::io::save_restart_netcdf(restart_out_path, *grid, *state, ref.get())) {
            std::cout << "  Restart   : Saved warm-cycling checkpoint to " << restart_out_path << "\n";
        }
    }

    double mcups = (run_s > 0.0)
                       ? (static_cast<double>(grid->cfg.n_ens) * grid->cfg.nx * grid->cfg.ny *
                          grid->cfg.nz * total_steps / (run_s * 1.0e6))
                       : 0.0;
    std::cout << "\nCompleted forecast in " << std::setprecision(2) << run_s
              << " s (" << mcups << " MCUPS) -> " << out_path << "\n";
    return 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    int exit_code = 0;
    {
        std::cout << "====================================================================\n";
        std::cout << "  ECHO — Explicit Convection & Hydrodynamics Optimizer\n";
        std::cout << "====================================================================\n";
        std::cout << "Execution Space : " << echo::ExecSpace::name() << "\n";
        std::cout << "Concurrency     : " << echo::ExecSpace().concurrency() << "\n";
        std::cout << "FP64 HEVI Solver: "
#if defined(ECHO_USE_FP64_SOLVER) && (ECHO_USE_FP64_SOLVER == 1)
                  << "ON\n";
#else
                  << "OFF (Pure FP32)\n";
#endif
        std::cout << "BF16 Storage    : "
#if defined(ECHO_USE_BF16_STORAGE) && (ECHO_USE_BF16_STORAGE == 1)
                  << "ON (2 B/cell P3 hydrometeors, km, rad_dth_dt & tendencies)\n";
#else
                  << "OFF (FP32)\n";
#endif
        std::cout << "CUDA Graph RK3  : "
#if defined(KOKKOS_ENABLE_CUDA) && defined(ECHO_USE_CUDA_GRAPH) && (ECHO_USE_CUDA_GRAPH == 1)
                  << "ON\n";
#else
                  << "OFF\n";
#endif
        std::cout << "NetCDF4 I/O     : "
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
                  << "ON\n";
#else
                  << "OFF\n";
#endif

        std::string mode = (argc > 1) ? argv[1] : "smoke";
        if (mode == "run") {
            exit_code = run_real_case(argc, argv);
        } else if (mode == "config-init") {
            exit_code = run_config_init(argc, argv);
        } else if (mode == "config-check") {
            exit_code = run_config_check(argc, argv);
        } else if (mode == "--help" || mode == "-h" || mode == "help") {
            print_usage();
        } else {
            // Display operational presets
            auto hh = echo::GridConfig::hrrr_hrdps_2km(1);
            echo::LambertConformalProjection hh_proj(hh.ref_lat, hh.ref_lon, hh.truelat1, hh.truelat2);
            double hh_sw_lat, hh_sw_lon, hh_sw_m, hh_sw_f;
            double hh_ne_lat, hh_ne_lon, hh_ne_m, hh_ne_f;
            hh_proj.xy_to_latlon(-0.5 * hh.nx * hh.dx, -0.5 * hh.ny * hh.dy, hh_sw_lat, hh_sw_lon, hh_sw_m, hh_sw_f);
            hh_proj.xy_to_latlon(+0.5 * hh.nx * hh.dx, +0.5 * hh.ny * hh.dy, hh_ne_lat, hh_ne_lon, hh_ne_m, hh_ne_f);
            echo::RunConfig hh_rcfg;
            echo::make_preset_config("hrrr_hrdps_2km", hh_rcfg);
            auto hh_est = echo::estimate_config_memory_mb(hh_rcfg);

            auto gl = echo::GridConfig::great_lakes_2km(16);
            echo::LambertConformalProjection proj(gl.ref_lat, gl.ref_lon, gl.truelat1, gl.truelat2);
            double sw_lat, sw_lon, sw_m, sw_f;
            double ne_lat, ne_lon, ne_m, ne_f;
            proj.xy_to_latlon(-0.5 * gl.nx * gl.dx, -0.5 * gl.ny * gl.dy, sw_lat, sw_lon, sw_m, sw_f);
            proj.xy_to_latlon(+0.5 * gl.nx * gl.dx, +0.5 * gl.ny * gl.dy, ne_lat, ne_lon, ne_m, ne_f);

            std::cout << "\nDefault Dycore  : ECHO FFSL (semi-implicit FFSL + Fused Chebyshev 3D SLEVE, dt=60 s)\n";
            std::cout << "Baseline Dycore : RK3-HEVI  (Wicker-Skamarock RK3 + WENO5-Z + HEVI, --dycore rk3_hevi)\n";
            std::cout << "\nOperational Presets (configs/*.toml | echo config-init --preset <name>):\n";
            std::cout << "  1. hrrr_hrdps_2km                : " << hh.nx << " x " << hh.ny << " x " << hh.nz
                      << " (dx=2 km, z_top=32 km, 491.5M cells, ~" << std::fixed << std::setprecision(1)
                      << hh_est.total_mb / 1024.0 << " GB VRAM, SW " << std::setprecision(2)
                      << hh_sw_lat << "N/" << hh_sw_lon << "E -> NE " << hh_ne_lat << "N/" << hh_ne_lon << "E)\n";
            std::cout << "  2. great_lakes_2km               : " << gl.nx << " x " << gl.ny << " x " << gl.nz
                      << " (dx=2 km, ECHO FFSL default, SW " << std::fixed << std::setprecision(2)
                      << sw_lat << "N/" << sw_lon << "E -> NE " << ne_lat << "N/" << ne_lon << "E)\n";
            auto na6 = echo::GridConfig::north_america_6to12km(1);
            std::cout << "  3. north_america_6to12km         : " << na6.nx << " x " << na6.ny << " x " << na6.nz
                      << " (6->12 km C^2 stretch, RK3-HEVI baseline)\n";
            auto na = echo::GridConfig::north_america_stretched_gl2km(16);
            std::cout << "  4. north_america_stretched_gl2km : " << na.nx << " x " << na.ny << " x " << na.nz
                      << " (2->7 km C^2 stretch, RK3-HEVI baseline)\n";

            if (mode == "smoke") {
                bool use_rk3 = false;
                for (int a = 2; a < argc; ++a) {
                    std::string flag = argv[a];
                    if (flag == "--rk3" || flag == "--rk3-hevi" || flag == "--rk3_hevi") {
                        use_rk3 = true;
                    } else if (flag == "--ffsl" || flag == "--gale") {
                        use_rk3 = false;
                    }
                }

                if (use_rk3) {
                    echo::GridConfig cfg;
                    cfg.nx = 64;
                    cfg.ny = 64;
                    cfg.nz = 40;
                    cfg.n_ens = 4;
                    cfg.dx = 2000.0;
                    cfg.dy = 2000.0;
                    cfg.z_top = 18000.0;

                    echo::Grid grid(cfg);
                    echo::ReferenceState ref(grid);
                    ref.init_constant_N(grid, 300.0, 0.01);

                    echo::ModelConfig mcfg;
                    mcfg.dycore = echo::DycoreType::RK3Hevi;
                    mcfg.dt = 10.0;
                    mcfg.n_acoustic = 6;
                    mcfg.enable_microphysics = true;
                    mcfg.enable_p3_ice = true;

                    echo::State state(cfg);
                    state.init_moisture_from_ref(ref);
                    echo::Dycore dycore(grid, ref, mcfg);

                    std::cout << "\nRunning 4-member RK3-HEVI reference smoke test (" << cfg.nx << "x" << cfg.ny
                              << "x" << cfg.nz << ", state=" << std::setprecision(1)
                              << state.memory_mb() << " MB)...\n";

                    auto t0 = std::chrono::steady_clock::now();
                    dycore.advance(state, 10, mcfg.dt);
                    Kokkos::fence();
                    auto t1 = std::chrono::steady_clock::now();
                    double secs = std::chrono::duration<double>(t1 - t0).count();
                    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);

                    std::cout << "Completed 10 RK3-HEVI steps in " << std::setprecision(3) << secs
                              << " s | max|w|=" << std::scientific << diag.max_abs_w << " m/s\n";
                } else {
                    echo::GridConfig cfg;
                    cfg.nx = 32;
                    cfg.ny = 32;
                    cfg.nz = 32;
                    cfg.n_ens = 4;
                    cfg.dx = 2000.0;
                    cfg.dy = 2000.0;
                    cfg.z_top = 20000.0;

                    echo::Grid grid(cfg);
                    echo::ReferenceState ref(grid);
                    ref.init_constant_N(grid, 300.0, 0.01);

                    echo::ModelConfig mcfg;
                    mcfg.dycore = echo::DycoreType::FFSL;
                    mcfg.dt = 60.0;
                    mcfg.enable_microphysics = true;
                    mcfg.enable_p3_ice = true;
                    mcfg.ffsl.n_fast_modes = 10;

                    echo::State state(cfg);
                    state.init_moisture_from_ref(ref);
                    echo::ffsl::Ffsl3DDycore dycore(grid, ref, mcfg, mcfg.ffsl);
                    dycore.import_from_state(state);

                    std::cout << "\nRunning 4-member ECHO FFSL smoke test (" << cfg.nx << "x" << cfg.ny
                              << "x" << cfg.nz << ", dt=60 s, state=" << std::setprecision(1)
                              << state.memory_mb() << " MB)...\n";

                    auto t0 = std::chrono::steady_clock::now();
                    dycore.advance(state, 4, mcfg.dt);
                    Kokkos::fence();
                    auto t1 = std::chrono::steady_clock::now();
                    double secs = std::chrono::duration<double>(t1 - t0).count();
                    auto diag = echo::io::compute_diagnostics(grid, ref, state, 0);
                    const auto& gst = dycore.last_stats();

                    std::cout << "Completed 4 ECHO FFSL steps (240 s) in " << std::setprecision(3) << secs
                              << " s | max|w|=" << std::scientific << diag.max_abs_w
                              << " m/s | helm_res=" << gst.helm_rel_res
                              << " | dry_mass_drift=" << gst.dry_mass_rel_drift << "\n";
                }
            }
        }
    }
    Kokkos::finalize();
    return exit_code;
}
