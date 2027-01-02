#include "cli/real_case_helpers.hpp"
#include "io/cloud_soil_da.hpp"
#include "physics/surface/surface_layer.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

#ifdef KOKKOS_ENABLE_CUDA
#include <cuda_runtime.h>
#endif

namespace echo::cli {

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


void configure_3dvar_from_cli(const RealCaseCLIOptions& t1,
                              echo::io::Balanced3DVarConfig& vcfg,
                              const echo::da::DualResEnVarOp* dual_res_op) {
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
                                  const RealCaseCLIOptions& t1,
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
                // Convert GEPS sensible temperature T [K] -> potential temperature theta = T / pi_bar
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
                               bool include_q) {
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


}  // namespace echo::cli
