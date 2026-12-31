#include "core/config.hpp"
#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/boundary.hpp"
#include "dynamics/gale/gale_3d.hpp"
#include "ensemble/diagnostics.hpp"
#include "ensemble/letkf.hpp"
#include "ensemble/stochastic.hpp"
#include "io/dual_res_envar.hpp"
#include "io/radar_p3_inverse.hpp"
#include "io/real_case_io.hpp"
#include "io/satellite_ops.hpp"
#include "physics/microphysics/p3_column.hpp"
#include "physics/turbulence/pbl_tke.hpp"
#include "physics/radiation/radiation.hpp"
#include "physics/radiation/radiation_column.hpp"
#include "physics/surface/surface_layer.hpp"
#include <fstream>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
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

template <typename ViewT>
bool view_all_finite(const ViewT& v) {
    auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v);
    const size_t n = h.size();
    const auto* ptr = h.data();
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(static_cast<double>(ptr[i]))) return false;
    }
    return true;
}

template <typename ViewT>
bool view_bit_identical(const ViewT& a, const ViewT& b) {
    if (a.size() != b.size()) return false;
    auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
    auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
    return std::memcmp(ha.data(), hb.data(), ha.size() * sizeof(typename ViewT::value_type)) == 0;
}

template <typename ViewT>
double view_max_abs_diff(const ViewT& a, const ViewT& b) {
    auto ha = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, a);
    auto hb = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, b);
    const size_t n = std::min(ha.size(), hb.size());
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        m = std::max(m, std::abs(static_cast<double>(ha.data()[i]) - static_cast<double>(hb.data()[i])));
    }
    return m;
}

echo::GridConfig make_test_grid_cfg(int nx, int ny, int nz, int n_ens, bool davies = false) {
    echo::GridConfig gcfg = echo::GridConfig::great_lakes_2km(n_ens);
    gcfg.nx = nx;
    gcfg.ny = ny;
    gcfg.nz = nz;
    gcfg.ng = 3;
    gcfg.dx = 2000.0;
    gcfg.dy = 2000.0;
    gcfg.z_top = 14000.0;
    gcfg.dz_stretch = 1.6;
    gcfg.bc_x = davies ? echo::BoundaryType::Davies : echo::BoundaryType::Periodic;
    gcfg.bc_y = davies ? echo::BoundaryType::Davies : echo::BoundaryType::Periodic;
    gcfg.enable_coriolis = true;
    gcfg.enable_map_factors = false;
    gcfg.ref_lat = 43.8;
    gcfg.ref_lon = -79.8;
    return gcfg;
}

void init_moist_base_state(const echo::Grid& grid, echo::ReferenceState& ref) {
    ref.init_from_profile(
        grid,
        [](double z) { return 288.0 + 0.0040 * z; },
        [](double z) { return 0.010 * std::exp(-z / 2600.0); },
        echo::phys::p0);
}

void init_basic_atmos(const echo::Grid& grid, const echo::ReferenceState& ref, echo::State& state,
                      double u0 = 8.0, double v0 = 3.0) {
    auto h_u   = Kokkos::create_mirror_view(state.u);
    auto h_v   = Kokkos::create_mirror_view(state.v);
    auto h_w   = Kokkos::create_mirror_view(state.w);
    auto h_thp = Kokkos::create_mirror_view(state.theta_p);
    auto h_pip = Kokkos::create_mirror_view(state.pi_p);
    auto h_qv  = Kokkos::create_mirror_view(state.qv);
    auto h_tke = Kokkos::create_mirror_view(state.tke);
    auto h_qvb = ref.host_qv_bar();
    auto h_thb = ref.host_theta_bar();
    auto h_pib = ref.host_pi_bar();

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int nyt = grid.cfg.ny_tot();
    const int nxt = grid.cfg.nx_tot();

    for (int e = 0; e < ne; ++e) {
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < nyt; ++j) {
                for (int i = 0; i <= nxt; ++i) h_u(e, k, j, i) = static_cast<echo::Real>(u0);
                for (int i = 0; i < nxt; ++i) {
                    h_thp(e, k, j, i) = echo::Real(0.0);
                    h_pip(e, k, j, i) = echo::Real(0.0);
                    h_qv(e, k, j, i)  = h_qvb(k, j, i);
                    h_tke(e, k, j, i) = echo::Real(0.25);
                }
            }
            for (int j = 0; j <= nyt; ++j) {
                for (int i = 0; i < nxt; ++i) h_v(e, k, j, i) = static_cast<echo::Real>(v0);
            }
        }
        for (int k = 0; k <= nz; ++k) {
            for (int j = 0; j < nyt; ++j) {
                for (int i = 0; i < nxt; ++i) h_w(e, k, j, i) = echo::Real(0.0);
            }
        }
    }
    Kokkos::deep_copy(state.u, h_u);
    Kokkos::deep_copy(state.v, h_v);
    Kokkos::deep_copy(state.w, h_w);
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.pi_p, h_pip);
    Kokkos::deep_copy(state.qv, h_qv);
    Kokkos::deep_copy(state.tke, h_tke);

    auto h_tskin = Kokkos::create_mirror_view(state.sfc.t_skin);
    auto h_tsoil = Kokkos::create_mirror_view(state.sfc.t_soil);
    auto h_qsoil = Kokkos::create_mirror_view(state.sfc.q_soil);
    auto h_t2m   = Kokkos::create_mirror_view(state.sfc.t2m);
    auto h_q2m   = Kokkos::create_mirror_view(state.sfc.q2m);
    auto h_u10m  = Kokkos::create_mirror_view(state.sfc.u10m);
    auto h_v10m  = Kokkos::create_mirror_view(state.sfc.v10m);
    auto h_sst   = Kokkos::create_mirror_view(state.sfc.sst);
    for (int j = 0; j < nyt; ++j) {
        for (int i = 0; i < nxt; ++i) {
            const echo::Real t0 = h_thb(0, j, i) * h_pib(0, j, i);
            h_sst(j, i) = echo::Real(286.0);
            for (int e = 0; e < ne; ++e) {
                h_tskin(e, j, i) = t0;
                h_t2m(e, j, i)   = t0;
                h_q2m(e, j, i)   = h_qvb(0, j, i);
                h_u10m(e, j, i)  = static_cast<echo::Real>(u0);
                h_v10m(e, j, i)  = static_cast<echo::Real>(v0);
                for (int s = 0; s < echo::SurfaceState::N_SOIL; ++s) {
                    h_tsoil(e, s, j, i) = t0;
                    h_qsoil(e, s, j, i) = echo::Real(0.28);
                }
            }
        }
    }
    Kokkos::deep_copy(state.sfc.sst, h_sst);
    Kokkos::deep_copy(state.sfc.t_skin, h_tskin);
    Kokkos::deep_copy(state.sfc.t_soil, h_tsoil);
    Kokkos::deep_copy(state.sfc.q_soil, h_qsoil);
    Kokkos::deep_copy(state.sfc.t2m, h_t2m);
    Kokkos::deep_copy(state.sfc.q2m, h_q2m);
    Kokkos::deep_copy(state.sfc.u10m, h_u10m);
    Kokkos::deep_copy(state.sfc.v10m, h_v10m);
}

// ============================================================================
// Part 1 & Part 4: Full v5 Physics + 3M P3 + Smoke + Surface v5 + Restart & IO-3
// ============================================================================
void test_part1_and_part4_full_v5_and_io() {
    std::cout << "\n[Part 1] Integrated 3D GALE + Full v5 Physics (3M P3 + Smoke + W3.1/W3.2/W3.4)...\n";

    const int nx = 16, ny = 16, nz = 24;
    echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/false);
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    init_moist_base_state(grid, ref);

    echo::ModelConfig mcfg;
    mcfg.dycore               = echo::DycoreType::GALE;
    mcfg.dt                   = 60.0;
    mcfg.enable_turbulence    = true;
    mcfg.enable_pbl_tke       = true;
    mcfg.enable_surface       = true;
    mcfg.enable_surface_v5    = true;
    mcfg.enable_radiation     = true;
    mcfg.rad_dt               = 60.0;
    mcfg.start_day_of_year    = 180;
    mcfg.start_utc_seconds    = 17.0 * 3600.0;  // Local solar noon near -79.8E
    mcfg.enable_microphysics  = true;
    mcfg.enable_p3_ice        = true;
    mcfg.enable_p3_2cat_ice   = true;
    mcfg.enable_p3_3mom_ice   = true;
    mcfg.enable_smoke_tracer  = true;
    mcfg.smoke_rad_feedback   = true;
    mcfg.smoke_ccn_feedback   = true;

    echo::State state(gcfg, mcfg);
    state.allocate_smoke_dep();
    init_basic_atmos(grid, ref, state, 6.0, 2.0);

    check_cond(state.has_p3_2cat() && state.has_p3_3mom() && state.has_p3_3mom_cat2() &&
               state.has_smoke() && state.has_smoke_dep(),
               "State allocated 2-cat 3M P3 (zi1/zi2) + smoke + smoke_dep");

    const int ng = gcfg.ng;
    const int nyt = gcfg.ny_tot();
    const int nxt = gcfg.nx_tot();

    // Populate heterogeneous W3.1/W3.4 surface quadrants:
    //   Q0 (j<8, i<8): Boreal forest + 2-layer snowpack (forest_frac=0.8, snow_swe=40, gvf=0.75)
    //   Q1 (j<8, i>=8): Urban SLUCM-lite (urban_frac=0.75, gvf=0.25)
    //   Q2 (j>=8, i<8): Inland lake FLake-lite (land_mask=0, lake_depth=25m)
    //   Q3 (j>=8, i>=8): Vegetated rural land (gvf=0.65, soil_type=4)
    {
        auto h_lm   = Kokkos::create_mirror_view(state.sfc.land_mask);
        auto h_gvf  = Kokkos::create_mirror_view(state.sfc.gvf);
        auto h_st   = Kokkos::create_mirror_view(state.sfc.soil_type);
        auto h_for  = Kokkos::create_mirror_view(state.sfc.forest_frac);
        auto h_urb  = Kokkos::create_mirror_view(state.sfc.urban_frac);
        auto h_lkd  = Kokkos::create_mirror_view(state.sfc.lake_depth);
        auto h_swe  = Kokkos::create_mirror_view(state.sfc.snow_swe);
        auto h_tskn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
        auto h_tso  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_soil);

        for (int j = 0; j < nyt; ++j) {
            const int jl = std::clamp(j - ng, 0, ny - 1);
            for (int i = 0; i < nxt; ++i) {
                const int il = std::clamp(i - ng, 0, nx - 1);
                h_lm(j, i)  = echo::Real(1.0);
                h_gvf(j, i) = echo::Real(0.65);
                h_st(j, i)  = 4;
                h_for(j, i) = echo::Real(0.0);
                h_urb(j, i) = echo::Real(0.0);
                h_lkd(j, i) = echo::Real(0.0);
                h_swe(0, j, i) = echo::Real(0.0);
                if (jl < ny / 2 && il < nx / 2) {
                    h_for(j, i) = echo::Real(0.80);
                    h_gvf(j, i) = echo::Real(0.75);
                    h_swe(0, j, i) = echo::Real(40.0);
                    h_tskn(0, j, i) = echo::Real(270.0);
                    h_tso(0, 0, j, i) = echo::Real(271.5);
                } else if (jl < ny / 2 && il >= nx / 2) {
                    h_urb(j, i) = echo::Real(0.75);
                    h_gvf(j, i) = echo::Real(0.25);
                    h_st(j, i)  = 6;
                } else if (jl >= ny / 2 && il < nx / 2) {
                    h_lm(j, i)  = echo::Real(0.0);
                    h_lkd(j, i) = echo::Real(25.0);
                    h_gvf(j, i) = echo::Real(0.0);
                    h_tskn(0, j, i) = echo::Real(286.0);
                }
            }
        }
        Kokkos::deep_copy(state.sfc.land_mask, h_lm);
        Kokkos::deep_copy(state.sfc.gvf, h_gvf);
        Kokkos::deep_copy(state.sfc.soil_type, h_st);
        Kokkos::deep_copy(state.sfc.forest_frac, h_for);
        Kokkos::deep_copy(state.sfc.urban_frac, h_urb);
        Kokkos::deep_copy(state.sfc.lake_depth, h_lkd);
        Kokkos::deep_copy(state.sfc.snow_swe, h_swe);
        Kokkos::deep_copy(state.sfc.t_skin, h_tskn);
        Kokkos::deep_copy(state.sfc.t_soil, h_tso);
    }

    // Seed mixed-phase P3 cloud/rain/ice (3M zi1/zi2) in left half + wildfire smoke plume across domain
    {
        auto h_qc   = Kokkos::create_mirror_view(state.qc);
        auto h_nc   = Kokkos::create_mirror_view(state.nc);
        auto h_qr   = Kokkos::create_mirror_view(state.qr);
        auto h_nr   = Kokkos::create_mirror_view(state.nr);
        auto h_qi   = Kokkos::create_mirror_view(state.qi);
        auto h_qir  = Kokkos::create_mirror_view(state.qir);
        auto h_bir  = Kokkos::create_mirror_view(state.bir);
        auto h_ni   = Kokkos::create_mirror_view(state.ni);
        auto h_qi2  = Kokkos::create_mirror_view(state.qi2);
        auto h_qir2 = Kokkos::create_mirror_view(state.qir2);
        auto h_bir2 = Kokkos::create_mirror_view(state.bir2);
        auto h_ni2  = Kokkos::create_mirror_view(state.ni2);
        auto h_zi1  = Kokkos::create_mirror_view(state.zi1);
        auto h_zi2  = Kokkos::create_mirror_view(state.zi2);
        auto h_smk  = Kokkos::create_mirror_view(state.q_smoke);
        auto h_zs   = grid.host_z_s();

        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                const int gj = ng + j;
                for (int i = 0; i < nx; ++i) {
                    const int gi = ng + i;
                    const double z = static_cast<double>(h_zs(k, gj, gi));
                    // Wildfire smoke plume in lower-mid troposphere [0 .. 4.5 km]
                    if (z < 4500.0) {
                        h_smk(0, k, gj, gi) = echo::StorageReal(2.0e-4f);
                    }
                    // Precipitating mixed-phase cloud on i in [2..9], j in [2..13]
                    if (i >= 2 && i <= 9 && j >= 2 && j <= 13) {
                        if (z > 1000.0 && z < 4500.0) {
                            h_qc(0, k, gj, gi) = echo::StorageReal(6.0e-4f);
                            h_nc(0, k, gj, gi) = echo::StorageReal(1.5e8f);
                            h_qr(0, k, gj, gi) = echo::StorageReal(8.0e-4f);
                            h_nr(0, k, gj, gi) = echo::StorageReal(2.0e4f);
                        }
                        if (z >= 4000.0 && z < 9500.0) {
                            h_qi(0, k, gj, gi)   = echo::StorageReal(5.0e-4f);
                            h_qir(0, k, gj, gi)  = echo::StorageReal(1.0e-4f);
                            h_bir(0, k, gj, gi)  = echo::StorageReal(2.5e-7f);
                            h_ni(0, k, gj, gi)   = echo::StorageReal(5.0e4f);
                            h_zi1(0, k, gj, gi)  = echo::StorageReal(1.0e-12f);
                            h_qi2(0, k, gj, gi)  = echo::StorageReal(3.0e-4f);
                            h_qir2(0, k, gj, gi) = echo::StorageReal(2.5e-4f);
                            h_bir2(0, k, gj, gi) = echo::StorageReal(4.0e-7f);
                            h_ni2(0, k, gj, gi)  = echo::StorageReal(5.0e3f);
                            h_zi2(0, k, gj, gi)  = echo::StorageReal(2.0e-12f);
                        }
                    }
                }
            }
        }
        Kokkos::deep_copy(state.qc, h_qc);
        Kokkos::deep_copy(state.nc, h_nc);
        Kokkos::deep_copy(state.qr, h_qr);
        Kokkos::deep_copy(state.nr, h_nr);
        Kokkos::deep_copy(state.qi, h_qi);
        Kokkos::deep_copy(state.qir, h_qir);
        Kokkos::deep_copy(state.bir, h_bir);
        Kokkos::deep_copy(state.ni, h_ni);
        Kokkos::deep_copy(state.qi2, h_qi2);
        Kokkos::deep_copy(state.qir2, h_qir2);
        Kokkos::deep_copy(state.bir2, h_bir2);
        Kokkos::deep_copy(state.ni2, h_ni2);
        Kokkos::deep_copy(state.zi1, h_zi1);
        Kokkos::deep_copy(state.zi2, h_zi2);
        Kokkos::deep_copy(state.q_smoke, h_smk);
    }

    // Clone initial state for clear-sky SW dimming reference (identical except smoke_rad_feedback=false)
    echo::ModelConfig mcfg_nosmk = mcfg;
    mcfg_nosmk.smoke_rad_feedback = false;
    echo::State state_nosmk(gcfg, mcfg_nosmk);
    Kokkos::deep_copy(state_nosmk.u, state.u);
    Kokkos::deep_copy(state_nosmk.v, state.v);
    Kokkos::deep_copy(state_nosmk.w, state.w);
    Kokkos::deep_copy(state_nosmk.theta_p, state.theta_p);
    Kokkos::deep_copy(state_nosmk.pi_p, state.pi_p);
    Kokkos::deep_copy(state_nosmk.qv, state.qv);
    Kokkos::deep_copy(state_nosmk.tke, state.tke);
    Kokkos::deep_copy(state_nosmk.sfc.land_mask, state.sfc.land_mask);
    Kokkos::deep_copy(state_nosmk.sfc.t_skin, state.sfc.t_skin);

    echo::GaleSettings gcfg_dyn;
    gcfg_dyn.n_fast_modes = std::min(nz, 12);
    echo::gale::Gale3DDycore dycore(grid, ref, mcfg, gcfg_dyn);
    dycore.set_diag_interval(1);
    dycore.import_from_state(state);

    // Measure initial SW radiative dimming under clear-sky column (j=12, i=13) with vs without smoke
    echo::gale::Gale3DDycore dycore_nosmk(grid, ref, mcfg_nosmk, gcfg_dyn);
    dycore_nosmk.import_from_state(state_nosmk);
    dycore_nosmk.step_qdeim_radiation(state_nosmk, 0.0);
    dycore.step_qdeim_radiation(state, 0.0);
    {
        auto h_sw_smk = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.sw_down);
        auto h_sw_clr = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state_nosmk.sfc.sw_down);
        const double sw_s = static_cast<double>(h_sw_smk(0, ng + 12, ng + 13));
        const double sw_c = static_cast<double>(h_sw_clr(0, ng + 12, ng + 13));
        check_cond(sw_c > 200.0 && sw_s < sw_c - 10.0,
                   "W3.3B smoke Delta-Eddington SW dimming in GALE radiation",
                   "SW_clean=" + std::to_string(sw_c) + " W/m2, SW_smoke=" + std::to_string(sw_s) + " W/m2");
    }

    // Part 1A: Closed-atmosphere 3D GALE + PBL + Radiation + 2-cat 3M P3 + Smoke (exact dry & water conservation!)
    {
        echo::ModelConfig mcfg_closed = mcfg;
        mcfg_closed.enable_surface = false;
        echo::State state_closed(gcfg, mcfg_closed);
        state_closed.allocate_smoke_dep();
        Kokkos::deep_copy(state_closed.u, state.u);
        Kokkos::deep_copy(state_closed.v, state.v);
        Kokkos::deep_copy(state_closed.w, state.w);
        Kokkos::deep_copy(state_closed.theta_p, state.theta_p);
        Kokkos::deep_copy(state_closed.pi_p, state.pi_p);
        Kokkos::deep_copy(state_closed.qv, state.qv);
        Kokkos::deep_copy(state_closed.qc, state.qc);
        Kokkos::deep_copy(state_closed.nc, state.nc);
        Kokkos::deep_copy(state_closed.qr, state.qr);
        Kokkos::deep_copy(state_closed.nr, state.nr);
        Kokkos::deep_copy(state_closed.qi, state.qi);
        Kokkos::deep_copy(state_closed.qir, state.qir);
        Kokkos::deep_copy(state_closed.bir, state.bir);
        Kokkos::deep_copy(state_closed.ni, state.ni);
        Kokkos::deep_copy(state_closed.qi2, state.qi2);
        Kokkos::deep_copy(state_closed.qir2, state.qir2);
        Kokkos::deep_copy(state_closed.bir2, state.bir2);
        Kokkos::deep_copy(state_closed.ni2, state.ni2);
        Kokkos::deep_copy(state_closed.zi1, state.zi1);
        Kokkos::deep_copy(state_closed.zi2, state.zi2);
        Kokkos::deep_copy(state_closed.q_smoke, state.q_smoke);
        Kokkos::deep_copy(state_closed.tke, state.tke);
        Kokkos::deep_copy(state_closed.sfc.land_mask, state.sfc.land_mask);
        Kokkos::deep_copy(state_closed.sfc.t_skin, state.sfc.t_skin);

        echo::gale::Gale3DDycore dyc_closed(grid, ref, mcfg_closed, gcfg_dyn);
        dyc_closed.set_diag_interval(1);
        dyc_closed.import_from_state(state_closed);
        double max_h_c = 0.0;
        for (int step = 0; step < 6; ++step) {
            dyc_closed.step(state_closed, 60.0);
            max_h_c = std::max(max_h_c, dyc_closed.last_stats().helm_rel_res);
        }
        const auto& st_c = dyc_closed.last_stats();
        check_cond(st_c.dry_mass_rel_drift < 1.0e-13,
                   "Exact FP64 dry-mass conservation < 1e-13 (closed 3M P3 + smoke)",
                   "dry_drift=" + std::to_string(st_c.dry_mass_rel_drift));
        check_cond(st_c.water_rel_drift < 1.0e-6,
                   "Total water conservation < 1e-6 (closed 3M P3 + smoke)",
                   "wat_drift=" + std::to_string(st_c.water_rel_drift));
        check_cond(max_h_c <= 2.5e-4,
                   "Closed-atmosphere Helmholtz residual <= 2.5e-4",
                   "max_helm=" + std::to_string(max_h_c));
    }

    // Part 1B: Full 4-physics coupled integration (including W3.1/W3.4 surface snow/canopy/FLake/urban)
    double max_helm = 0.0;
    for (int step = 0; step < 6; ++step) {
        dycore.step(state, 60.0);
        max_helm = std::max(max_helm, dycore.last_stats().helm_rel_res);
    }
    const auto& st = dycore.last_stats();

    const bool all_fin = view_all_finite(state.u) && view_all_finite(state.v) &&
                         view_all_finite(state.w) && view_all_finite(state.theta_p) &&
                         view_all_finite(state.pi_p) && view_all_finite(state.qv) &&
                         view_all_finite(state.qc) && view_all_finite(state.qr) &&
                         view_all_finite(state.qi) && view_all_finite(state.qi2) &&
                         view_all_finite(state.zi1) && view_all_finite(state.zi2) &&
                         view_all_finite(state.q_smoke) && view_all_finite(state.tke) &&
                         view_all_finite(state.sfc.t_skin) && view_all_finite(state.sfc.t_snow0) &&
                         view_all_finite(state.sfc.t_veg) && view_all_finite(state.sfc.lake_t_ml);
    check_cond(all_fin, "Zero NaNs across all prognostic 3D/2D v5 fields");
    check_cond(st.dry_mass_rel_drift < 1.0e-13,
               "Exact FP64 dry-mass conservation < 1e-13 (full 4-physics + W3.1/W3.4)",
               "dry_drift=" + std::to_string(st.dry_mass_rel_drift));
    check_cond(max_helm <= 2.5e-4,
               "Full 4-physics Helmholtz residual <= 2.5e-4",
               "max_helm=" + std::to_string(max_helm));

    // Check smoke positivity, wet scavenging & dry deposition
    {
        auto h_smk = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.q_smoke);
        auto h_wd  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.smoke_wet_dep);
        auto h_dd  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.smoke_dry_dep);
        double min_smk = 1.0e30, max_smk = 0.0, max_wd = 0.0, max_dd = 0.0;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const double v = static_cast<double>(static_cast<float>(h_smk(0, k, ng + j, ng + i)));
                    min_smk = std::min(min_smk, v);
                    max_smk = std::max(max_smk, v);
                }
            }
        }
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                max_wd = std::max(max_wd, static_cast<double>(h_wd(0, ng + j, ng + i)));
                max_dd = std::max(max_dd, static_cast<double>(h_dd(0, ng + j, ng + i)));
            }
        }
        check_cond(min_smk >= 0.0 && max_smk > 1.0e-6,
                   "W3.3B q_smoke non-negative & transported",
                   "min=" + std::to_string(min_smk) + ", max=" + std::to_string(max_smk));
        check_cond(max_wd > 0.0 && max_dd > 0.0,
                   "W3.3B smoke wet scavenging & dry deposition active",
                   "max_wet=" + std::to_string(max_wd) + ", max_dry=" + std::to_string(max_dd));
    }

    // Check 3M P3 zi1/zi2 non-negative, bounded & active
    {
        auto h_zi1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.zi1);
        auto h_zi2 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.zi2);
        double min_z1 = 1.0e30, max_z1 = 0.0, min_z2 = 1.0e30, max_z2 = 0.0;
        for (int k = 0; k < nz; ++k) {
            for (int j = 0; j < ny; ++j) {
                for (int i = 0; i < nx; ++i) {
                    const double z1 = static_cast<double>(static_cast<float>(h_zi1(0, k, ng + j, ng + i)));
                    const double z2 = static_cast<double>(static_cast<float>(h_zi2(0, k, ng + j, ng + i)));
                    min_z1 = std::min(min_z1, z1); max_z1 = std::max(max_z1, z1);
                    min_z2 = std::min(min_z2, z2); max_z2 = std::max(max_z2, z2);
                }
            }
        }
        check_cond(min_z1 >= 0.0 && min_z2 >= 0.0 && max_z1 > 0.0 && max_z1 < 1.0 && max_z2 < 1.0,
                   "W3.3A 3M P3 zi1/zi2 bounded & active",
                   "max_zi1=" + std::to_string(max_z1) + ", max_zi2=" + std::to_string(max_z2));
    }

    // Check W3.1/W3.4 2-layer snow, 2-source canopy, FLake-lite, Urban states active
    {
        auto h_tsn0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_snow0);
        auto h_tveg  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_veg);
        auto h_lktml = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.lake_t_ml);
        auto h_tskn  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
        const double tsn0 = static_cast<double>(h_tsn0(0, ng + 2, ng + 2));      // Q0 boreal snow
        const double tveg = static_cast<double>(h_tveg(0, ng + 2, ng + 2));      // Q0 boreal canopy
        const double tlk  = static_cast<double>(h_lktml(0, ng + 12, ng + 2));    // Q2 FLake-lite
        const double turb = static_cast<double>(h_tskn(0, ng + 2, ng + 12));     // Q1 Urban
        check_cond(tsn0 > 200.0 && tsn0 <= 273.16 && tveg > 200.0 && tlk > 270.0 && turb > 250.0,
                   "W3.1/W3.4 snow/canopy/FLake-lite/urban prognostic fields active",
                   "t_snow0=" + std::to_string(tsn0) + ", t_veg=" + std::to_string(tveg) +
                   ", lake_t_ml=" + std::to_string(tlk) + ", t_urban=" + std::to_string(turb));
    }

    // Part 4: Restart NetCDF round-trip + init NetCDF W3.1/W3.4 round-trip + IO-3 Core vs Full
    std::cout << "\n[Part 4] Restart Round-Trip (v5 tracers + W3.1/W3.4) & IO-3 Core vs Full...\n";
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    const std::string rst_path  = "/tmp/echo_v5_int_restart.nc";
    const std::string init_path = "/tmp/echo_v5_int_init.nc";
    const std::string full_path = "/tmp/echo_v5_int_full.nc";
    const std::string core_path = "/tmp/echo_v5_int_core.nc";

    const bool saved_rst = echo::io::save_restart_netcdf(rst_path, grid, state, &ref);
    echo::State state_reloaded(gcfg, mcfg);
    state_reloaded.allocate_smoke_dep();
    const bool loaded_rst = saved_rst && echo::io::load_restart_netcdf(rst_path, grid, state_reloaded, &ref);
    const double diff_u    = view_max_abs_diff(state.u, state_reloaded.u);
    const double diff_zi1  = view_max_abs_diff(state.zi1, state_reloaded.zi1);
    const double diff_zi2  = view_max_abs_diff(state.zi2, state_reloaded.zi2);
    const double diff_smk  = view_max_abs_diff(state.q_smoke, state_reloaded.q_smoke);
    const double diff_wd   = view_max_abs_diff(state.smoke_wet_dep, state_reloaded.smoke_wet_dep);
    const double diff_tsn0 = view_max_abs_diff(state.sfc.t_snow0, state_reloaded.sfc.t_snow0);
    const double diff_tveg = view_max_abs_diff(state.sfc.t_veg, state_reloaded.sfc.t_veg);
    const double diff_lkt  = view_max_abs_diff(state.sfc.lake_t_ml, state_reloaded.sfc.lake_t_ml);
    check_cond(loaded_rst &&
               std::abs(state.sim_time_s - state_reloaded.sim_time_s) < 1.0e-12 &&
               diff_u < 1.0e-6 && diff_zi1 < 1.0e-6 && diff_zi2 < 1.0e-6 &&
               diff_smk < 1.0e-6 && diff_wd < 1.0e-12 &&
               diff_tsn0 < 1.0e-5 && diff_tveg < 1.0e-5 && diff_lkt < 1.0e-5,
               "Exact restart round-trip (u, zi1, zi2, q_smoke, smoke_dep, t_snow0, t_veg, lake_t_ml)",
               "max_diff_smk=" + std::to_string(diff_smk) + ", max_diff_tsn0=" + std::to_string(diff_tsn0));

    // Static init NetCDF round-trip for W3.1/W3.4 fields
    echo::io::CaseMetadata meta;
    meta.grid_cfg = gcfg;
    meta.day_of_year = 180.0;
    meta.utc_hour = 17.0;
    const bool wrote_init = echo::io::write_init_netcdf(init_path, meta, grid, ref, state, 0);
    echo::io::CaseMetadata meta2;
    std::unique_ptr<echo::Grid> grid2;
    std::unique_ptr<echo::ReferenceState> ref2;
    std::unique_ptr<echo::State> state2;
    const bool loaded_init = wrote_init && echo::io::load_init_netcdf(init_path, 1, meta2, grid2, ref2, state2);
    double diff_for = 1.0, diff_urb = 1.0, diff_lkd = 1.0;
    if (loaded_init && state2) {
        diff_for = view_max_abs_diff(state.sfc.forest_frac, state2->sfc.forest_frac);
        diff_urb = view_max_abs_diff(state.sfc.urban_frac, state2->sfc.urban_frac);
        diff_lkd = view_max_abs_diff(state.sfc.lake_depth, state2->sfc.lake_depth);
    }
    check_cond(loaded_init && diff_for < 1.0e-6 && diff_urb < 1.0e-6 && diff_lkd < 1.0e-5,
               "Init NetCDF round-trip preserves W3.1/W3.4 forest_frac/urban_frac/lake_depth");

    // IO-3 OutputProfile::Full vs OutputProfile::Core
    echo::ensemble::EnsembleDiagnostics ens_diag(gcfg);
    echo::io::ForecastWriter w_full, w_core;
    echo::io::ForecastWriterOptions opt_full, opt_core;
    opt_full.members_mode = echo::MembersExportMode::None;
    opt_full.out_profile  = echo::OutputProfile::Full;
    opt_core.members_mode = echo::MembersExportMode::None;
    opt_core.out_profile  = echo::OutputProfile::Core;
    bool ok_full = w_full.create(full_path, meta, grid, state, opt_full) &&
                   w_full.append_step(0.0, grid, ref, state, ens_diag) &&
                   w_full.append_step(360.0, grid, ref, state, ens_diag);
    w_full.close();
    bool ok_core = w_core.create(core_path, meta, grid, state, opt_core) &&
                   w_core.append_step(0.0, grid, ref, state, ens_diag) &&
                   w_core.append_step(360.0, grid, ref, state, ens_diag);
    w_core.close();

    int nvars_full = 0, nvars_core = 0;
    bool full_has_swd_tskin = false, core_omits_swd_tskin = false, full_vals_match = false;
    double dbg_swd_nc = -1.0, dbg_swd_st = -1.0, dbg_tsk_nc = -1.0, dbg_tsk_st = -1.0;
    if (ok_full && ok_core) {
        int ncid = -1;
        if (nc_open(full_path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
            nc_inq_nvars(ncid, &nvars_full);
            int vid_swd = -1, vid_tskn = -1;
            full_has_swd_tskin = (nc_inq_varid(ncid, "sw_down_mean", &vid_swd) == NC_NOERR &&
                                  nc_inq_varid(ncid, "t_skin_mean", &vid_tskn) == NC_NOERR);
            if (full_has_swd_tskin) {
                std::vector<float> swd_buf(static_cast<size_t>(ny) * nx, -999.0f);
                std::vector<float> tsk_buf(static_cast<size_t>(ny) * nx, -999.0f);
                size_t start[3] = {1, 0, 0};
                size_t count[3] = {1, static_cast<size_t>(ny), static_cast<size_t>(nx)};
                if (nc_get_vara_float(ncid, vid_swd, start, count, swd_buf.data()) == NC_NOERR &&
                    nc_get_vara_float(ncid, vid_tskn, start, count, tsk_buf.data()) == NC_NOERR) {
                    auto h_swd_s = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.sw_down);
                    auto h_tsk_s = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
                    dbg_swd_nc = static_cast<double>(swd_buf[12 * nx + 13]);
                    dbg_swd_st = static_cast<double>(h_swd_s(0, ng + 12, ng + 13));
                    dbg_tsk_nc = static_cast<double>(tsk_buf[12 * nx + 13]);
                    dbg_tsk_st = static_cast<double>(h_tsk_s(0, ng + 12, ng + 13));
                    const double e_swd = std::abs(dbg_swd_nc - dbg_swd_st);
                    const double e_tsk = std::abs(dbg_tsk_nc - dbg_tsk_st);
                    full_vals_match = (dbg_swd_nc > 10.0 && dbg_tsk_nc > 250.0 &&
                                       e_swd < 1.0e-3 && e_tsk < 1.0e-3);
                }
            }
            nc_close(ncid);
        }
        if (nc_open(core_path.c_str(), NC_NOWRITE, &ncid) == NC_NOERR) {
            nc_inq_nvars(ncid, &nvars_core);
            int vid_tmp = -1;
            core_omits_swd_tskin = (nc_inq_varid(ncid, "sw_down_mean", &vid_tmp) != NC_NOERR &&
                                    nc_inq_varid(ncid, "t_skin_mean", &vid_tmp) != NC_NOERR);
            nc_close(ncid);
        }
    }
    const auto sz_full = std::filesystem::exists(full_path) ? std::filesystem::file_size(full_path) : 0u;
    const auto sz_core = std::filesystem::exists(core_path) ? std::filesystem::file_size(core_path) : 0u;
    check_cond(ok_full && ok_core &&
               w_full.active_out_profile() == echo::OutputProfile::Full &&
               w_core.active_out_profile() == echo::OutputProfile::Core &&
               nvars_core > 15 && nvars_core < nvars_full / 2 && sz_core < sz_full &&
               full_has_swd_tskin && core_omits_swd_tskin && full_vals_match,
               "IO-3 ForecastWriter Core vs Full profile + v5.3.2 sw_down_mean/t_skin_mean export",
               "nvars_core=" + std::to_string(nvars_core) + "/" + std::to_string(nvars_full) +
               ", bytes_core=" + std::to_string(sz_core) + "/" + std::to_string(sz_full) +
               ", swd=" + std::to_string(dbg_swd_nc) + "/" + std::to_string(dbg_swd_st) +
               ", tsk=" + std::to_string(dbg_tsk_nc) + "/" + std::to_string(dbg_tsk_st));

    std::remove(rst_path.c_str());
    std::remove(init_path.c_str());
    std::remove(full_path.c_str());
    std::remove(core_path.c_str());
#else
    check_cond(true, "NetCDF disabled at build time; IO checks skipped");
#endif
}

// ============================================================================
// Part 2: W4.2 GPU SPP Ensemble Spread + W2.4 Ensemble-Safe Spectral Nudging
// ============================================================================
void test_part2_spp_and_spectral_nudging() {
    std::cout << "\n[Part 2] Multi-Member GPU SPP Spread + W2.4 Ensemble-Safe Spectral Nudging...\n";

    const int nx = 16, ny = 16, nz = 20, ne = 4;
    echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, ne, /*davies=*/true);
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    init_moist_base_state(grid, ref);

    echo::ModelConfig mcfg;
    mcfg.dycore                     = echo::DycoreType::GALE;
    mcfg.dt                         = 60.0;
    mcfg.enable_turbulence          = true;
    mcfg.enable_pbl_tke             = true;
    mcfg.enable_surface             = true;
    mcfg.enable_radiation           = true;
    mcfg.rad_dt                     = 60.0;
    mcfg.start_day_of_year          = 180;
    mcfg.start_utc_seconds          = 17.0 * 3600.0;
    mcfg.enable_microphysics        = true;
    mcfg.enable_p3_ice              = true;
    mcfg.enable_sppt                = false;
    mcfg.enable_skeb                = false;
    mcfg.enable_spp                 = true;
    mcfg.enable_spectral_nudging    = true;
    mcfg.spec_nudge_tau_s           = echo::Real(1800.0);
    mcfg.spectral_nudge_tau         = 1800.0;
    mcfg.spectral_nudge_wavelength_m = 20000.0;
    mcfg.spec_nudge_ens_mean_only   = true;

    echo::State state(gcfg, mcfg);
    init_basic_atmos(grid, ref, state, 8.0, 2.0);

    // Seed identical clouds across all 4 members so SPP auto/rime/EDMF/surface all fire from identical ICs!
    const int ng = gcfg.ng;
    {
        auto h_qc = Kokkos::create_mirror_view(state.qc);
        auto h_nc = Kokkos::create_mirror_view(state.nc);
        auto h_qi = Kokkos::create_mirror_view(state.qi);
        auto h_ni = Kokkos::create_mirror_view(state.ni);
        for (int e = 0; e < ne; ++e) {
            for (int k = 3; k < 10; ++k) {
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        h_qc(e, k, ng + j, ng + i) = echo::StorageReal(8.0e-4f);
                        h_nc(e, k, ng + j, ng + i) = echo::StorageReal(1.2e8f);
                        if (k >= 7) {
                            h_qi(e, k, ng + j, ng + i) = echo::StorageReal(3.0e-4f);
                            h_ni(e, k, ng + j, ng + i) = echo::StorageReal(3.0e4f);
                        }
                    }
                }
            }
        }
        Kokkos::deep_copy(state.qc, h_qc);
        Kokkos::deep_copy(state.nc, h_nc);
        Kokkos::deep_copy(state.qi, h_qi);
        Kokkos::deep_copy(state.ni, h_ni);
    }

    // Set Davies LBC target shifted by +2 K theta_p and +3 m/s u so spectral nudging acts aloft
    state.lbc.active = true;
    auto set_lbc_const = [](echo::CompactLBCField& f, echo::Real val) {
        f.use_const = true;
        f.const_val = val;
    };
    set_lbc_const(state.lbc.u_tgt,       echo::Real(11.0));
    set_lbc_const(state.lbc.v_tgt,       echo::Real(2.0));
    set_lbc_const(state.lbc.w_tgt,       echo::Real(0.0));
    set_lbc_const(state.lbc.theta_p_tgt, echo::Real(2.0));
    set_lbc_const(state.lbc.pi_p_tgt,    echo::Real(0.0));
    set_lbc_const(state.lbc.qv_tgt,      echo::Real(0.005));

    echo::GaleSettings gcfg_dyn;
    gcfg_dyn.n_fast_modes = std::min(nz, 12);
    echo::gale::Gale3DDycore dycore(grid, ref, mcfg, gcfg_dyn);
    echo::ensemble::SPPConfig spp_cfg{};
    spp_cfg.enable_spp = true;
    dycore.configure_spp(spp_cfg);
    dycore.import_from_state(state);

    check_cond(!dycore.spec_nudge_per_member_lbc() && std::abs(dycore.spec_nudge_tau_s() - 1800.0) < 1.0e-6,
               "W2.4 spectral nudging config wired into Gale3DDycore (ens_mean_only, tau=1800s)");

    double max_helm = 0.0;
    for (int s = 0; s < 4; ++s) {
        dycore.step(state, 60.0);
        max_helm = std::max(max_helm, dycore.last_stats().helm_rel_res);
    }

    auto h_tskn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.sfc.t_skin);
    auto h_thp  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.theta_p);
    auto h_qr   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qr);
    double max_tskn_spread = 0.0, max_thp_spread = 0.0, max_qr_spread = 0.0;
    double mean_thp_aloft = 0.0;
    int cnt_aloft = 0;
    for (int j = 4; j < ny - 4; ++j) {
        for (int i = 4; i < nx - 4; ++i) {
            double mt = 0.0;
            for (int e = 0; e < ne; ++e) mt += static_cast<double>(h_tskn(e, ng + j, ng + i));
            mt /= ne;
            double vt = 0.0;
            for (int e = 0; e < ne; ++e) {
                const double d = static_cast<double>(h_tskn(e, ng + j, ng + i)) - mt;
                vt += d * d;
            }
            max_tskn_spread = std::max(max_tskn_spread, std::sqrt(vt / ne));

            for (int k = 0; k < nz; ++k) {
                double mth = 0.0, mqr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    mth += static_cast<double>(h_thp(e, k, ng + j, ng + i));
                    mqr += static_cast<double>(static_cast<float>(h_qr(e, k, ng + j, ng + i)));
                }
                mth /= ne; mqr /= ne;
                if (k >= nz / 2) { mean_thp_aloft += mth; ++cnt_aloft; }
                double vth = 0.0, vqr = 0.0;
                for (int e = 0; e < ne; ++e) {
                    const double d1 = static_cast<double>(h_thp(e, k, ng + j, ng + i)) - mth;
                    const double d2 = static_cast<double>(static_cast<float>(h_qr(e, k, ng + j, ng + i))) - mqr;
                    vth += d1 * d1; vqr += d2 * d2;
                }
                max_thp_spread = std::max(max_thp_spread, std::sqrt(vth / ne));
                max_qr_spread  = std::max(max_qr_spread,  std::sqrt(vqr / ne));
            }
        }
    }
    mean_thp_aloft /= std::max(1, cnt_aloft);

    check_cond(view_all_finite(state.theta_p) && view_all_finite(state.u) && max_helm <= 2.5e-4,
               "SPP + W2.4 ensemble run finite & well-conditioned",
               "max_helm=" + std::to_string(max_helm));
    check_cond(max_tskn_spread > 1.0e-4 && max_thp_spread > 1.0e-4 && max_qr_spread > 1.0e-7,
               "W4.2 GPU SPP generates ensemble spread > 0 from identical ICs",
               "std_tskin=" + std::to_string(max_tskn_spread) +
               ", std_thp=" + std::to_string(max_thp_spread) +
               ", std_qr=" + std::to_string(max_qr_spread));
    check_cond(mean_thp_aloft > 0.05,
               "W2.4 spectral nudging relaxes aloft ensemble mean toward LBC target",
               "mean_thp_aloft=" + std::to_string(mean_thp_aloft) + " K");
}

// ============================================================================
// Part 3: W2.1/W2.2 Hybrid EnVar + GPS-IPW + GOES ABI + Online VarBC
// ============================================================================
void test_part3_hybrid_envar_ipw_abi_varbc() {
    std::cout << "\n[Part 3] W2.1/W2.2 Hybrid EnVar + GPS-IPW + GOES ABI + Online VarBC...\n";

    const int nx = 16, ny = 16, nz = 20, ne = 4;
    echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, ne, /*davies=*/false);
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    init_moist_base_state(grid, ref);

    echo::State state(gcfg);
    init_basic_atmos(grid, ref, state, 10.0, 0.0);
    echo::ensemble::StochasticEngine::add_ic_perturbations(
        grid, state, echo::Real(0.8), echo::Real(1.2), echo::Real(0.0005), 12345ULL, 4, &ref);

    // Build synthetic observations: T2m, Psfc, U3D, IPW, and biased GOES ABI WV62 + IR103
    std::vector<echo::da::Observation> obs;
    const double cx = 0.5 * nx * gcfg.dx;
    const double cy = 0.5 * ny * gcfg.dy;
    auto push_ob = [&](echo::da::ObsType tp, double ox, double oy, double oz, double val, double err, double aux = 0.0) {
        echo::da::Observation o{};
        o.x_m = static_cast<echo::Real>(ox);
        o.y_m = static_cast<echo::Real>(oy);
        o.z_m = static_cast<echo::Real>(oz);
        o.value = static_cast<echo::Real>(val);
        o.error_std = static_cast<echo::Real>(err);
        o.type = static_cast<int>(tp);
        o.aux_param = static_cast<echo::Real>(aux);
        obs.push_back(o);
    };
    push_ob(echo::da::ObsType::T2m,  cx, cy, 2.0, 290.5, 1.0);
    push_ob(echo::da::ObsType::Psfc, cx, cy, 0.0, 101100.0, 100.0);
    push_ob(echo::da::ObsType::U3D,  cx, cy, 3000.0, 13.0, 1.5);
    push_ob(echo::da::ObsType::IPW,  cx, cy, 0.0, 26.0, 2.0);
    // Add 4 GOES ABI WV62 pixels + 4 IR103 pixels with a systematic +3.0 K warm bias
    for (int dj = -1; dj <= 1; dj += 2) {
        for (int di = -1; di <= 1; di += 2) {
            const double ox = cx + di * 6000.0;
            const double oy = cy + dj * 6000.0;
            push_ob(echo::da::ObsType::ABI_WV62,  ox, oy, 0.0, 240.0, 2.5, 25.0);
            push_ob(echo::da::ObsType::ABI_IR103, ox, oy, 0.0, 286.0, 2.5, 25.0);
        }
    }

    echo::ModelConfig mcfg;
    mcfg.dycore = echo::DycoreType::GALE;
    echo::GaleSettings gcfg_dyn;
    gcfg_dyn.n_fast_modes = std::min(nz, 12);
    echo::gale::Gale3DDycore dycore(grid, ref, mcfg, gcfg_dyn);

    echo::io::Balanced3DVarConfig vcfg;
    vcfg.hybrid_beta  = 0.5;
    vcfg.enable_varbc = true;
    vcfg.max_cg_iters = 40;
    echo::io::VarBCState varbc;
    varbc.enabled = true;
    echo::io::Balanced3DVarStats vst{};

    const int n_used = echo::io::apply_balanced_3dvar_deterministic(
        grid, ref, obs, state, &dycore.helmholtz(), vcfg, &vst,
        &dycore.scratch_rhs(), &dycore.scratch_dphi(),
        &state, nullptr, &varbc);

    const bool varbc_updated = (std::abs(varbc.beta[0][0]) > 1.0e-4 || std::abs(varbc.beta[3][0]) > 1.0e-4);
    check_cond(n_used > 0 && vst.n_ipw_used > 0 && vst.n_abi_used > 0 &&
               vst.cost_monotone && vst.cost_final < vst.cost_initial &&
               vst.hybrid_beta_eff > 0.4 && varbc_updated &&
               view_all_finite(state.theta_p) && view_all_finite(state.qv),
               "Hybrid EnVar + IPW + GOES ABI + Online VarBC converges monotonically",
               "used=" + std::to_string(n_used) + ", ipw=" + std::to_string(vst.n_ipw_used) +
               ", abi=" + std::to_string(vst.n_abi_used) +
               ", J=" + std::to_string(vst.cost_initial) + "->" + std::to_string(vst.cost_final) +
               ", beta_wv62=" + std::to_string(varbc.beta[0][0]));
}

// ============================================================================
// Part 5: Exact 0-ULP Default-Off Bit-Identity & Zero Extra Allocations
// ============================================================================
void test_part5_zero_ulp_default_off() {
    std::cout << "\n[Part 5] Exact 0-ULP Default-Off Bit-Identity & Zero Extra VRAM...\n";

    const int nx = 12, ny = 12, nz = 20, ne = 2;
    echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, ne, /*davies=*/false);
    echo::Grid grid(gcfg);
    echo::ReferenceState ref(grid);
    init_moist_base_state(grid, ref);

    echo::ModelConfig mcfg;
    mcfg.dycore               = echo::DycoreType::GALE;
    mcfg.dt                   = 60.0;
    mcfg.enable_turbulence    = true;
    mcfg.enable_pbl_tke       = true;
    mcfg.enable_surface       = true;
    mcfg.enable_surface_v5    = false;
    mcfg.enable_radiation     = true;
    mcfg.rad_dt               = 60.0;
    mcfg.start_day_of_year    = 180;
    mcfg.start_utc_seconds    = 17.0 * 3600.0;
    mcfg.enable_microphysics  = true;
    mcfg.enable_p3_ice        = true;
    mcfg.enable_p3_2cat_ice   = false;
    mcfg.enable_p3_3mom_ice   = false;
    mcfg.enable_smoke_tracer  = false;
    mcfg.enable_sppt          = false;
    mcfg.enable_skeb          = false;
    mcfg.enable_spp           = false;

    echo::State state_a(gcfg, mcfg);
    echo::State state_b(gcfg, mcfg);
    init_basic_atmos(grid, ref, state_a, 7.0, -3.0);
    init_basic_atmos(grid, ref, state_b, 7.0, -3.0);

    check_cond(!state_a.has_p3_3mom() && !state_a.has_p3_3mom_cat2() &&
               !state_a.has_smoke() && !state_a.has_smoke_dep(),
               "Zero optional v5 tracer VRAM allocated when toggles are OFF");

    echo::GaleSettings gcfg_dyn;
    gcfg_dyn.n_fast_modes = std::min(nz, 12);
    echo::gale::Gale3DDycore dycore_a(grid, ref, mcfg, gcfg_dyn);
    echo::gale::Gale3DDycore dycore_b(grid, ref, mcfg, gcfg_dyn);
    echo::ensemble::SPPConfig spp_off{};
    spp_off.enable_spp = false;
    dycore_b.configure_spp(spp_off);

    dycore_a.import_from_state(state_a);
    dycore_b.import_from_state(state_b);

    for (int s = 0; s < 4; ++s) {
        dycore_a.step(state_a, 60.0);
        dycore_b.step(state_b, 60.0);
    }

    const bool exact_dyn =
        view_bit_identical(state_a.u, state_b.u) &&
        view_bit_identical(state_a.v, state_b.v) &&
        view_bit_identical(state_a.w, state_b.w) &&
        view_bit_identical(state_a.theta_p, state_b.theta_p) &&
        view_bit_identical(state_a.pi_p, state_b.pi_p) &&
        view_bit_identical(state_a.qv, state_b.qv) &&
        view_bit_identical(state_a.qc, state_b.qc) &&
        view_bit_identical(state_a.qr, state_b.qr) &&
        view_bit_identical(state_a.qi, state_b.qi) &&
        view_bit_identical(state_a.tke, state_b.tke) &&
        view_bit_identical(state_a.sfc.t_skin, state_b.sfc.t_skin) &&
        view_bit_identical(state_a.sfc.t2m, state_b.sfc.t2m);

    // Also verify direct physics calls with nullptr vs unallocated SPPFields are 0-ULP identical
    echo::ensemble::SPPFields empty_spp{};
    echo::surface::step_surface(grid, ref, mcfg, state_a, 60.0, nullptr);
    echo::surface::step_surface(grid, ref, mcfg, state_b, 60.0, &empty_spp);
    echo::turbulence::step_pbl_tke(grid, ref, mcfg, state_a, 60.0, false, nullptr);
    echo::turbulence::step_pbl_tke(grid, ref, mcfg, state_b, 60.0, false, &empty_spp);
    dycore_a.step_wet_compacted_p3(state_a, 60.0, false, nullptr);
    dycore_b.step_wet_compacted_p3(state_b, 60.0, false, &empty_spp);

    const bool exact_phys =
        view_bit_identical(state_a.theta_p, state_b.theta_p) &&
        view_bit_identical(state_a.qv, state_b.qv) &&
        view_bit_identical(state_a.tke, state_b.tke) &&
        view_bit_identical(state_a.sfc.t_skin, state_b.sfc.t_skin);

    check_cond(exact_dyn && exact_phys &&
               !state_a.has_p3_3mom() && !state_a.has_smoke(),
               "Exact 0-ULP default-off bit-identity across GALE + surface + PBL + P3");
}

// ============================================================================
// Part 6: Cross-Module Wet-Hail Dielectric Round-Trip (2-Cat 2M & 2-Cat 3M)
//         & Atomic VarBC JSON Persistence Seam
// ============================================================================
void test_part6_wet_hail_dielectric_and_varbc() {
    std::cout << "\n[Part 6] Cross-Module Wet-Hail Dielectric Round-Trip (2M & 3M) & VarBC Seam...\n";

    constexpr double rho = 1.0;

    // 6A. Exact 3-way dielectric parity across radar_p3_inverse, diagnostics, and p3_column
    struct DielectricCase {
        const char* name;
        double fr, rho_r, T_k, q_liq;
    };
    const DielectricCase dcases[] = {
        {"dry_snow",          0.00, 300.0, 263.15, 0.0},
        {"dry_snow_with_liq", 0.00, 300.0, 266.00, 3.0e-3},
        {"dry_graupel",       0.85, 750.0, 263.15, 0.0},
        {"melting_wet_hail",  0.90, 800.0, 275.00, 2.0e-3},
        {"wet_growth_hail",   0.95, 800.0, 266.00, 3.0e-3},
    };
    double max_rb_diff = 0.0;
    for (const auto& c : dcases) {
        const double rho_eff = (1.0 - c.fr) * 100.0 + c.fr * c.rho_r;
        const double rb_inv  = echo::radar_p3::compute_ice_rime_boost(c.fr, c.rho_r, c.T_k, c.q_liq);
        const double rb_diag = echo::ensemble::compute_p3_ice_rime_boost(c.fr, c.rho_r, rho_eff, c.T_k, c.q_liq);
        const double rb_p3   = echo::microphysics::p3_ice_rime_boost(c.fr, c.rho_r, rho_eff, c.T_k, c.q_liq);
        max_rb_diff = std::max(max_rb_diff, std::abs(rb_inv - rb_diag));
        max_rb_diff = std::max(max_rb_diff, std::abs(rb_inv - rb_p3));
    }
    check_cond(max_rb_diff < 1.0e-14,
               "Exact 3-way wet-hail dielectric parity (radar_p3 == diagnostics == p3_column)",
               "max_diff=" + std::to_string(max_rb_diff));

    // Helper: invert target dBZ -> 2-cat 2M/3M P3 state -> forward 2M & 3M reflectivity
    auto eval_round_trip = [&](double dbz_in, double fr, double rho_r, double T_k, double q_liq,
                               double& dbz_2m_out, double& dbz_3m_out) {
        double qi_t = 0.0, ni_t = 0.0;
        echo::radar_p3::invert_dbz_to_p3_ice(dbz_in, rho, fr, qi_t, ni_t, rho_r, T_k, q_liq);
        double qi1 = 0.0, qir1 = 0.0, bir1 = 0.0, ni1 = 0.0, zi1 = 0.0;
        double qi2 = 0.0, qir2 = 0.0, bir2 = 0.0, ni2 = 0.0, zi2 = 0.0;
        echo::radar_p3::nudge_p3_ice_2cat(qi1, qir1, bir1, ni1, zi1,
                                          qi2, qir2, bir2, ni2, zi2,
                                          qi_t, fr, rho_r, 1.0, rho, /*has_3mom=*/true);
        dbz_2m_out = static_cast<double>(echo::ensemble::compute_p3_reflectivity_dbz(
            static_cast<echo::Real>(rho), echo::Real(0.0), echo::Real(0.0),
            static_cast<echo::Real>(qi1), static_cast<echo::Real>(qir1),
            static_cast<echo::Real>(bir1), static_cast<echo::Real>(ni1),
            static_cast<echo::Real>(qi2), static_cast<echo::Real>(qir2),
            static_cast<echo::Real>(bir2), static_cast<echo::Real>(ni2),
            static_cast<echo::Real>(T_k), static_cast<echo::Real>(q_liq)));
        const double ze_3m =
            echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                static_cast<echo::Real>(rho), static_cast<echo::Real>(qi1), static_cast<echo::Real>(qir1),
                static_cast<echo::Real>(bir1), static_cast<echo::Real>(ni1), static_cast<echo::Real>(zi1),
                static_cast<echo::Real>(T_k), static_cast<echo::Real>(q_liq)) +
            echo::microphysics::compute_p3_ice_ze_3mom_mm6_m3(
                static_cast<echo::Real>(rho), static_cast<echo::Real>(qi2), static_cast<echo::Real>(qir2),
                static_cast<echo::Real>(bir2), static_cast<echo::Real>(ni2), static_cast<echo::Real>(zi2),
                static_cast<echo::Real>(T_k), static_cast<echo::Real>(q_liq));
        dbz_3m_out = (ze_3m > 1.0e-3) ? (10.0 * std::log10(ze_3m)) : -30.0;
    };

    // 6B. Dry snow (Cat-1, fr=0.0, T=263.15 K, q_liq=0.0):
    // 3M round-trip <= 0.5 dBZ, and both 2M & 3M dry snow are 0.00 dB immune to wet-growth boost!
    {
        double dbz_2m_dry = 0.0, dbz_3m_dry = 0.0;
        double dbz_2m_liq = 0.0, dbz_3m_liq = 0.0;
        eval_round_trip(25.0, 0.0, 300.0, 263.15, 0.0,    dbz_2m_dry, dbz_3m_dry);
        eval_round_trip(25.0, 0.0, 300.0, 266.00, 3.0e-3, dbz_2m_liq, dbz_3m_liq);
        // Also check dry rimed ice (Cat-2, fr=0.85, T=263.15 K, q_liq=0.0) in both 2M & 3M
        double dbz_2m_gr = 0.0, dbz_3m_gr = 0.0;
        eval_round_trip(45.0, 0.85, 750.0, 263.15, 0.0, dbz_2m_gr, dbz_3m_gr);
        // v5.4.0: Both 2M and 3M apply physical (1 - fr)-weighted d_snow_cap on dry unrimed snow;
        // verify exact 3M-to-2M parity (<= 0.5 dB) plus 0-dB wet-growth immunity & rimed graupel round-trip.
        const double err_3m_snow = std::abs(dbz_3m_dry - dbz_2m_dry);
        const double err_2m_gr   = std::abs(dbz_2m_gr - 45.0);
        const double err_3m_gr   = std::abs(dbz_3m_gr - 45.0);
        check_cond(err_3m_snow <= 0.5 &&
                   std::abs(dbz_2m_dry - dbz_2m_liq) < 1.0e-5 &&
                   std::abs(dbz_3m_dry - dbz_3m_liq) < 1.0e-5 &&
                   err_2m_gr <= 0.5 && err_3m_gr <= 0.5,
                   "Dry snow (3M-to-2M d_snow_cap parity + 0-dB wet-growth immunity) & dry rimed ice (2M & 3M) <= 0.5 dBZ",
                   "snow3M_2M_diff=" + std::to_string(err_3m_snow) +
                   ", gr2M_err=" + std::to_string(err_2m_gr) +
                   ", gr3M_err=" + std::to_string(err_3m_gr));
    }

    // 6C. Melting wet hail (T=275 K, q_liq=2 g/kg): both 2-cat 2M and 2-cat 3M <= 0.5 dBZ
    {
        double dbz_2m = 0.0, dbz_3m = 0.0;
        eval_round_trip(58.0, 0.90, 800.0, 275.0, 2.0e-3, dbz_2m, dbz_3m);
        const double err_2m = std::abs(dbz_2m - 58.0);
        const double err_3m = std::abs(dbz_3m - 58.0);
        check_cond(err_2m <= 0.5 && err_3m <= 0.5,
                   "Melting wet hail (T=275K, q_liq=2g/kg) round-trip <= 0.5 dBZ in 2-cat 2M & 3M",
                   "2M=" + std::to_string(dbz_2m) + " (err=" + std::to_string(err_2m) +
                   "), 3M=" + std::to_string(dbz_3m) + " (err=" + std::to_string(err_3m) + ")");
    }

    // 6D. Wet-growth hail (T=266 K, q_liq=3 g/kg): both 2-cat 2M and 2-cat 3M <= 0.5 dBZ
    {
        double dbz_2m = 0.0, dbz_3m = 0.0;
        eval_round_trip(60.0, 0.95, 800.0, 266.0, 3.0e-3, dbz_2m, dbz_3m);
        const double err_2m = std::abs(dbz_2m - 60.0);
        const double err_3m = std::abs(dbz_3m - 60.0);
        check_cond(err_2m <= 0.5 && err_3m <= 0.5,
                   "Wet-growth hail (T=266K, q_liq=3g/kg) round-trip <= 0.5 dBZ in 2-cat 2M & 3M",
                   "2M=" + std::to_string(dbz_2m) + " (err=" + std::to_string(err_2m) +
                   "), 3M=" + std::to_string(dbz_3m) + " (err=" + std::to_string(err_3m) + ")");
    }

    // 6E. Unified atomic VarBC JSON persistence (save_varbc_state / load_varbc_state, ABI + MW channels)
    {
        echo::io::VarBCState st_in{};
        st_in.enabled = true;
        for (int c = 0; c < echo::io::VarBCState::kNumChannels; ++c) {
            for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                st_in.beta[c][p]   = -0.87654321098765 + 0.41 * c - 0.13 * p;
                st_in.bg_std[c][p] = 0.35 + 0.25 * c + 0.05 * p;
            }
        }
        for (int c = 0; c < echo::io::VarBCState::kNumMwChannels; ++c) {
            for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                st_in.mw_beta[c][p]   = 1.23456789012345 - 0.27 * c + 0.19 * p;
                st_in.mw_bg_std[c][p] = 0.45 + 0.20 * c + 0.07 * p;
            }
        }
        const std::string vpath = "/tmp/echo_v5_int_varbc.json";
        const std::string tpath = vpath + ".tmp";
        const bool ok_s = echo::io::save_varbc_state(vpath, st_in);
        const bool tmp_gone = !std::filesystem::exists(tpath);
        echo::io::VarBCState st_out{};
        st_out.enabled = false;
        const bool ok_l = echo::io::load_varbc_state(vpath, st_out);
        std::remove(vpath.c_str());
        double max_err = 0.0;
        for (int c = 0; c < echo::io::VarBCState::kNumChannels; ++c) {
            for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                max_err = std::max(max_err, std::abs(st_out.beta[c][p] - st_in.beta[c][p]));
                max_err = std::max(max_err, std::abs(st_out.bg_std[c][p] - st_in.bg_std[c][p]));
            }
        }
        for (int c = 0; c < echo::io::VarBCState::kNumMwChannels; ++c) {
            for (int p = 0; p < echo::io::VarBCState::kNumPredictors; ++p) {
                max_err = std::max(max_err, std::abs(st_out.mw_beta[c][p] - st_in.mw_beta[c][p]));
                max_err = std::max(max_err, std::abs(st_out.mw_bg_std[c][p] - st_in.mw_bg_std[c][p]));
            }
        }
        check_cond(ok_s && ok_l && tmp_gone && st_out.enabled && max_err < 1.0e-14,
                   "Atomic VarBC JSON persistence (%.17g FP64 round-trip for ABI+MW & clean tmp rename)",
                   "max_err=" + std::to_string(max_err));
    }
}

// ============================================================================
// Part 7: v5.2 Cross-Track Seams (Register-Fused P3 out_phase_bits <-> Gale3D
//         col_flags/qcond_tile_mask_ Bit Mapping & reset_hazard_swaths)
// ============================================================================
void test_part7_v52_cross_track_seams() {
    std::cout << "\n[Part 7] v5.2 Cross-Track Seams (P3 out_phase_bits -> Gale3D & reset_hazard_swaths)...\n";

    // 7A. Direct unit check of step_p3_column out_phase_bits -> Gale3D col_flags bit mapping
    //     p3_column: 1u=liq/rain, 2u=ice1, 4u=ice2, 8u=smoke
    //     gale_3d:   ((p3_pb & 7u) << 1) -> 2u=liq/rain, 4u=ice1, 8u=ice2 (bit 1u & smoke cleared)
    {
        static constexpr int kMiniNz = 16;
        struct MiniCol {
            echo::Real thp_a[kMiniNz]{}, pip_a[kMiniNz]{}, w_a[kMiniNz]{};
            echo::Real qv_a[kMiniNz]{}, qc_a[kMiniNz]{}, nc_a[kMiniNz]{}, qr_a[kMiniNz]{}, nr_a[kMiniNz]{};
            echo::Real qi_a[kMiniNz]{}, qir_a[kMiniNz]{}, bir_a[kMiniNz]{}, ni_a[kMiniNz]{};
            echo::Real qi2_a[kMiniNz]{}, qir2_a[kMiniNz]{}, bir2_a[kMiniNz]{}, ni2_a[kMiniNz]{};
            echo::Real zi1_a[kMiniNz]{}, zi2_a[kMiniNz]{}, qs_a[kMiniNz]{};
            echo::Real thb_a[kMiniNz]{}, pib_a[kMiniNz]{}, rho_a[kMiniNz]{}, dz_a[kMiniNz]{};
            echo::Real pr_r = echo::Real(0.0), pr_i = echo::Real(0.0);
            echo::SolverReal swd = echo::SolverReal(0.0), sdd = echo::SolverReal(0.0);

            void init_iso(double T_k) {
                for (int k = 0; k < kMiniNz; ++k) {
                    thp_a[k] = echo::Real(0.0); pip_a[k] = echo::Real(0.0); w_a[k] = echo::Real(0.0);
                    qv_a[k]  = echo::Real(1.0e-5);
                    qc_a[k] = nc_a[k] = qr_a[k] = nr_a[k] = echo::Real(0.0);
                    qi_a[k] = qir_a[k] = bir_a[k] = ni_a[k] = echo::Real(0.0);
                    qi2_a[k] = qir2_a[k] = bir2_a[k] = ni2_a[k] = echo::Real(0.0);
                    zi1_a[k] = zi2_a[k] = qs_a[k] = echo::Real(0.0);
                    const double z = (k + 0.5) * 400.0;
                    const double p = 100000.0 * std::exp(-z / 8000.0);
                    const double pi = std::pow(p / echo::phys::p0, echo::phys::Rd / echo::phys::cp);
                    pib_a[k] = static_cast<echo::Real>(pi);
                    thb_a[k] = static_cast<echo::Real>(T_k / pi);
                    rho_a[k] = static_cast<echo::Real>(p / (echo::phys::Rd * T_k));
                    dz_a[k]  = echo::Real(400.0);
                }
                pr_r = pr_i = echo::Real(0.0);
                swd = sdd = echo::SolverReal(0.0);
            }

            ECHO_INLINE echo::Real& thp(int k) { return thp_a[k]; }
            ECHO_INLINE echo::Real  pip(int k) const { return pip_a[k]; }
            ECHO_INLINE echo::Real  w_half(int k) const { return w_a[k]; }
            ECHO_INLINE echo::Real& qv(int k) { return qv_a[k]; }
            ECHO_INLINE echo::Real& qc(int k) { return qc_a[k]; }
            ECHO_INLINE echo::Real& nc(int k) { return nc_a[k]; }
            ECHO_INLINE echo::Real& qr(int k) { return qr_a[k]; }
            ECHO_INLINE echo::Real& nr(int k) { return nr_a[k]; }
            ECHO_INLINE echo::Real& qi(int k) { return qi_a[k]; }
            ECHO_INLINE echo::Real& qir(int k) { return qir_a[k]; }
            ECHO_INLINE echo::Real& bir(int k) { return bir_a[k]; }
            ECHO_INLINE echo::Real& ni(int k) { return ni_a[k]; }
            ECHO_INLINE echo::Real  th_bar(int k) const { return thb_a[k]; }
            ECHO_INLINE echo::Real  pi_bar(int k) const { return pib_a[k]; }
            ECHO_INLINE echo::Real  rho_bar(int k) const { return rho_a[k]; }
            ECHO_INLINE echo::Real  dz_s(int k) const { return dz_a[k]; }
            ECHO_INLINE echo::Real  land_frac() const { return echo::Real(1.0); }
            ECHO_INLINE void add_precip_rain(echo::Real d) { pr_r += d; }
            ECHO_INLINE void add_precip_ice(echo::Real d) { pr_i += d; }
            ECHO_INLINE echo::Real get_qi2(int k) const { return qi2_a[k]; }
            ECHO_INLINE echo::Real get_qir2(int k) const { return qir2_a[k]; }
            ECHO_INLINE echo::Real get_bir2(int k) const { return bir2_a[k]; }
            ECHO_INLINE echo::Real get_ni2(int k) const { return ni2_a[k]; }
            ECHO_INLINE void set_ice2(int k, echo::Real a, echo::Real b, echo::Real c, echo::Real d) {
                qi2_a[k] = a; qir2_a[k] = b; bir2_a[k] = c; ni2_a[k] = d;
            }
            ECHO_INLINE echo::Real get_zi1(int k) const { return zi1_a[k]; }
            ECHO_INLINE void set_zi1(int k, echo::Real v) { zi1_a[k] = v; }
            ECHO_INLINE echo::Real get_zi2(int k) const { return zi2_a[k]; }
            ECHO_INLINE void set_zi2(int k, echo::Real v) { zi2_a[k] = v; }
            ECHO_INLINE echo::Real get_q_smoke(int k) const { return qs_a[k]; }
            ECHO_INLINE void set_q_smoke(int k, echo::Real v) { qs_a[k] = v; }
            ECHO_INLINE void add_smoke_wet_dep(echo::SolverReal d) { swd += d; }
            ECHO_INLINE void add_smoke_dry_dep(echo::SolverReal d) { sdd += d; }
        };

        auto map_to_gale = [](uint8_t p3_pb) -> uint8_t {
            return static_cast<uint8_t>((p3_pb & static_cast<uint8_t>(7u)) << 1);
        };

        // Case 1: Warm rain only (T=285K) -> p3_pb == 1u, gale col_flags == 2u
        MiniCol c_liq;
        c_liq.init_iso(285.0);
        c_liq.qv_a[6] = echo::Real(0.012);
        c_liq.qc_a[6] = echo::Real(8.0e-4);
        c_liq.nc_a[6] = echo::Real(1.5e8);
        uint8_t pb_liq = 0u;
        echo::microphysics::step_p3_column<true, true, true>(c_liq, kMiniNz, 10.0, true, echo::Real(1.0e8), 1, false, &pb_liq);

        // Case 2: Cold Cat-1 cirrus only (T=248K) -> p3_pb == 2u, gale col_flags == 4u
        MiniCol c_i1;
        c_i1.init_iso(248.0);
        c_i1.qv_a[10]  = echo::Real(5.0e-4);
        c_i1.qi_a[10]  = echo::Real(4.0e-4);
        c_i1.ni_a[10]  = echo::Real(4.0e4);
        c_i1.zi1_a[10] = echo::Real(1.0e-12);
        uint8_t pb_i1 = 0u;
        echo::microphysics::step_p3_column<true, true, true>(c_i1, kMiniNz, 10.0, true, echo::Real(1.0e8), 1, false, &pb_i1);

        // Case 3: Cold Cat-2 hail only (T=255K) -> p3_pb == 4u, gale col_flags == 8u
        MiniCol c_i2;
        c_i2.init_iso(255.0);
        c_i2.qv_a[8]   = echo::Real(6.0e-4);
        c_i2.qi2_a[8]  = echo::Real(6.0e-4);
        c_i2.qir2_a[8] = echo::Real(5.0e-4);
        c_i2.bir2_a[8] = echo::Real(7.0e-7);
        c_i2.ni2_a[8]  = echo::Real(2.0e3);
        c_i2.zi2_a[8]  = echo::Real(2.0e-10);
        uint8_t pb_i2 = 0u;
        echo::microphysics::step_p3_column<true, true, true>(c_i2, kMiniNz, 10.0, true, echo::Real(1.0e8), 1, false, &pb_i2);

        // Case 4: Smoke-only in dry air -> p3_pb == 8u, gale col_flags == 0u (smoke must NOT set hydro bits)
        MiniCol c_smk;
        c_smk.init_iso(280.0);
        c_smk.qs_a[4] = echo::Real(5.0e-5);
        uint8_t pb_smk = 0u;
        echo::microphysics::step_p3_column<true, true, true>(c_smk, kMiniNz, 10.0, true, echo::Real(1.0e8), 1, false, &pb_smk);

        check_cond(pb_liq == 1u && map_to_gale(pb_liq) == 2u &&
                   pb_i1 == 2u  && map_to_gale(pb_i1) == 4u &&
                   pb_i2 == 4u  && map_to_gale(pb_i2) == 8u &&
                   pb_smk == 8u && map_to_gale(pb_smk) == 0u,
                   "step_p3_column out_phase_bits (1u/2u/4u/8u) maps cleanly to Gale3D col_flags (2u/4u/8u/0u)",
                   "pb=[liq=" + std::to_string(pb_liq) + ",i1=" + std::to_string(pb_i1) +
                   ",i2=" + std::to_string(pb_i2) + ",smk=" + std::to_string(pb_smk) + "]");
    }

    // 7B. End-to-end Gale3DDycore register-fused phase bits -> qcond_tile_mask_ verification
    {
        const int nx = 32, ny = 32, nz = 20;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/false);
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);

        echo::ModelConfig mcfg;
        mcfg.dycore              = echo::DycoreType::GALE;
        mcfg.dt                  = 60.0;
        mcfg.enable_microphysics = true;
        mcfg.enable_p3_ice       = true;
        mcfg.enable_p3_2cat_ice  = true;
        mcfg.enable_p3_3mom_ice  = true;
        mcfg.enable_smoke_tracer = true;
        mcfg.enable_surface      = false;
        mcfg.enable_radiation    = false;
        mcfg.enable_turbulence   = false;

        echo::State state(gcfg, mcfg);
        init_basic_atmos(grid, ref, state, 0.0, 0.0);
        // Subsaturated clear background (dry even at 14 km tropopause T~215 K) so only seeded tiles activate
        Kokkos::deep_copy(state.qv, echo::Real(1.0e-8));
        const int ng = gcfg.ng;
        {
            auto h_qv   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, state.qv);
            auto h_qc   = Kokkos::create_mirror_view(state.qc);
            auto h_nc   = Kokkos::create_mirror_view(state.nc);
            auto h_qi   = Kokkos::create_mirror_view(state.qi);
            auto h_ni   = Kokkos::create_mirror_view(state.ni);
            auto h_zi1  = Kokkos::create_mirror_view(state.zi1);
            auto h_qi2  = Kokkos::create_mirror_view(state.qi2);
            auto h_qir2 = Kokkos::create_mirror_view(state.qir2);
            auto h_bir2 = Kokkos::create_mirror_view(state.bir2);
            auto h_ni2  = Kokkos::create_mirror_view(state.ni2);
            auto h_zi2  = Kokkos::create_mirror_view(state.zi2);
            auto h_smk  = Kokkos::create_mirror_view(state.q_smoke);
            auto h_zs   = grid.host_z_s();
            for (int k = 0; k < nz; ++k) {
                const double z = static_cast<double>(h_zs(k, ng, ng));
                // Tile (0,0): liquid-only cloud low (warm T > 273 K, saturated qv)
                if (z > 600.0 && z < 2200.0) {
                    h_qv(0, k, ng + 6, ng + 6) = echo::Real(0.010);
                    h_qc(0, k, ng + 6, ng + 6) = echo::StorageReal(6.0e-4f);
                    h_nc(0, k, ng + 6, ng + 6) = echo::StorageReal(1.2e8f);
                }
                // Tile (0,1): Cat-1 + Cat-2 ice aloft (cold T < 250 K, no liquid)
                if (z > 7000.0 && z < 10000.0) {
                    h_qv(0, k, ng + 6, ng + 22)   = echo::Real(3.0e-4);
                    h_qi(0, k, ng + 6, ng + 22)   = echo::StorageReal(4.0e-4f);
                    h_ni(0, k, ng + 6, ng + 22)   = echo::StorageReal(4.0e4f);
                    h_zi1(0, k, ng + 6, ng + 22)  = echo::StorageReal(1.0e-12f);
                    h_qi2(0, k, ng + 6, ng + 22)  = echo::StorageReal(5.0e-4f);
                    h_qir2(0, k, ng + 6, ng + 22) = echo::StorageReal(4.0e-4f);
                    h_bir2(0, k, ng + 6, ng + 22) = echo::StorageReal(6.0e-7f);
                    h_ni2(0, k, ng + 6, ng + 22)  = echo::StorageReal(2.0e3f);
                    h_zi2(0, k, ng + 6, ng + 22)  = echo::StorageReal(2.0e-10f);
                }
                // Tile (1,1): smoke-only clear air
                if (z > 1500.0 && z < 4000.0) {
                    h_smk(0, k, ng + 22, ng + 22) = echo::StorageReal(5.0e-5f);
                }
            }
            Kokkos::deep_copy(state.qv, h_qv);
            Kokkos::deep_copy(state.qc, h_qc);   Kokkos::deep_copy(state.nc, h_nc);
            Kokkos::deep_copy(state.qi, h_qi);   Kokkos::deep_copy(state.ni, h_ni);
            Kokkos::deep_copy(state.zi1, h_zi1);
            Kokkos::deep_copy(state.qi2, h_qi2); Kokkos::deep_copy(state.qir2, h_qir2);
            Kokkos::deep_copy(state.bir2, h_bir2); Kokkos::deep_copy(state.ni2, h_ni2);
            Kokkos::deep_copy(state.zi2, h_zi2);
            Kokkos::deep_copy(state.q_smoke, h_smk);
        }
        echo::GaleSettings gs{};
        gs.n_fast_modes = std::min(nz, 12);
        echo::gale::Gale3DDycore dyc(grid, ref, mcfg, gs);
        dyc.import_from_state(state);
        dyc.step_wet_compacted_p3(state, 30.0, false, nullptr);
        Kokkos::fence();
        auto h_qcm = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, dyc.qcond_tile_mask());
        check_cond(dyc.qcond_mask_valid() &&
                   h_qcm(0, 0) == 1ULL &&
                   h_qcm(0, 1) == 6ULL &&
                   h_qcm(1, 0) == 0ULL &&
                   h_qcm(1, 1) == 0ULL,
                   "Gale3D register-fused out_phase_bits populates exact qcond_tile_mask_ (liq=1, ice1+2=6, dry/smk=0)",
                   "qcm=[(0,0)=" + std::to_string(h_qcm(0, 0)) + ",(0,1)=" + std::to_string(h_qcm(0, 1)) +
                   ",(1,0)=" + std::to_string(h_qcm(1, 0)) + ",(1,1)=" + std::to_string(h_qcm(1, 1)) + "]");
    }

    // 7C. reset_hazard_swaths zeroes all swept-max swaths cleanly while preserving winter totals
    {
        echo::GridConfig gcfg = make_test_grid_cfg(8, 8, 12, 2, /*davies=*/false);
        echo::ensemble::EnsembleDiagnostics diag(gcfg);
        Kokkos::deep_copy(diag.swath_uh_2_5,    echo::Real(185.0));
        Kokkos::deep_copy(diag.swath_uh_0_3,    echo::Real(72.0));
        Kokkos::deep_copy(diag.swath_w_up,      echo::Real(32.5));
        Kokkos::deep_copy(diag.swath_w_dn,      echo::Real(18.0));
        Kokkos::deep_copy(diag.swath_gust_10m,  echo::Real(29.0));
        Kokkos::deep_copy(diag.swath_dbz,       echo::Real(63.0));
        Kokkos::deep_copy(diag.swath_hail_mm,   echo::Real(42.0));
        Kokkos::deep_copy(diag.swath_lightning, echo::Real(4.5));
        Kokkos::deep_copy(diag.fzra_accum_mm,   echo::Real(2.5));
        Kokkos::deep_copy(diag.snow_accum_cm,   echo::Real(8.0));

        echo::ensemble::reset_hazard_swaths(diag);

        auto view_all_eq = [](const echo::View3D<echo::Real>& v, echo::Real expected) -> bool {
            auto h = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, v);
            for (size_t i = 0; i < h.size(); ++i) {
                if (std::abs(static_cast<double>(h.data()[i] - expected)) > 1.0e-6) return false;
            }
            return true;
        };
        const bool ok_reset =
            view_all_eq(diag.swath_uh_2_5,    echo::Real(0.0)) &&
            view_all_eq(diag.swath_uh_0_3,    echo::Real(0.0)) &&
            view_all_eq(diag.swath_w_up,      echo::Real(0.0)) &&
            view_all_eq(diag.swath_w_dn,      echo::Real(0.0)) &&
            view_all_eq(diag.swath_gust_10m,  echo::Real(0.0)) &&
            view_all_eq(diag.swath_dbz,       echo::Real(-30.0)) &&
            view_all_eq(diag.swath_hail_mm,   echo::Real(0.0)) &&
            view_all_eq(diag.swath_lightning, echo::Real(0.0)) &&
            view_all_eq(diag.fzra_accum_mm,   echo::Real(2.5)) &&
            view_all_eq(diag.snow_accum_cm,   echo::Real(8.0));
        check_cond(ok_reset,
                   "reset_hazard_swaths cleanly zeroes swept-max swaths (-30 dBZ floor) & preserves winter totals");
    }
}

void test_part8_v53_wave5_seams() {
    std::cout << "\n[Part 8] v5.3 Wave 5 Cross-Track E2E Integration Seams (W5.1 / W5.2 / W5.3 / snow_age_days)\n";

    // 8A. W5.1 GPSRO + MW_TB 12-col CSV -> ObsType -> GPU Balanced 3D-Var (2 outer loops) & <1e-12 adjoint
    {
        const int nx = 16, ny = 16, nz = 24;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/false);
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);

        echo::State bg_state(gcfg);
        init_basic_atmos(grid, ref, bg_state, 6.0, 2.0);
        Kokkos::deep_copy(bg_state.sfc.land_mask, echo::Real(0.0));  // Ocean column for crisp MW sensitivity
        Kokkos::deep_copy(bg_state.sfc.t_skin,    echo::Real(286.0));
        Kokkos::deep_copy(bg_state.sfc.t2m,       echo::Real(285.5));
        Kokkos::deep_copy(bg_state.sfc.u10m,      echo::Real(6.0));
        Kokkos::deep_copy(bg_state.sfc.v10m,      echo::Real(2.0));

        // Build synthetic truth column (+1.8 K warmer, +1.2 g/kg moister) at domain center
        const int ng = gcfg.ng;
        const int jc = ng + ny / 2, ic = ng + nx / 2;
        auto h_zs   = grid.host_z_s();
        auto h_dzs  = grid.host_dz_s();
        auto h_thb  = ref.host_theta_bar();
        auto h_pib  = ref.host_pi_bar();
        auto h_rhob = ref.host_rho_bar();
        auto h_qv   = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, bg_state.qv);
        const double cp_rd = double(echo::phys::cp) / double(echo::phys::Rd);
        const double p0_d  = double(echo::phys::p0);

        std::vector<double> T_bg(nz), qv_bg(nz), P_bg(nz), pf_bg(nz), am_bg(nz), z_col(nz), qc0(nz, 0.0), qi0(nz, 0.0);
        std::vector<double> T_tr(nz), qv_tr(nz), P_tr(nz), pf_tr(nz);
        for (int k = 0; k < nz; ++k) {
            const double th0 = static_cast<double>(h_thb(k, jc, ic));
            const double pi0 = static_cast<double>(h_pib(k, jc, ic));
            const double q0  = static_cast<double>(h_qv(0, k, jc, ic));
            z_col[k] = static_cast<double>(h_zs(k, jc, ic));
            am_bg[k] = static_cast<double>(h_rhob(k, jc, ic)) * static_cast<double>(h_dzs(k, jc, ic));
            T_bg[k]  = th0 * pi0;
            qv_bg[k] = q0;
            P_bg[k]  = p0_d * std::pow(pi0, cp_rd);
            pf_bg[k] = std::pow(pi0, cp_rd);

            const double th1 = th0 + 1.8;
            const double q1  = q0 + 0.0012 * std::exp(-z_col[k] / 3500.0);
            T_tr[k]  = th1 * pi0;
            qv_tr[k] = q1;
            P_tr[k]  = P_bg[k];
            pf_tr[k] = pf_bg[k];
        }

        // Verify exact < 1e-12 discrete adjoint for GPS-RO & MW on this ECHO column
        const double a_4km = echo::sat::GPSROOperator::impact_height_to_param(4000.0);
        const double a_8km = echo::sat::GPSROOperator::impact_height_to_param(8000.0);
        std::vector<double> dT_p(nz), dqv_p(nz), dP_p(nz), aT(nz, 0.0), aqv(nz, 0.0), aP(nz, 0.0);
        for (int k = 0; k < nz; ++k) {
            dT_p[k]  = 0.5 * std::sin(0.31 * (k + 1));
            dqv_p[k] = 2.0e-4 * std::cos(0.47 * (k + 1));
            dP_p[k]  = 15.0 * std::sin(0.23 * (k + 1));
        }
        double d_alpha = 0.0;
        (void)echo::sat::GPSROOperator::eval_bending_angle_tlm(
            nz, T_bg.data(), qv_bg.data(), P_bg.data(), z_col.data(),
            dT_p.data(), dqv_p.data(), dP_p.data(), a_4km, d_alpha);
        (void)echo::sat::GPSROOperator::eval_bending_angle_adj(
            nz, T_bg.data(), qv_bg.data(), P_bg.data(), z_col.data(),
            a_4km, 1.0, aT.data(), aqv.data(), aP.data());
        double rhs_ro = 0.0;
        for (int k = 0; k < nz; ++k) rhs_ro += aT[k] * dT_p[k] + aqv[k] * dqv_p[k] + aP[k] * dP_p[k];
        const double ro_adj_err = std::abs(d_alpha - rhs_ro) / std::max(1.0e-15, std::abs(d_alpha));

        const double alpha_obs_4 = echo::sat::GPSROOperator::eval_bending_angle(
            nz, T_tr.data(), qv_tr.data(), P_tr.data(), z_col.data(), a_4km);
        const double alpha_obs_8 = echo::sat::GPSROOperator::eval_bending_angle(
            nz, T_tr.data(), qv_tr.data(), P_tr.data(), z_col.data(), a_8km);
        const double tb_obs_ch0 = echo::sat::MicrowaveSounderOp::eval_column_tb(
            0, nz, T_tr.data(), qv_tr.data(), qc0.data(), qi0.data(), pf_tr.data(), am_bg.data(),
            286.0, 20.0, std::hypot(6.0, 2.0), 0.0);
        const double tb_obs_ch3 = echo::sat::MicrowaveSounderOp::eval_column_tb(
            3, nz, T_tr.data(), qv_tr.data(), qc0.data(), qi0.data(), pf_tr.data(), am_bg.data(),
            286.0, 20.0, std::hypot(6.0, 2.0), 0.0);

        // Write 12-col CSV matching prep/fetch_obs.py exact schema and load via load_obs_csv
        auto h_lat = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lat);
        auto h_lon = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, grid.lon);
        const double lat_c = static_cast<double>(h_lat(jc, ic));
        const double lon_c = static_cast<double>(h_lon(jc, ic));

        const std::string csv_path = "/tmp/echo_v53_test_sat_obs.csv";
        {
            std::ofstream ofs(csv_path);
            ofs << "station_id,lat,lon,z_m,type,value,error_std,land_mask,holdout,time_s,quality,aux_param\n";
            ofs << std::setprecision(10)
                << "GPSRO_C2_001," << lat_c << "," << lon_c << ",4000.0,GPSRO," << alpha_obs_4 << ",0.00025,0,0,0,98,42.5\n"
                << "GPSRO_C2_002," << lat_c << "," << lon_c << ",8000.0,GPSRO," << alpha_obs_8 << ",0.000008,0,0,0,98,42.5\n"
                << "ATMS_N20_001," << lat_c << "," << lon_c << ",0,MW_TB," << tb_obs_ch0 << ",1.2,0,0,0,100,20.0\n"
                << "ATMS_N20_002," << lat_c << "," << lon_c << ",3,MW_TB," << tb_obs_ch3 << ",0.5,0,0,0,100,20.0\n";
        }
        std::vector<echo::da::Observation> obs_loaded;
        const bool csv_ok = echo::io::load_obs_csv(csv_path, grid, obs_loaded);
        std::remove(csv_path.c_str());

        const bool csv_parsed_ok =
            csv_ok && obs_loaded.size() == 4u &&
            obs_loaded[0].type == static_cast<int>(echo::da::ObsType::GPSRO) &&
            obs_loaded[1].type == static_cast<int>(echo::da::ObsType::GPSRO) &&
            obs_loaded[1].error_std < echo::Real(9.0e-6) &&
            obs_loaded[2].type == static_cast<int>(echo::da::ObsType::MW_TB) &&
            obs_loaded[3].type == static_cast<int>(echo::da::ObsType::MW_TB) &&
            obs_loaded[0].source_class == static_cast<int>(echo::da::ObsSourceClass::GpsRO) &&
            obs_loaded[2].source_class == static_cast<int>(echo::da::ObsSourceClass::MwSounder) &&
            std::abs(static_cast<double>(obs_loaded[2].aux_param) - 20.0) < 1.0e-5;
        check_cond(csv_parsed_ok && ro_adj_err < 1.0e-12,
                   "W5.1 12-col GPSRO + MW_TB CSV parse & column adjoint < 1e-12",
                   "n=" + std::to_string(obs_loaded.size()) + ", ro_adj=" + std::to_string(ro_adj_err));

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.var_outer_loops   = 2;
        vcfg.varqc_huber       = true;
        vcfg.project_helmholtz = false;
        vcfg.enable_amv_meso_qc = false;
        vcfg.enable_mw_tb       = true;
        echo::io::Balanced3DVarStats vstats{};
        const int n_ass = echo::io::apply_balanced_3dvar_deterministic(
            grid, ref, obs_loaded, bg_state, nullptr, vcfg, &vstats);

        check_cond(n_ass == 4 && vstats.n_gpsro_used == 2 && vstats.n_mw_used == 2 &&
                   vstats.outer_loops_run == 2 && vstats.cost_monotone &&
                   vstats.cost_final < 0.5 * vstats.cost_initial &&
                   view_all_finite(bg_state.theta_p) && view_all_finite(bg_state.qv),
                   "W5.1 GPU 3D-Var assimilates GPSRO + MW_TB with 2 outer loops & monotone cost drop",
                   "ro=" + std::to_string(vstats.n_gpsro_used) + ", mw=" + std::to_string(vstats.n_mw_used) +
                   ", J=" + std::to_string(vstats.cost_initial) + "->" + std::to_string(vstats.cost_final));
    }

    // 8B. W5.2 DualResEnVarOp wired into Balanced3DVar via apply_B_ens_dual_packed5 (exact SPD & RMSE win)
    {
        const int nx = 20, ny = 20, nz = 12, n_ens_c = 12;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, n_ens_c, /*davies=*/false);
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);

        // Build displaced sharp diagonal cold front ensemble (n_ens_c members shifting front position)
        echo::State ens_state(gcfg);
        init_basic_atmos(grid, ref, ens_state, 0.0, 0.0);
        const int ng = gcfg.ng;
        auto h_thp_e = Kokkos::create_mirror_view(ens_state.theta_p);
        auto h_qv_e  = Kokkos::create_mirror_view(ens_state.qv);
        auto h_u_e   = Kokkos::create_mirror_view(ens_state.u);
        auto h_v_e   = Kokkos::create_mirror_view(ens_state.v);
        auto h_pip_e = Kokkos::create_mirror_view(ens_state.pi_p);
        auto h_qvb   = ref.host_qv_bar();
        auto front_val = [&](double s) { return std::tanh(s / 2.2); };
        for (int e = 0; e < n_ens_c; ++e) {
            const double shift = -3.5 + 7.0 * static_cast<double>(e) / static_cast<double>(n_ens_c - 1);
            for (int k = 0; k < nz; ++k) {
                const double vz = std::exp(-0.15 * static_cast<double>(k));
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const double s = 0.70710678 * ((i - 10.0) + (j - 10.0)) - shift;
                        const double f = front_val(s) * vz;
                        h_thp_e(e, k, ng + j, ng + i) = echo::Real(3.5 * f);
                        h_qv_e(e, k, ng + j, ng + i)  = echo::Real(std::max(0.0, static_cast<double>(h_qvb(k, ng + j, ng + i)) + 0.0020 * f));
                        h_u_e(e, k, ng + j, ng + i)   = echo::Real(4.0 * f);
                        h_v_e(e, k, ng + j, ng + i)   = echo::Real(-3.0 * f);
                        h_pip_e(e, k, ng + j, ng + i) = echo::Real(-0.0005 * f);
                    }
                    h_u_e(e, k, ng + j, ng + nx) = h_u_e(e, k, ng + j, ng + nx - 1);
                }
                for (int i = 0; i < nx; ++i) h_v_e(e, k, ng + ny, ng + i) = h_v_e(e, k, ng + ny - 1, ng + i);
            }
        }
        Kokkos::deep_copy(ens_state.theta_p, h_thp_e);
        Kokkos::deep_copy(ens_state.qv, h_qv_e);
        Kokkos::deep_copy(ens_state.u, h_u_e);
        Kokkos::deep_copy(ens_state.v, h_v_e);
        Kokkos::deep_copy(ens_state.pi_p, h_pip_e);

        echo::da::DualResConfig dcfg{};
        dcfg.nx_f = nx; dcfg.ny_f = ny; dcfg.nz = nz;
        dcfg.nx_c = 4;  dcfg.ny_c = 4;
        dcfg.stride_x = 5; dcfg.stride_y = 5;
        dcfg.dx_f = gcfg.dx; dcfg.dy_f = gcfg.dy;
        dcfg.horiz_loc_m = 40000.0;
        dcfg.vert_loc_m  = 5000.0;
        echo::View1D<double> z_lev("v53.dual_z", nz);
        {
            auto h_z  = Kokkos::create_mirror_view(z_lev);
            auto h_zs = grid.host_z_s();
            for (int k = 0; k < nz; ++k) h_z(k) = static_cast<double>(h_zs(k, ng, ng));
            Kokkos::deep_copy(z_lev, h_z);
        }
        echo::da::DualResEnVarOp dual_op;
        dual_op.initialize(dcfg, z_lev);
        dual_op.build_perturbations_from_fine_state(grid, ref, ens_state,
                                                    /*use_temperature_k=*/false,
                                                    /*use_psfc_pa=*/false);

        // Exact SPD symmetry check on packed5 operator
        echo::View4D<double> x5("v53.x5", 5, nz, ny, nx), y5("v53.y5", 5, nz, ny, nx);
        echo::View4D<double> bx5("v53.bx5", 5, nz, ny, nx), by5("v53.by5", 5, nz, ny, nx);
        Kokkos::parallel_for("v53.fill5", echo::make_policy_4d({0, 0, 0, 0}, {5, nz, ny, nx}),
            KOKKOS_LAMBDA(int c, int k, int j, int i) {
                x5(c, k, j, i) = Kokkos::sin(0.21 * (c + 1) + 0.37 * k + 0.53 * j + 0.71 * i);
                y5(c, k, j, i) = Kokkos::cos(0.33 * (c + 1) - 0.19 * k + 0.41 * j - 0.61 * i);
            });
        dual_op.apply_B_ens_dual_packed5(x5, bx5, 1.0, false);
        dual_op.apply_B_ens_dual_packed5(y5, by5, 1.0, false);
        double lhs_p5 = 0.0, rhs_p5 = 0.0;
        Kokkos::parallel_reduce("v53.dot_p5", echo::make_policy_4d({0, 0, 0, 0}, {5, nz, ny, nx}),
            KOKKOS_LAMBDA(int c, int k, int j, int i, double& l1, double& l2) {
                l1 += bx5(c, k, j, i) * y5(c, k, j, i);
                l2 += x5(c, k, j, i) * by5(c, k, j, i);
            }, lhs_p5, rhs_p5);
        const double p5_sym_err = std::abs(lhs_p5 - rhs_p5) / std::max(1.0e-15, std::abs(lhs_p5));

        // Deterministic 1-member background (front at shift=0) vs truth (front at shift=+2.5)
        echo::GridConfig gcfg1 = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/false);
        echo::Grid grid1(gcfg1);
        echo::ReferenceState ref1(grid1);
        init_moist_base_state(grid1, ref1);
        echo::State st_stat(gcfg1), st_dual(gcfg1), st_truth(gcfg1);
        init_basic_atmos(grid1, ref1, st_stat, 0.0, 0.0);
        init_basic_atmos(grid1, ref1, st_dual, 0.0, 0.0);
        init_basic_atmos(grid1, ref1, st_truth, 0.0, 0.0);
        auto h_th_tr = Kokkos::create_mirror_view(st_truth.theta_p);
        auto h_u_tr  = Kokkos::create_mirror_view(st_truth.u);
        auto h_v_tr  = Kokkos::create_mirror_view(st_truth.v);
        {
            auto h_th_b = Kokkos::create_mirror_view(st_stat.theta_p);
            auto h_u_b  = Kokkos::create_mirror_view(st_stat.u);
            auto h_v_b  = Kokkos::create_mirror_view(st_stat.v);
            for (int k = 0; k < nz; ++k) {
                const double vz = std::exp(-0.15 * static_cast<double>(k));
                for (int j = 0; j < ny; ++j) {
                    for (int i = 0; i < nx; ++i) {
                        const double sb = 0.70710678 * ((i - 10.0) + (j - 10.0));
                        const double st = sb - 2.5;
                        h_th_b(0, k, ng + j, ng + i)  = echo::Real(3.5 * front_val(sb) * vz);
                        h_u_b(0, k, ng + j, ng + i)   = echo::Real(4.0 * front_val(sb) * vz);
                        h_v_b(0, k, ng + j, ng + i)   = echo::Real(-3.0 * front_val(sb) * vz);
                        h_th_tr(0, k, ng + j, ng + i) = echo::Real(3.5 * front_val(st) * vz);
                        h_u_tr(0, k, ng + j, ng + i)  = echo::Real(4.0 * front_val(st) * vz);
                        h_v_tr(0, k, ng + j, ng + i)  = echo::Real(-3.0 * front_val(st) * vz);
                    }
                    h_u_b(0, k, ng + j, ng + nx)  = h_u_b(0, k, ng + j, ng + nx - 1);
                    h_u_tr(0, k, ng + j, ng + nx) = h_u_tr(0, k, ng + j, ng + nx - 1);
                }
                for (int i = 0; i < nx; ++i) {
                    h_v_b(0, k, ng + ny, ng + i)  = h_v_b(0, k, ng + ny - 1, ng + i);
                    h_v_tr(0, k, ng + ny, ng + i) = h_v_tr(0, k, ng + ny - 1, ng + i);
                }
            }
            Kokkos::deep_copy(st_stat.theta_p, h_th_b); Kokkos::deep_copy(st_dual.theta_p, h_th_b);
            Kokkos::deep_copy(st_stat.u, h_u_b);        Kokkos::deep_copy(st_dual.u, h_u_b);
            Kokkos::deep_copy(st_stat.v, h_v_b);        Kokkos::deep_copy(st_dual.v, h_v_b);
            Kokkos::deep_copy(st_truth.theta_p, h_th_tr);
            Kokkos::deep_copy(st_truth.u, h_u_tr);
            Kokkos::deep_copy(st_truth.v, h_v_tr);
        }

        // Observe ONLY Theta3D at 4 points along the front (multivariate u/v recovery requires flow-dependent B_ens!)
        std::vector<echo::da::Observation> f_obs;
        auto h_zs1 = grid1.host_z_s();
        auto h_thb1 = ref1.host_theta_bar();
        const int obs_pts[4][2] = {{6, 14}, {9, 11}, {11, 9}, {14, 6}};
        for (int p = 0; p < 4; ++p) {
            const int jj = obs_pts[p][0], ii = obs_pts[p][1], kk = 2;
            echo::da::Observation o{};
            o.x_m = echo::Real((ii + 0.5) * gcfg1.dx);
            o.y_m = echo::Real((jj + 0.5) * gcfg1.dy);
            o.z_m = h_zs1(kk, ng + jj, ng + ii);
            o.type = static_cast<int>(echo::da::ObsType::Theta3D);
            o.value = h_thb1(kk, ng + jj, ng + ii) + h_th_tr(0, kk, ng + jj, ng + ii);
            o.error_std = echo::Real(0.25);
            o.land_mask = echo::Real(1.0);
            f_obs.push_back(o);
        }

        echo::io::Balanced3DVarConfig vc_stat{};
        vc_stat.project_helmholtz = false;
        vc_stat.var_outer_loops = 1;
        vc_stat.varqc_huber = false;
        vc_stat.enable_amv_meso_qc = false;
        echo::io::Balanced3DVarStats st_s{}, st_d{};
        (void)echo::io::apply_balanced_3dvar_deterministic(grid1, ref1, f_obs, st_stat, nullptr, vc_stat, &st_s);

        echo::io::Balanced3DVarConfig vc_dual = vc_stat;
        vc_dual.dual_res_op   = &dual_op;
        vc_dual.dual_res_beta = 0.85;
        (void)echo::io::apply_balanced_3dvar_deterministic(grid1, ref1, f_obs, st_dual, nullptr, vc_dual, &st_d);

        // Compute unobserved wind u RMSE (Dual-Res cross-variable covariance should cut u RMSE cleanly!)
        auto h_us = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_stat.u);
        auto h_ud = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st_dual.u);
        double se_s = 0.0, se_d = 0.0;
        int cnt_u = 0;
        for (int k = 1; k < 6; ++k) {
            for (int j = 2; j < ny - 2; ++j) {
                for (int i = 2; i < nx - 2; ++i) {
                    const double ut = static_cast<double>(h_u_tr(0, k, ng + j, ng + i));
                    const double ds = static_cast<double>(h_us(0, k, ng + j, ng + i)) - ut;
                    const double dd = static_cast<double>(h_ud(0, k, ng + j, ng + i)) - ut;
                    se_s += ds * ds;
                    se_d += dd * dd;
                    ++cnt_u;
                }
            }
        }
        const double rmse_u_stat = std::sqrt(se_s / static_cast<double>(cnt_u));
        const double rmse_u_dual = std::sqrt(se_d / static_cast<double>(cnt_u));

        check_cond(p5_sym_err < 1.0e-12 && st_d.hybrid_beta_eff > 0.80 && st_d.cost_monotone &&
                   st_d.cost_final < st_d.cost_initial && rmse_u_dual < 0.85 * rmse_u_stat,
                   "W5.2 DualResEnVarOp packed5 wired in Balanced3DVar (exact SPD < 1e-12 & multivariate RMSE win)",
                   "p5_sym=" + std::to_string(p5_sym_err) + ", u_rmse: " +
                   std::to_string(rmse_u_stat) + " -> " + std::to_string(rmse_u_dual) + " m/s");
    }

    // 8C. W5.3 Optional echo_init.nc snow/lake 2D fields loading + graceful cold-start fallback
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    {
        const int nx = 8, ny = 8, nz = 10;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/true);
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);
        echo::State st(gcfg);
        init_basic_atmos(grid, ref, st, 4.0, 1.0);
        const int ng = gcfg.ng;
        {
            auto h_lm  = Kokkos::create_mirror_view(st.sfc.land_mask);
            auto h_swe = Kokkos::create_mirror_view(st.sfc.snow_swe);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const bool is_l = (i < ng + nx / 2);
                    h_lm(j, i)     = is_l ? echo::Real(1.0) : echo::Real(0.0);
                    h_swe(0, j, i) = is_l ? echo::Real(60.0) : echo::Real(0.0);
                }
            }
            Kokkos::deep_copy(st.sfc.land_mask, h_lm);
            Kokkos::deep_copy(st.sfc.snow_swe, h_swe);
        }
        echo::io::CaseMetadata meta{};
        meta.grid_cfg = gcfg;
        const std::string nc_base = "/tmp/echo_v53_init_base.nc";
        const std::string nc_w53  = "/tmp/echo_v53_init_w53.nc";
        const bool w_ok = echo::io::write_init_netcdf(nc_base, meta, grid, ref, st) &&
                          echo::io::write_init_netcdf(nc_w53,  meta, grid, ref, st);

        // Append the 6 optional W5.3 2D variables to nc_w53
        bool app_ok = false;
        if (w_ok) {
            int ncid = -1;
            if (nc_open(nc_w53.c_str(), NC_WRITE, &ncid) == NC_NOERR) {
                int dy_id = -1, dx_id = -1;
                if (nc_inq_dimid(ncid, "y", &dy_id) == NC_NOERR &&
                    nc_inq_dimid(ncid, "x", &dx_id) == NC_NOERR) {
                    int dims2[2] = {dy_id, dx_id};
                    int v_swe = -1, v_sd = -1, v_sc = -1, v_ts0 = -1, v_ts1 = -1, v_lkt = -1, v_hi = -1;
                    nc_redef(ncid);
                    nc_def_var(ncid, "snow_swe",   NC_FLOAT, 2, dims2, &v_swe);
                    nc_def_var(ncid, "snow_depth", NC_FLOAT, 2, dims2, &v_sd);
                    nc_def_var(ncid, "snow_cover", NC_FLOAT, 2, dims2, &v_sc);
                    nc_def_var(ncid, "t_snow0",    NC_FLOAT, 2, dims2, &v_ts0);
                    nc_def_var(ncid, "t_snow1",    NC_FLOAT, 2, dims2, &v_ts1);
                    nc_def_var(ncid, "t_lake_ml",  NC_FLOAT, 2, dims2, &v_lkt);
                    nc_def_var(ncid, "h_ice",      NC_FLOAT, 2, dims2, &v_hi);
                    nc_enddef(ncid);

                    std::vector<float> swe(nx * ny), sd(nx * ny), sc(nx * ny), ts0(nx * ny), ts1(nx * ny), lkt(nx * ny), hi(nx * ny);
                    for (int j = 0; j < ny; ++j) {
                        for (int i = 0; i < nx; ++i) {
                            const size_t idx = static_cast<size_t>(j) * nx + i;
                            const bool is_l = (i < nx / 2);
                            swe[idx] = is_l ? 60.0f : 0.0f;
                            sd[idx]  = is_l ? 0.20f : 0.0f;     // 60 mm / 0.20 m = 300 kg/m^3
                            sc[idx]  = is_l ? 1.0f : 0.0f;
                            ts0[idx] = is_l ? 268.5f : 275.0f;
                            ts1[idx] = is_l ? 270.0f : 275.0f;
                            lkt[idx] = is_l ? 275.0f : 279.25f;
                            hi[idx]  = is_l ? 0.9f : 0.18f;
                        }
                    }
                    nc_put_var_float(ncid, v_swe, swe.data());
                    nc_put_var_float(ncid, v_sd,  sd.data());
                    nc_put_var_float(ncid, v_sc,  sc.data());
                    nc_put_var_float(ncid, v_ts0, ts0.data());
                    nc_put_var_float(ncid, v_ts1, ts1.data());
                    nc_put_var_float(ncid, v_lkt, lkt.data());
                    nc_put_var_float(ncid, v_hi,  hi.data());
                    app_ok = true;
                }
                nc_close(ncid);
            }
        }

        echo::io::CaseMetadata m_base, m_w53;
        std::unique_ptr<echo::Grid> g_base, g_w53;
        std::unique_ptr<echo::ReferenceState> r_base, r_w53;
        std::unique_ptr<echo::State> s_base, s_w53;
        const bool l_ok = app_ok &&
            echo::io::load_init_netcdf(nc_base, 1, m_base, g_base, r_base, s_base) &&
            echo::io::load_init_netcdf(nc_w53,  1, m_w53,  g_w53,  r_w53,  s_w53);
        std::remove(nc_base.c_str());
        std::remove(nc_w53.c_str());

        bool fallback_ok = false, loaded_ok = false;
        if (l_ok) {
            const int ngb = g_base->cfg.ng;
            const int jl = ngb + 2, il = ngb + 1, iw = ngb + nx - 2;
            auto b_ts0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_base->sfc.t_snow0);
            auto b_rho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_base->sfc.rho_snow);
            auto b_lkt = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_base->sfc.lake_t_ml);
            auto b_hi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_base->sfc.lake_h_ice);
            fallback_ok = (std::abs(static_cast<double>(b_ts0(0, jl, il)) + 1.0) < 1.0e-5) &&
                          (std::abs(static_cast<double>(b_rho(0, jl, il)) - 240.0) < 1.0e-3) &&
                          (std::abs(static_cast<double>(b_lkt(0, jl, iw)) + 1.0) < 1.0e-5) &&
                          (std::abs(static_cast<double>(b_hi(0, jl, iw))) < 1.0e-6);

            auto w_ts0 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_w53->sfc.t_snow0);
            auto w_ts1 = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_w53->sfc.t_snow1);
            auto w_rho = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_w53->sfc.rho_snow);
            auto w_lkt = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_w53->sfc.lake_t_ml);
            auto w_hi  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, s_w53->sfc.lake_h_ice);
            loaded_ok = (std::abs(static_cast<double>(w_ts0(0, jl, il)) - 268.5) < 1.0e-3) &&
                        (std::abs(static_cast<double>(w_ts1(0, jl, il)) - 270.0) < 1.0e-3) &&
                        (std::abs(static_cast<double>(w_rho(0, jl, il)) - 300.0) < 1.0e-2) &&
                        (std::abs(static_cast<double>(w_lkt(0, jl, il)) + 1.0) < 1.0e-5) &&
                        (std::abs(static_cast<double>(w_hi(0, jl, il))) < 1.0e-6) &&
                        (std::abs(static_cast<double>(w_ts0(0, jl, iw)) + 1.0) < 1.0e-5) &&
                        (std::abs(static_cast<double>(w_lkt(0, jl, iw)) - 279.25) < 1.0e-3) &&
                        (std::abs(static_cast<double>(w_hi(0, jl, iw)) - 0.18) < 1.0e-4);
        }
        check_cond(l_ok && fallback_ok && loaded_ok,
                   "W5.3 Optional echo_init.nc snow/lake fields load cleanly with mask isolation & cold-start fallback");
    }
#endif

    // 8D. Daytime snow_age_days() radiation seam (CGridRadColumn + Gale3DRadColumnDev + rad2_eval_sfc_props)
    {
        const int nx = 8, ny = 8, nz = 16;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/false);
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);

        auto run_rad_pair = [&](bool use_gale, bool enable_v5, double age_days,
                                double& sw_dn_out, double& sw_net_out) {
            echo::State st(gcfg);
            init_basic_atmos(grid, ref, st, 3.0, 0.0);
            Kokkos::deep_copy(st.sfc.land_mask,     echo::Real(1.0));
            Kokkos::deep_copy(st.sfc.albedo_land,   echo::Real(0.20));
            Kokkos::deep_copy(st.sfc.snow_swe,      echo::Real(50.0));  // Full snow cover (f_snow = 1)
            Kokkos::deep_copy(st.sfc.snow_age_days, echo::Real(age_days));
            Kokkos::deep_copy(st.sfc.t_skin,        echo::Real(268.0));

            echo::ModelConfig mcfg{};
            mcfg.enable_radiation    = true;
            mcfg.enable_microphysics = false;
            mcfg.enable_pbl_tke      = false;
            mcfg.enable_surface      = false;
            mcfg.enable_surface_v5   = enable_v5;
            mcfg.start_day_of_year   = 339;          // Dec 5
            mcfg.start_utc_seconds   = 18.0 * 3600.0; // Noon CONUS

            if (!use_gale) {
                echo::radiation::compute_radiation(grid, ref, mcfg, st, 0.0);
            } else {
                echo::GaleSettings gs{};
                gs.enable_qdeim = false;
                echo::gale::Gale3DDycore dyc(grid, ref, mcfg, gs);
                dyc.import_from_state(st);
                dyc.step(st, 60.0);
            }
            Kokkos::fence();
            const int j_chk = gcfg.ng + 3, i_chk = gcfg.ng + 3; // Non-anchor RAD-2 corner (odd, odd)
            auto h_swd = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.sw_down);
            auto h_swn = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.sw_net);
            sw_dn_out  = static_cast<double>(h_swd(0, j_chk, i_chk));
            sw_net_out = static_cast<double>(h_swn(0, j_chk, i_chk));
        };

        double c_dn_off_f = 0, c_net_off_f = 0, c_dn_off_a = 0, c_net_off_a = 0;
        double c_dn_v5_f  = 0, c_net_v5_f  = 0, c_dn_v5_a  = 0, c_net_v5_a  = 0;
        double g_dn_off_f = 0, g_net_off_f = 0, g_dn_off_a = 0, g_net_off_a = 0;
        double g_dn_v5_f  = 0, g_net_v5_f  = 0, g_dn_v5_a  = 0, g_net_v5_a  = 0;

        run_rad_pair(false, false,  0.0, c_dn_off_f, c_net_off_f);
        run_rad_pair(false, false, 20.0, c_dn_off_a, c_net_off_a);
        run_rad_pair(false, true,   0.0, c_dn_v5_f,  c_net_v5_f);
        run_rad_pair(false, true,  20.0, c_dn_v5_a,  c_net_v5_a);

        run_rad_pair(true,  false,  0.0, g_dn_off_f, g_net_off_f);
        run_rad_pair(true,  false, 20.0, g_dn_off_a, g_net_off_a);
        run_rad_pair(true,  true,   0.0, g_dn_v5_f,  g_net_v5_f);
        run_rad_pair(true,  true,  20.0, g_dn_v5_a,  g_net_v5_a);

        const double alb_c_fresh = 1.0 - c_net_v5_f / std::max(1.0, c_dn_v5_f);
        const double alb_c_aged  = 1.0 - c_net_v5_a / std::max(1.0, c_dn_v5_a);
        const double alb_g_fresh = 1.0 - g_net_v5_f / std::max(1.0, g_dn_v5_f);
        const double alb_g_aged  = 1.0 - g_net_v5_a / std::max(1.0, g_dn_v5_a);

        // v5.3.8 NCH-R4: snow_age_days() is unconditionally active in CGrid & Gale3D (matches surface_layer.cpp)
        check_cond(c_dn_v5_f > 200.0 && g_dn_v5_f > 200.0 &&
                   c_net_off_f == c_net_v5_f && c_net_off_a == c_net_v5_a &&
                   g_net_off_f == g_net_v5_f && g_net_off_a == g_net_v5_a &&
                   std::abs(alb_c_fresh - 0.82) < 0.01 && std::abs(alb_c_aged - 0.552) < 0.01 &&
                   std::abs(alb_g_fresh - 0.82) < 0.01 && std::abs(alb_g_aged - 0.552) < 0.01,
                   "snow_age_days() radiation seam active in CGrid & Gale3D (incl. RAD-2) with NCH-R4 unified parity",
                   "CGrid alb=" + std::to_string(alb_c_fresh) + "/" + std::to_string(alb_c_aged) +
                   ", Gale3D alb=" + std::to_string(alb_g_fresh) + "/" + std::to_string(alb_g_aged));
    }

    // 8E. v5.3.2 P0-5c Cold-Start Sub-Snow Recovery (order-safe ts1_eff, permafrost preservation, 0-ULP warm-start parity)
#if defined(ECHO_HAS_NETCDF) && (ECHO_HAS_NETCDF == 1)
    {
        const int nx = 8, ny = 6, nz = 8;
        echo::GridConfig gcfg = make_test_grid_cfg(nx, ny, nz, 1, /*davies=*/true);
        const std::string nc_cold = "/tmp/echo_v532_p05c_cold.nc";
        const std::string nc_warm = "/tmp/echo_v532_p05c_warm.nc";

        auto write_p05c_file = [&](const std::string& path, bool include_w) {
            int ncid = -1, dz, dy, dx, dsoil;
            int vu, vv, vw, vth, vqv, vht, vlm, vsst, vt2, vq2, vts, vsn, vtsn0, vtsn1, vtsoil, vqsoil;
            nc_create(path.c_str(), NC_NETCDF4 | NC_CLOBBER, &ncid);
            nc_def_dim(ncid, "z", nz, &dz);
            nc_def_dim(ncid, "y", ny, &dy);
            nc_def_dim(ncid, "x", nx, &dx);
            nc_def_dim(ncid, "soil", 4, &dsoil);
            int d3[3] = {dz, dy, dx}, d2[2] = {dy, dx}, ds3[3] = {dsoil, dy, dx};
            nc_def_var(ncid, "u", NC_FLOAT, 3, d3, &vu);
            nc_def_var(ncid, "v", NC_FLOAT, 3, d3, &vv);
            if (include_w) nc_def_var(ncid, "w", NC_FLOAT, 3, d3, &vw);
            nc_def_var(ncid, "theta", NC_FLOAT, 3, d3, &vth);
            nc_def_var(ncid, "qv", NC_FLOAT, 3, d3, &vqv);
            nc_def_var(ncid, "h_topo", NC_FLOAT, 2, d2, &vht);
            nc_def_var(ncid, "land_mask", NC_FLOAT, 2, d2, &vlm);
            nc_def_var(ncid, "sst", NC_FLOAT, 2, d2, &vsst);
            nc_def_var(ncid, "t2m", NC_FLOAT, 2, d2, &vt2);
            nc_def_var(ncid, "q2m", NC_FLOAT, 2, d2, &vq2);
            nc_def_var(ncid, "t_skin", NC_FLOAT, 2, d2, &vts);
            nc_def_var(ncid, "snow_swe", NC_FLOAT, 2, d2, &vsn);
            nc_def_var(ncid, "t_snow0", NC_FLOAT, 2, d2, &vtsn0);
            nc_def_var(ncid, "t_snow1", NC_FLOAT, 2, d2, &vtsn1);
            nc_def_var(ncid, "t_soil", NC_FLOAT, 3, ds3, &vtsoil);
            nc_def_var(ncid, "q_soil", NC_FLOAT, 3, ds3, &vqsoil);
            nc_put_att_double(ncid, NC_GLOBAL, "dx", NC_DOUBLE, 1, &gcfg.dx);
            nc_put_att_double(ncid, NC_GLOBAL, "dy", NC_DOUBLE, 1, &gcfg.dy);
            nc_put_att_double(ncid, NC_GLOBAL, "z_top", NC_DOUBLE, 1, &gcfg.z_top);
            nc_put_att_double(ncid, NC_GLOBAL, "ref_lat", NC_DOUBLE, 1, &gcfg.ref_lat);
            nc_put_att_double(ncid, NC_GLOBAL, "ref_lon", NC_DOUBLE, 1, &gcfg.ref_lon);
            nc_enddef(ncid);

            const size_t n2 = static_cast<size_t>(ny) * nx;
            const size_t n3 = static_cast<size_t>(nz) * n2;
            std::vector<float> z3(n3, 0.0f), th3(n3, 275.0f), qv3(n3, 0.002f);
            std::vector<float> z2(n2, 0.0f), lm2(n2, 1.0f), sst2(n2, 278.0f);
            std::vector<float> t2(n2, 270.0f), q2(n2, 0.002f), ts(n2, 268.0f), sn(n2, 50.0f);
            std::vector<float> tsn0(n2, 260.0f), tsn1(n2, 261.0f);
            std::vector<float> tsoil(4 * n2, 272.0f), qsoil(4 * n2, 0.25f);

            // Col i=1: Single-level GDPS soil (layers 1..3 = 272.0 K -> ts1_eff = 0.65*272 + 0.35*274.65 = 272.9275 K)
            //          with crushed t_soil[0] = 262.0 K, cold t_snow0 = 260.0 K vs t2m = 270.0 K, double-chilled t_snow1 = 261.0 K
            // Col i=2: Multi-level genuine permafrost (t_soil = [258.0, 258.5, 259.5, 261.0]) -> MUST NOT warm!
            // Col i=3: Warm sub-snow soil (t_soil = [278.0, 276.0, 275.0, 274.5]) -> capped to 273.15 K
            // Col i=4: Snow-skin milder than air (t_skin=271.0 K > t2m=267.0 K) -> avoids one-sided min(tsk,t2m) cold bias!
            for (int j = 0; j < ny; ++j) {
                // i=1: crushed single-level
                tsoil[(0 * ny + j) * nx + 1] = 262.0f;
                // i=2: genuine permafrost
                tsoil[(0 * ny + j) * nx + 2] = 258.0f;
                tsoil[(1 * ny + j) * nx + 2] = 258.5f;
                tsoil[(2 * ny + j) * nx + 2] = 259.5f;
                tsoil[(3 * ny + j) * nx + 2] = 261.0f;
                t2[j * nx + 2] = 258.0f;
                ts[j * nx + 2] = 258.0f;
                tsn0[j * nx + 2] = 258.0f;
                tsn1[j * nx + 2] = 258.0f;
                // i=3: warm sub-snow soil
                tsoil[(0 * ny + j) * nx + 3] = 278.0f;
                tsoil[(1 * ny + j) * nx + 3] = 276.0f;
                tsoil[(2 * ny + j) * nx + 3] = 275.0f;
                tsoil[(3 * ny + j) * nx + 3] = 274.5f;
                // i=4: skin > t2m under snow
                t2[j * nx + 4] = 267.0f;
                ts[j * nx + 4] = 271.0f;
                tsn0[j * nx + 4] = 271.0f;
                tsn1[j * nx + 4] = 271.5f;
            }
            nc_put_var_float(ncid, vu, z3.data());
            nc_put_var_float(ncid, vv, z3.data());
            if (include_w) nc_put_var_float(ncid, vw, z3.data());
            nc_put_var_float(ncid, vth, th3.data());
            nc_put_var_float(ncid, vqv, qv3.data());
            nc_put_var_float(ncid, vht, z2.data());
            nc_put_var_float(ncid, vlm, lm2.data());
            nc_put_var_float(ncid, vsst, sst2.data());
            nc_put_var_float(ncid, vt2, t2.data());
            nc_put_var_float(ncid, vq2, q2.data());
            nc_put_var_float(ncid, vts, ts.data());
            nc_put_var_float(ncid, vsn, sn.data());
            nc_put_var_float(ncid, vtsn0, tsn0.data());
            nc_put_var_float(ncid, vtsn1, tsn1.data());
            nc_put_var_float(ncid, vtsoil, tsoil.data());
            nc_put_var_float(ncid, vqsoil, qsoil.data());
            nc_close(ncid);
        };

        write_p05c_file(nc_cold, /*include_w=*/false);
        write_p05c_file(nc_warm, /*include_w=*/true);

        echo::io::CaseMetadata mc, mw;
        std::unique_ptr<echo::Grid> gc, gw;
        std::unique_ptr<echo::ReferenceState> rc, rw;
        std::unique_ptr<echo::State> sc, sw;
        const bool ok_load = echo::io::load_init_netcdf(nc_cold, 1, mc, gc, rc, sc) &&
                             echo::io::load_init_netcdf(nc_warm, 1, mw, gw, rw, sw);
        std::remove(nc_cold.c_str());
        std::remove(nc_warm.c_str());

        bool cold_ok = false, warm_0ulp_ok = false;
        if (ok_load) {
            const int ngc = gc->cfg.ng;
            const int jj = ngc + 2;
            auto c_tsoil = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sc->sfc.t_soil);
            auto c_tsn0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sc->sfc.t_snow0);
            auto c_tsn1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sc->sfc.t_snow1);
            auto c_tskn  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sc->sfc.t_skin);

            const double exp_ts1_eff = 0.65 * 272.0 + 0.35 * 274.65;  // 272.9275 K
            const double exp_tsn0    = 0.5 * (260.0 + 270.0);         // 265.0 K
            const double exp_tsn1    = 0.5 * (exp_tsn0 + exp_ts1_eff);// 268.96375 K
            const double ts0_healed  = static_cast<double>(c_tsoil(0, 0, jj, ngc + 1));
            const double tsn0_blend  = static_cast<double>(c_tsn0(0, jj, ngc + 1));
            const double tsn1_healed = static_cast<double>(c_tsn1(0, jj, ngc + 1));
            const double ts0_perma   = static_cast<double>(c_tsoil(0, 0, jj, ngc + 2));
            const double ts0_capped  = static_cast<double>(c_tsoil(0, 0, jj, ngc + 3));
            const double tsk_mild    = static_cast<double>(c_tskn(0, jj, ngc + 4));

            cold_ok = (std::abs(ts0_healed - exp_ts1_eff) < 1.0e-3) &&
                      (std::abs(tsn0_blend - exp_tsn0) < 1.0e-3) &&
                      (std::abs(tsn1_healed - exp_tsn1) < 1.0e-3) &&
                      (std::abs(ts0_perma - 258.0) < 1.0e-4) &&
                      (std::abs(ts0_capped - 273.15) < 1.0e-3) &&
                      (std::abs(tsk_mild - 271.0) < 1.0e-3);

            // Warm-start (has_w == true): exact 0-ULP preservation of raw 262.0 / 260.0 / 261.0!
            auto w_tsoil = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sw->sfc.t_soil);
            auto w_tsn0  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sw->sfc.t_snow0);
            auto w_tsn1  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, sw->sfc.t_snow1);
            warm_0ulp_ok = (w_tsoil(0, 0, jj, ngc + 1) == echo::Real(262.0f)) &&
                           (w_tsn0(0, jj, ngc + 1) == echo::Real(260.0f)) &&
                           (w_tsn1(0, jj, ngc + 1) == echo::Real(261.0f));
        }
        check_cond(ok_load && cold_ok && warm_0ulp_ok,
                   "v5.3.2 P0-5c order-safe cold-start sub-snow recovery, permafrost preservation & 0-ULP warm-start parity");
    }

    // 8E. v5.3.3 Integrated DA Seam: Negative-time_s FGAT + Coastal Snap + GPS-RO 24 km Cap + Shallow-Snow 3D-Var
    {
        echo::GridConfig gcfg = make_test_grid_cfg(14, 10, 20, 1, /*davies=*/false);
        gcfg.dx = 4000.0; gcfg.dy = 4000.0; gcfg.z_top = 32000.0;
        echo::Grid grid(gcfg);
        echo::ReferenceState ref(grid);
        init_moist_base_state(grid, ref);
        echo::State st(gcfg);
        init_basic_atmos(grid, ref, st, 0.0, 0.0);

        const int ng = gcfg.ng;
        {
            auto h_lm  = Kokkos::create_mirror_view(st.sfc.land_mask);
            auto h_t2  = Kokkos::create_mirror_view(st.sfc.t2m);
            auto h_swe = Kokkos::create_mirror_view(st.sfc.snow_swe);
            auto h_sn0 = Kokkos::create_mirror_view(st.sfc.t_snow0);
            auto h_sn1 = Kokkos::create_mirror_view(st.sfc.t_snow1);
            for (int j = 0; j < gcfg.ny_tot(); ++j) {
                for (int i = 0; i < gcfg.nx_tot(); ++i) {
                    const bool is_land = (i < ng + 7);
                    h_lm(j, i)     = is_land ? echo::Real(1.0) : echo::Real(0.0);
                    h_t2(0, j, i)  = is_land ? echo::Real(270.0) : echo::Real(286.0);
                    h_swe(0, j, i) = is_land ? echo::Real(2.5) : echo::Real(0.0);
                    h_sn0(0, j, i) = echo::Real(266.0);
                    h_sn1(0, j, i) = echo::Real(267.0);
                }
            }
            Kokkos::deep_copy(st.sfc.land_mask, h_lm);
            Kokkos::deep_copy(st.sfc.t2m, h_t2);
            Kokkos::deep_copy(st.sfc.snow_swe, h_swe);
            Kokkos::deep_copy(st.sfc.t_snow0, h_sn0);
            Kokkos::deep_copy(st.sfc.t_snow1, h_sn1);
        }

        // Negative time_s (-3600 s & 0 s) coastal land METAR + GPS-RO above sponge cap (26 km -> rejected)
        std::vector<echo::da::Observation> v533_obs(2);
        v533_obs[0].x_m = static_cast<echo::Real>(7.2 * gcfg.dx);  // Coastal water cell i=7, land_mask=1 -> snaps to land i=6
        v533_obs[0].y_m = static_cast<echo::Real>(5.5 * gcfg.dy);
        v533_obs[0].z_m = echo::Real(2.0);
        v533_obs[0].value = echo::Real(272.0);  // +2 K warm innovation vs land 270 K (not -14 K vs water 286 K!)
        v533_obs[0].error_std = echo::Real(0.8);
        v533_obs[0].land_mask = echo::Real(1.0);
        v533_obs[0].time_s = echo::Real(-3600.0);
        v533_obs[0].type = static_cast<int>(echo::da::ObsType::T2m);

        v533_obs[1].x_m = static_cast<echo::Real>(4.5 * gcfg.dx);
        v533_obs[1].y_m = static_cast<echo::Real>(5.5 * gcfg.dy);
        v533_obs[1].z_m = echo::Real(26000.0);  // Above 24 km z_sponge_cap -> rejected!
        v533_obs[1].value = echo::Real(0.0005);
        v533_obs[1].error_std = echo::Real(1.0e-5);
        v533_obs[1].type = static_cast<int>(echo::da::ObsType::GPSRO);
        v533_obs[1].source_class = static_cast<int>(echo::da::ObsSourceClass::GpsRO);

        echo::da::EnsembleObsTrajectory ftraj(v533_obs, 1);
        (void)echo::da::record_obs_slot(grid, ref, st, -3600.0, 30.0, ftraj);

        echo::io::Balanced3DVarConfig vcfg{};
        vcfg.enable_amv_meso_qc = false;
        vcfg.project_helmholtz = false;
        echo::io::Balanced3DVarStats vst{};
        const int n_ass = echo::io::apply_balanced_3dvar_deterministic(
            grid, ref, v533_obs, st, nullptr, vcfg, &vst, nullptr, nullptr, nullptr, &ftraj);

        auto h_t2_a  = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t2m);
        auto h_sn0_a = Kokkos::create_mirror_view_and_copy(echo::HostMemSpace{}, st.sfc.t_snow0);
        const double t2_land_after  = static_cast<double>(h_t2_a(0, ng + 5, ng + 6));
        const double t2_water_after = static_cast<double>(h_t2_a(0, ng + 5, ng + 7));
        const double sn0_after      = static_cast<double>(h_sn0_a(0, ng + 5, ng + 6));

        check_cond(n_ass == 1 && vst.n_sfc_used == 1 && vst.n_gpsro_used == 0 && vst.n_obs_rejected == 1 &&
                   t2_land_after > 270.8 && std::abs(t2_water_after - 286.0) < 1.0e-6 &&
                   sn0_after > 266.5 && view_all_finite(st.theta_p),
                   "v5.3.3 integrated DA seam (neg-time FGAT, coastal snap, 24 km RO cap, shallow-snow 3D-Var)",
                   "T2_land=" + std::to_string(t2_land_after) + ", T2_water=" + std::to_string(t2_water_after) +
                   ", Tsn0=" + std::to_string(sn0_after));
    }
#endif
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        std::cout << "====================================================================\n";
        std::cout << "ECHO v5 End-to-End Integration Shift-Left Test Suite\n";
        std::cout << "====================================================================\n";

        test_part1_and_part4_full_v5_and_io();
        test_part2_spp_and_spectral_nudging();
        test_part3_hybrid_envar_ipw_abi_varbc();
        test_part5_zero_ulp_default_off();
        test_part6_wet_hail_dielectric_and_varbc();
        test_part7_v52_cross_track_seams();
        test_part8_v53_wave5_seams();

        std::cout << "\n====================================================================\n";
        std::cout << "Summary: " << g_pass << " passed, " << g_fail << " failed\n";
        std::cout << "====================================================================\n";
    }
    Kokkos::finalize();
    return (g_fail == 0) ? 0 : 1;
}
