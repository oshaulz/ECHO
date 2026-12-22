#include "core/grid.hpp"
#include "core/reference_state.hpp"
#include "core/state.hpp"
#include "core/types.hpp"
#include "dynamics/gale/gale_3d.hpp"
#include "ensemble/diagnostics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace echo;
using namespace echo::gale;

constexpr uint32_t kRefMagic   = 0x45434850u;  // "ECHP"
constexpr uint32_t kRefVersion = 1u;

struct FieldDiff {
    std::string name;
    double rmse       = 0.0;
    double max_abs    = 0.0;
    double tol_rmse   = 0.0;
    double tol_max    = 0.0;  // <= 0 means no max gate (informational)
    bool   hard_gate  = true;
};

struct CaseSnapshot {
    std::string name;
    int nx = 0, ny = 0, nz = 0;

    // Scalar summary diagnostics
    double max_helm_rel_res   = 0.0;
    double dry_mass_rel_drift = 0.0;
    double water_rel_drift    = 0.0;
    double ms_per_step        = 0.0;
    double mcups              = 0.0;

    // 15 3D interior prognostic fields
    std::vector<float> u, v, w;
    std::vector<float> theta_p, pi_p;
    std::vector<float> qv, qc, nc, qr, nr, qi, qir, bir, ni, tke;

    // 7 2D interior surface / radiative fields
    std::vector<float> t2m, q2m, u10m, v10m, sw_net, lw_net, t_skin;
};

void write_u32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

void write_f64(std::ofstream& out, double v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

void write_str(std::ofstream& out, const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    write_u32(out, len);
    if (len > 0) out.write(s.data(), static_cast<std::streamsize>(len));
}

void write_vec(std::ofstream& out, const std::vector<float>& vec) {
    const uint32_t n = static_cast<uint32_t>(vec.size());
    write_u32(out, n);
    if (n > 0) out.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(float)));
}

bool read_u32(std::ifstream& in, uint32_t& v) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

bool read_f64(std::ifstream& in, double& v) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

bool read_str(std::ifstream& in, std::string& s) {
    uint32_t len = 0;
    if (!read_u32(in, len)) return false;
    s.resize(len);
    if (len > 0 && !in.read(s.data(), static_cast<std::streamsize>(len))) return false;
    return true;
}

bool read_vec(std::ifstream& in, std::vector<float>& vec) {
    uint32_t n = 0;
    if (!read_u32(in, n)) return false;
    vec.resize(n);
    if (n > 0 && !in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(n * sizeof(float)))) {
        return false;
    }
    return true;
}

bool save_snapshots(const std::string& path, const std::vector<CaseSnapshot>& snaps) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    write_u32(out, kRefMagic);
    write_u32(out, kRefVersion);
    write_u32(out, static_cast<uint32_t>(snaps.size()));
    for (const auto& s : snaps) {
        write_str(out, s.name);
        write_u32(out, static_cast<uint32_t>(s.nx));
        write_u32(out, static_cast<uint32_t>(s.ny));
        write_u32(out, static_cast<uint32_t>(s.nz));
        write_f64(out, s.max_helm_rel_res);
        write_f64(out, s.dry_mass_rel_drift);
        write_f64(out, s.water_rel_drift);
        write_f64(out, s.ms_per_step);
        write_f64(out, s.mcups);
        write_vec(out, s.u);
        write_vec(out, s.v);
        write_vec(out, s.w);
        write_vec(out, s.theta_p);
        write_vec(out, s.pi_p);
        write_vec(out, s.qv);
        write_vec(out, s.qc);
        write_vec(out, s.nc);
        write_vec(out, s.qr);
        write_vec(out, s.nr);
        write_vec(out, s.qi);
        write_vec(out, s.qir);
        write_vec(out, s.bir);
        write_vec(out, s.ni);
        write_vec(out, s.tke);
        write_vec(out, s.t2m);
        write_vec(out, s.q2m);
        write_vec(out, s.u10m);
        write_vec(out, s.v10m);
        write_vec(out, s.sw_net);
        write_vec(out, s.lw_net);
        write_vec(out, s.t_skin);
    }
    return static_cast<bool>(out);
}

bool load_snapshots(const std::string& path, std::vector<CaseSnapshot>& snaps) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t magic = 0, version = 0, count = 0;
    if (!read_u32(in, magic) || !read_u32(in, version) || !read_u32(in, count)) return false;
    if (magic != kRefMagic || version != kRefVersion) return false;
    snaps.resize(count);
    for (uint32_t idx = 0; idx < count; ++idx) {
        auto& s = snaps[idx];
        uint32_t nx = 0, ny = 0, nz = 0;
        if (!read_str(in, s.name) || !read_u32(in, nx) || !read_u32(in, ny) || !read_u32(in, nz)) return false;
        s.nx = static_cast<int>(nx);
        s.ny = static_cast<int>(ny);
        s.nz = static_cast<int>(nz);
        if (!read_f64(in, s.max_helm_rel_res) ||
            !read_f64(in, s.dry_mass_rel_drift) ||
            !read_f64(in, s.water_rel_drift) ||
            !read_f64(in, s.ms_per_step) ||
            !read_f64(in, s.mcups)) {
            return false;
        }
        if (!read_vec(in, s.u) || !read_vec(in, s.v) || !read_vec(in, s.w) ||
            !read_vec(in, s.theta_p) || !read_vec(in, s.pi_p) ||
            !read_vec(in, s.qv) || !read_vec(in, s.qc) || !read_vec(in, s.nc) ||
            !read_vec(in, s.qr) || !read_vec(in, s.nr) || !read_vec(in, s.qi) ||
            !read_vec(in, s.qir) || !read_vec(in, s.bir) || !read_vec(in, s.ni) ||
            !read_vec(in, s.tke) ||
            !read_vec(in, s.t2m) || !read_vec(in, s.q2m) ||
            !read_vec(in, s.u10m) || !read_vec(in, s.v10m) ||
            !read_vec(in, s.sw_net) || !read_vec(in, s.lw_net) || !read_vec(in, s.t_skin)) {
            return false;
        }
    }
    return true;
}

template <typename ScalarT>
std::vector<float> pack_interior_4d(const View4D<ScalarT>& view, int nz_out, int ny_out, int nx_out, int ng) {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, view);
    std::vector<float> out(static_cast<size_t>(nz_out) * ny_out * nx_out);
    size_t p = 0;
    for (int k = 0; k < nz_out; ++k) {
        for (int j = 0; j < ny_out; ++j) {
            for (int i = 0; i < nx_out; ++i) {
                out[p++] = static_cast<float>(h(0, k, ng + j, ng + i));
            }
        }
    }
    return out;
}

std::vector<float> pack_interior_3d(const View3D<Real>& view, int ny_out, int nx_out, int ng) {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, view);
    std::vector<float> out(static_cast<size_t>(ny_out) * nx_out);
    size_t p = 0;
    for (int j = 0; j < ny_out; ++j) {
        for (int i = 0; i < nx_out; ++i) {
            out[p++] = static_cast<float>(h(0, ng + j, ng + i));
        }
    }
    return out;
}

CaseSnapshot capture_snapshot(const std::string& name, const GridConfig& cfg,
                              const State& state, const GaleStepStats& stats,
                              double ms_per_step, double mcups) {
    CaseSnapshot s;
    s.name = name;
    s.nx = cfg.nx;
    s.ny = cfg.ny;
    s.nz = cfg.nz;
    s.max_helm_rel_res   = stats.max_helm_rel_res;
    s.dry_mass_rel_drift = stats.dry_mass_rel_drift;
    s.water_rel_drift    = stats.water_rel_drift;
    s.ms_per_step        = ms_per_step;
    s.mcups              = mcups;

    const int ng = cfg.ng;
    s.u       = pack_interior_4d(state.u,       cfg.nz,     cfg.ny,     cfg.nx + 1, ng);
    s.v       = pack_interior_4d(state.v,       cfg.nz,     cfg.ny + 1, cfg.nx,     ng);
    s.w       = pack_interior_4d(state.w,       cfg.nz + 1, cfg.ny,     cfg.nx,     ng);
    s.theta_p = pack_interior_4d(state.theta_p, cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.pi_p    = pack_interior_4d(state.pi_p,    cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.qv      = pack_interior_4d(state.qv,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.qc      = pack_interior_4d(state.qc,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.nc      = pack_interior_4d(state.nc,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.qr      = pack_interior_4d(state.qr,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.nr      = pack_interior_4d(state.nr,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.qi      = pack_interior_4d(state.qi,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.qir     = pack_interior_4d(state.qir,     cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.bir     = pack_interior_4d(state.bir,     cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.ni      = pack_interior_4d(state.ni,      cfg.nz,     cfg.ny,     cfg.nx,     ng);
    s.tke     = pack_interior_4d(state.tke,     cfg.nz,     cfg.ny,     cfg.nx,     ng);

    s.t2m    = pack_interior_3d(state.sfc.t2m,    cfg.ny, cfg.nx, ng);
    s.q2m    = pack_interior_3d(state.sfc.q2m,    cfg.ny, cfg.nx, ng);
    s.u10m   = pack_interior_3d(state.sfc.u10m,   cfg.ny, cfg.nx, ng);
    s.v10m   = pack_interior_3d(state.sfc.v10m,   cfg.ny, cfg.nx, ng);
    s.sw_net = pack_interior_3d(state.sfc.sw_net, cfg.ny, cfg.nx, ng);
    s.lw_net = pack_interior_3d(state.sfc.lw_net, cfg.ny, cfg.nx, ng);
    s.t_skin = pack_interior_3d(state.sfc.t_skin, cfg.ny, cfg.nx, ng);
    return s;
}

FieldDiff diff_vec(const std::string& name,
                   const std::vector<float>& cur,
                   const std::vector<float>& ref,
                   double tol_rmse, double tol_max, bool hard_gate = true) {
    FieldDiff d;
    d.name      = name;
    d.tol_rmse  = tol_rmse;
    d.tol_max   = tol_max;
    d.hard_gate = hard_gate;
    if (cur.size() != ref.size() || cur.empty()) {
        d.rmse    = std::numeric_limits<double>::infinity();
        d.max_abs = std::numeric_limits<double>::infinity();
        return d;
    }
    double sum_sq = 0.0;
    double max_a  = 0.0;
    for (size_t i = 0; i < cur.size(); ++i) {
        const double diff = std::abs(static_cast<double>(cur[i]) - static_cast<double>(ref[i]));
        if (!std::isfinite(diff)) {
            d.rmse    = std::numeric_limits<double>::infinity();
            d.max_abs = std::numeric_limits<double>::infinity();
            return d;
        }
        sum_sq += diff * diff;
        max_a   = std::max(max_a, diff);
    }
    d.rmse    = std::sqrt(sum_sq / static_cast<double>(cur.size()));
    d.max_abs = max_a;
    return d;
}

bool check_state_invariants(const CaseSnapshot& s, bool& all_finite,
                            double& min_moist, double& max_qir_excess) {
    all_finite     = true;
    min_moist      = std::numeric_limits<double>::max();
    max_qir_excess = 0.0;

    auto scan_finite = [&](const std::vector<float>& v) {
        for (float x : v) {
            if (!std::isfinite(x)) all_finite = false;
        }
    };
    auto scan_nonneg = [&](const std::vector<float>& v) {
        for (float x : v) {
            if (!std::isfinite(x)) all_finite = false;
            min_moist = std::min(min_moist, static_cast<double>(x));
        }
    };

    scan_finite(s.u);
    scan_finite(s.v);
    scan_finite(s.w);
    scan_finite(s.theta_p);
    scan_finite(s.pi_p);
    scan_finite(s.t2m);
    scan_finite(s.u10m);
    scan_finite(s.v10m);
    scan_finite(s.sw_net);
    scan_finite(s.lw_net);
    scan_finite(s.t_skin);

    scan_nonneg(s.qv);
    scan_nonneg(s.qc);
    scan_nonneg(s.nc);
    scan_nonneg(s.qr);
    scan_nonneg(s.nr);
    scan_nonneg(s.qi);
    scan_nonneg(s.qir);
    scan_nonneg(s.bir);
    scan_nonneg(s.ni);
    scan_nonneg(s.tke);
    scan_nonneg(s.q2m);

    for (size_t i = 0; i < s.qi.size(); ++i) {
        const double ex = static_cast<double>(s.qir[i]) - static_cast<double>(s.qi[i]);
        if (ex > max_qir_excess) max_qir_excess = ex;
    }

    return all_finite && (min_moist >= 0.0) && (max_qir_excess <= 1.0e-7);
}

// =============================================================================
// 6-Regime 64x64x60 Multi-Regime Stress Case (Daytime or Nocturnal)
//   1. Steep 2,500 m SLEVE mountain ridge (~29 deg flanks) in NW quadrant
//   2. Sharp coastline + warm lake (SST = 282.15 K + partial-ice bay) in NE
//   3. Winter snow-line (SWE = 60 mm vs bare soil, sharp discontinuity) in SW
//   4. Smooth clear-sky flat synoptic interior corridor
//   5. Active moist convective core (all 8 P3 hydrometeor species) in SE
//   6. Upper-tropospheric jet (|u| = 70 m/s, CFL_x = 2.1) over the 2,500 m ridge
// =============================================================================
bool run_multiregime_case(const std::string& label, bool is_daytime,
                          int n_steps, CaseSnapshot& out_snap) {
    std::cout << "\n=== " << label << " (64x64x60, dx=2 km, z_top=32 km, dt=60 s, "
              << n_steps << " steps) ===\n";

    GridConfig gcfg;
    gcfg.nx                 = 64;
    gcfg.ny                 = 64;
    gcfg.nz                 = 60;
    gcfg.ng                 = 3;
    gcfg.n_ens              = 1;
    gcfg.dx                 = 2000.0;
    gcfg.dy                 = 2000.0;
    gcfg.z_top              = 32000.0;
    gcfg.dz_stretch         = 2.2;
    gcfg.sleve_s1           = 12000.0;
    gcfg.sleve_s2           = 3500.0;
    gcfg.bc_x               = BoundaryType::Davies;
    gcfg.bc_y               = BoundaryType::Davies;
    gcfg.enable_coriolis    = true;
    gcfg.enable_map_factors = true;
    gcfg.ref_lat            = 45.0;
    gcfg.ref_lon            = -90.0;
    gcfg.truelat1           = 35.0;
    gcfg.truelat2           = 57.0;

    Grid grid(gcfg);

    // Regime 1: Steep 2,500 m SLEVE mountain ridge in NW quadrant (center ii=18, jj=44)
    // Smoothly compactly supported so NE/SE/SW stay strictly flat (h == 0) for flat-terrain skip tests!
    HostView2D<Real> h_topo("parity.h_topo", gcfg.ny_tot(), gcfg.nx_tot());
    double max_topo = 0.0;
    double max_slope_deg = 0.0;
    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        const double jj = static_cast<double>(j - gcfg.ng);
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            const double ii = static_cast<double>(i - gcfg.ng);
            const double rx = (ii - 18.0) * gcfg.dx;
            const double ry = (jj - 44.0) * gcfg.dy;
            const double r_box = std::sqrt((rx / 20000.0) * (rx / 20000.0) +
                                           (ry / 22000.0) * (ry / 22000.0));
            double h = 0.0;
            if (r_box < 1.0) {
                const double taper = 0.5 * (1.0 + std::cos(phys::pi_num * r_box));
                // Steep 2,500 m ridge: ax=2900 m -> ~27-30 deg flanks, ay=10000 m
                const double gauss = std::exp(-(rx * rx) / (2.0 * 2900.0 * 2900.0) -
                                              (ry * ry) / (2.0 * 10000.0 * 10000.0));
                h = 2500.0 * gauss * taper;
            }
            h_topo(j, i) = static_cast<Real>(h);
            max_topo = std::max(max_topo, h);
        }
    }
    grid.set_terrain(h_topo);

    ReferenceState ref(grid);
    auto th_profile = [](double z) {
        constexpr double z_trop = 11000.0;
        const double th_trop = 272.0 + 3.8e-3 * z_trop;
        if (z <= z_trop) return 272.0 + 3.8e-3 * z;
        return th_trop * std::exp((phys::g / (phys::cp * 216.0)) * (z - z_trop));
    };
    auto qv_profile = [](double z) {
        return 0.0014 * std::exp(-z / 2400.0);  // Clear dry winter continental air (~40% RH)
    };
    ref.init_from_profile(grid, th_profile, qv_profile);

    ModelConfig mcfg;
    mcfg.dycore                     = DycoreType::GALE;
    mcfg.dt                         = 60.0;
    mcfg.rayleigh_depth             = 6000.0;
    mcfg.rayleigh_tau               = 300.0;
    mcfg.davies_width               = 6;
    mcfg.davies_tau                 = 180.0;
    mcfg.enable_spectral_nudging    = true;
    mcfg.spectral_nudge_wavelength_m = 2000000.0;
    mcfg.spectral_nudge_tau         = 3600.0;
    mcfg.enable_turbulence          = true;
    mcfg.smag_cs                    = 0.21;
    mcfg.enable_pbl_tke             = true;
    mcfg.enable_surface             = true;
    mcfg.enable_radiation           = true;
    mcfg.rad_dt                     = 300.0;
    mcfg.start_day_of_year          = is_daytime ? 60 : 15;
    mcfg.start_utc_seconds          = is_daytime ? (18.0 * 3600.0) : (6.0 * 3600.0);
    mcfg.enable_microphysics        = true;
    mcfg.enable_p3_ice              = true;
    mcfg.p3_nc0                     = 1.0e8;

    GaleSettings gs;
    gs.alpha_si                 = 0.55;
    gs.n_fast_modes             = 15;
    gs.cheb_local_sweeps        = 6;
    gs.cheb_outer_iters         = 8;
    gs.cheb_lmin                = 0.48;
    gs.cheb_lmax                = 1.26;
    gs.enable_duhamel           = false;
    gs.enable_qdeim             = false;  // 100% exact 2 km radiation columns (matches continental path)
    gs.enable_wet_p3_compaction = true;
    mcfg.gale                   = gs;

    State state(gcfg);
    state.init_moisture_from_ref(ref);
    state.sfc.init_defaults(268.0f, 282.15f);

    // Populate 2D surface regimes (terrain slope/sky_view + NE warm lake + SW snowline)
    auto h_land  = Kokkos::create_mirror_view(state.sfc.land_mask);
    auto h_sst   = Kokkos::create_mirror_view(state.sfc.sst);
    auto h_icef  = Kokkos::create_mirror_view(state.sfc.ice_frac);
    auto h_swe   = Kokkos::create_mirror_view(state.sfc.snow_swe);
    auto h_tsoil = Kokkos::create_mirror_view(state.sfc.t_soil);
    auto h_tskin = Kokkos::create_mirror_view(state.sfc.t_skin);
    auto h_alb   = Kokkos::create_mirror_view(state.sfc.albedo_land);
    auto h_em    = Kokkos::create_mirror_view(state.sfc.emiss_land);
    auto h_slx   = Kokkos::create_mirror_view(state.sfc.slope_x);
    auto h_sly   = Kokkos::create_mirror_view(state.sfc.slope_y);
    auto h_svf   = Kokkos::create_mirror_view(state.sfc.sky_view);

    for (int j = 0; j < gcfg.ny_tot(); ++j) {
        const int jj = j - gcfg.ng;
        const int jm = std::max(0, j - 1);
        const int jp = std::min(gcfg.ny_tot() - 1, j + 1);
        for (int i = 0; i < gcfg.nx_tot(); ++i) {
            const int ii = i - gcfg.ng;
            const int im = std::max(0, i - 1);
            const int ip = std::min(gcfg.nx_tot() - 1, i + 1);

            const double dhdx = static_cast<double>(h_topo(j, ip) - h_topo(j, im)) /
                                (static_cast<double>(std::max(1, ip - im)) * gcfg.dx);
            const double dhdy = static_cast<double>(h_topo(jp, i) - h_topo(jm, i)) /
                                (static_cast<double>(std::max(1, jp - jm)) * gcfg.dy);
            const double sl_mag = std::hypot(dhdx, dhdy);
            max_slope_deg = std::max(max_slope_deg, std::atan(sl_mag) * 180.0 / phys::pi_num);

            h_slx(j, i) = static_cast<Real>(std::clamp(dhdx, -0.8, 0.8));
            h_sly(j, i) = static_cast<Real>(std::clamp(dhdy, -0.8, 0.8));
            h_svf(j, i) = static_cast<Real>(std::clamp(1.0 - 0.25 * sl_mag, 0.55, 1.0));

            // Default: bare winter land
            h_land(j, i)  = 1.0f;
            h_sst(j, i)   = 282.15f;
            h_icef(j, i)  = 0.0f;
            h_alb(j, i)   = 0.20f;
            h_em(j, i)    = 0.96f;
            h_swe(0, j, i) = 0.0f;

            // Elevation-adjusted initial land/soil temperature
            const double h_m = static_cast<double>(h_topo(j, i));
            double t_init = 271.0 - 0.0065 * h_m;

            // Regime 2: Sharp coastline + warm lake in NE quadrant (ii in [36, 58), jj in [36, 58))
            if (ii >= 36 && ii < 58 && jj >= 36 && jj < 58) {
                h_land(j, i)   = 0.0f;
                h_sst(j, i)    = 282.15f;
                h_icef(j, i)   = (jj >= 54) ? 0.50f : 0.0f;  // Partial ice bay on north shore
                h_swe(0, j, i) = 0.0f;
                t_init         = 282.15;
            }
            // Regime 3: Winter snow-line in SW quadrant (ii in [6, 18), jj in [6, 28) snow; ii in [18, 30) bare)
            else if (ii >= 6 && ii < 18 && jj >= 6 && jj < 28) {
                h_swe(0, j, i) = 60.0f;  // 60 mm SWE winter snowpack
                t_init         = 271.0;  // Equilibrium w/ air at t=0 so nocturnal LW cools cleanly below 271 K
            } else if (ii >= 18 && ii < 30 && jj >= 6 && jj < 28) {
                h_swe(0, j, i) = 0.0f;   // Sharp bare-soil contrast right across ii=18!
                t_init         = 272.0;
            }

            h_tskin(0, j, i) = static_cast<Real>(t_init);
            for (int l = 0; l < SurfaceState::N_SOIL; ++l) {
                h_tsoil(0, l, j, i) = static_cast<Real>(t_init + 0.5 * l);
            }
        }
    }
    Kokkos::deep_copy(state.sfc.land_mask,   h_land);
    Kokkos::deep_copy(state.sfc.sst,         h_sst);
    Kokkos::deep_copy(state.sfc.ice_frac,    h_icef);
    Kokkos::deep_copy(state.sfc.snow_swe,    h_swe);
    Kokkos::deep_copy(state.sfc.t_soil,      h_tsoil);
    Kokkos::deep_copy(state.sfc.t_skin,      h_tskin);
    Kokkos::deep_copy(state.sfc.albedo_land, h_alb);
    Kokkos::deep_copy(state.sfc.emiss_land,  h_em);
    Kokkos::deep_copy(state.sfc.slope_x,     h_slx);
    Kokkos::deep_copy(state.sfc.slope_y,     h_sly);
    Kokkos::deep_copy(state.sfc.sky_view,    h_svf);

    // Regime 6: Upper-tropospheric jet (|u| = 70 m/s at z = 10.5 km -> CFL_x = 2.1) + Regime 5 moist core in SE
    auto h_zs  = grid.host_z_s();
    auto h_u   = Kokkos::create_mirror_view(state.u);
    auto h_v   = Kokkos::create_mirror_view(state.v);
    auto h_thp = Kokkos::create_mirror_view(state.theta_p);
    auto h_qv  = Kokkos::create_mirror_view(state.qv);
    auto h_qc  = Kokkos::create_mirror_view(state.qc);
    auto h_nc  = Kokkos::create_mirror_view(state.nc);
    auto h_qr  = Kokkos::create_mirror_view(state.qr);
    auto h_nr  = Kokkos::create_mirror_view(state.nr);
    auto h_qi  = Kokkos::create_mirror_view(state.qi);
    auto h_qir = Kokkos::create_mirror_view(state.qir);
    auto h_bir = Kokkos::create_mirror_view(state.bir);
    auto h_ni  = Kokkos::create_mirror_view(state.ni);
    Kokkos::deep_copy(h_qv, state.qv);

    HostView3D<Real> h_utgt("parity.utgt", gcfg.nz, gcfg.ny_tot(), gcfg.nx_tot() + 1);
    HostView3D<Real> h_vtgt("parity.vtgt", gcfg.nz, gcfg.ny_tot() + 1, gcfg.nx_tot());

    double max_u_init = 0.0;
    for (int k = 0; k < gcfg.nz; ++k) {
        for (int j = 0; j < gcfg.ny_tot(); ++j) {
            for (int i = 0; i < gcfg.nx_tot() + 1; ++i) {
                const int ic = std::min(i, gcfg.nx_tot() - 1);
                const double z = static_cast<double>(h_zs(k, j, ic));
                const double u_val = 6.0 + 64.0 * std::exp(-((z - 10500.0) / 3500.0) * ((z - 10500.0) / 3500.0));
                h_u(0, k, j, i) = static_cast<Real>(u_val);
                h_utgt(k, j, i) = static_cast<Real>(u_val);
                max_u_init = std::max(max_u_init, u_val);
            }
        }
        for (int j = 0; j < gcfg.ny_tot() + 1; ++j) {
            const int jc = std::min(j, gcfg.ny_tot() - 1);
            for (int i = 0; i < gcfg.nx_tot(); ++i) {
                const double z = static_cast<double>(h_zs(k, jc, i));
                const double v_val = 3.0 * std::sin(2.0 * phys::pi_num * std::min(z, 16000.0) / 16000.0);
                h_v(0, k, j, i) = static_cast<Real>(v_val);
                h_vtgt(k, j, i) = static_cast<Real>(v_val);
            }
        }
    }

    // Regime 5: Active moist convective core in SE quadrant (center ii=46, jj=18, radius 10 km, z in [1, 9] km)
    for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
        const double jj = static_cast<double>(j - gcfg.ng);
        for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
            const double ii = static_cast<double>(i - gcfg.ng);
            const double rx = (ii - 46.0) * gcfg.dx;
            const double ry = (jj - 18.0) * gcfg.dy;
            const double rh = std::hypot(rx, ry) / 10000.0;
            if (rh >= 1.0) continue;
            const double horiz = std::cos(0.5 * phys::pi_num * rh);
            const double h2    = horiz * horiz;
            for (int k = 0; k < gcfg.nz; ++k) {
                const double z = static_cast<double>(h_zs(k, j, i));
                if (z >= 1000.0 && z <= 9000.0) {
                    const double vz = std::sin(phys::pi_num * (z - 1000.0) / 8000.0);
                    const double env = h2 * vz;
                    h_thp(0, k, j, i) = static_cast<Real>(2.5 * env);
                    h_qv(0, k, j, i)  = static_cast<Real>(static_cast<double>(h_qv(0, k, j, i)) + 0.0055 * env);
                    if (z <= 5500.0) {
                        const double w_liq = std::sin(phys::pi_num * (z - 1000.0) / 4500.0) * h2;
                        h_qc(0, k, j, i) = static_cast<Real>(1.8e-3 * w_liq);
                        h_nc(0, k, j, i) = static_cast<Real>(1.0e8 * w_liq);
                        h_qr(0, k, j, i) = static_cast<Real>(1.2e-3 * w_liq);
                        h_nr(0, k, j, i) = static_cast<Real>(3.0e3 * w_liq);
                    }
                    if (z >= 2500.0) {
                        const double w_ice = std::sin(phys::pi_num * (z - 2500.0) / 6500.0) * h2;
                        h_qi(0, k, j, i)  = static_cast<Real>(1.0e-3 * w_ice);
                        h_ni(0, k, j, i)  = static_cast<Real>(5.0e4 * w_ice);
                        h_qir(0, k, j, i) = static_cast<Real>(2.0e-4 * w_ice);
                        h_bir(0, k, j, i) = static_cast<Real>(4.0e-7 * w_ice);
                    }
                }
            }
        }
    }

    Kokkos::deep_copy(state.u,       h_u);
    Kokkos::deep_copy(state.v,       h_v);
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.qv,      h_qv);
    Kokkos::deep_copy(state.qc,      h_qc);
    Kokkos::deep_copy(state.nc,      h_nc);
    Kokkos::deep_copy(state.qr,      h_qr);
    Kokkos::deep_copy(state.nr,      h_nr);
    Kokkos::deep_copy(state.qi,      h_qi);
    Kokkos::deep_copy(state.qir,     h_qir);
    Kokkos::deep_copy(state.bir,     h_bir);
    Kokkos::deep_copy(state.ni,      h_ni);

    // Configure matching synoptic Davies LBC targets (no convective bubble on rim)
    state.lbc.active = true;
    state.lbc.u_tgt.copy_from_host("parity.lbc.u", h_utgt);
    state.lbc.v_tgt.copy_from_host("parity.lbc.v", h_vtgt);
    state.lbc.w_tgt.set_constant(0.0f);
    state.lbc.theta_p_tgt.set_constant(0.0f);
    state.lbc.pi_p_tgt.set_constant(0.0f);
    state.lbc.qv_tgt.copy_from("parity.lbc.qv", ref.qv_bar);

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_tucker_audit_interval(1000);
    dycore.set_diag_interval(1);
    dycore.reset_mass_baselines(state);

    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    dycore.advance(state, n_steps, mcfg.dt);
    Kokkos::fence();
    const auto t1 = std::chrono::steady_clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double ms_per_step = (secs / static_cast<double>(n_steps)) * 1000.0;
    const double total_cells = static_cast<double>(gcfg.nx) * gcfg.ny * gcfg.nz * n_steps;
    const double mcups = (total_cells / secs) * 1.0e-6;

    const auto& st = dycore.last_stats();
    out_snap = capture_snapshot(label, gcfg, state, st, ms_per_step, mcups);

    bool all_finite = true;
    double min_moist = 0.0, max_qir_excess = 0.0;
    const bool inv_ok = check_state_invariants(out_snap, all_finite, min_moist, max_qir_excess);

    // Regime-specific sanity checks (daytime SW > 0, nocturnal SW == 0 + snowline cooling vs warm lake)
    auto h_swd  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sw_down);
    auto h_swn  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.sw_net);
    auto h_ts1  = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t_skin);
    auto h_t2m1 = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, state.sfc.t2m);
    double max_swd = 0.0, mean_swn_clear = 0.0;
    double mean_ts_snow = 0.0, mean_ts_lake = 0.0, mean_t2m_snow = 0.0, mean_t2m_lake = 0.0;
    int n_clr = 0, n_snow = 0, n_lake = 0;
    for (int jj = 0; jj < gcfg.ny; ++jj) {
        const int j = gcfg.ng + jj;
        for (int ii = 0; ii < gcfg.nx; ++ii) {
            const int i = gcfg.ng + ii;
            max_swd = std::max(max_swd, static_cast<double>(h_swd(0, j, i)));
            if (ii >= 24 && ii < 36 && jj >= 22 && jj < 34) {
                mean_swn_clear += static_cast<double>(h_swn(0, j, i));
                ++n_clr;
            }
            if (ii >= 8 && ii < 16 && jj >= 8 && jj < 26) {
                mean_ts_snow  += static_cast<double>(h_ts1(0, j, i));
                mean_t2m_snow += static_cast<double>(h_t2m1(0, j, i));
                ++n_snow;
            }
            if (ii >= 38 && ii < 56 && jj >= 38 && jj < 52) {
                mean_ts_lake  += static_cast<double>(h_ts1(0, j, i));
                mean_t2m_lake += static_cast<double>(h_t2m1(0, j, i));
                ++n_lake;
            }
        }
    }
    mean_swn_clear /= std::max(1, n_clr);
    mean_ts_snow   /= std::max(1, n_snow);
    mean_t2m_snow  /= std::max(1, n_snow);
    mean_ts_lake   /= std::max(1, n_lake);
    mean_t2m_lake  /= std::max(1, n_lake);

    std::cout << std::fixed << std::setprecision(2)
              << "  Peak terrain / max slope     : " << max_topo << " m / " << max_slope_deg << " deg\n"
              << "  Upper-jet u_max (CFL_x)      : " << max_u_init << " m/s (CFL="
              << (max_u_init * mcfg.dt / gcfg.dx) << ")\n"
              << "  Runtime                      : " << ms_per_step << " ms/step ("
              << mcups << " MCUPS, " << secs << " s total)\n"
              << std::scientific << std::setprecision(3)
              << "  Max Helmholtz rel residual   : " << st.max_helm_rel_res << " (gate <= 3.0e-4)\n"
              << "  Min moist / max(qir - qi)    : " << min_moist << " / " << max_qir_excess << "\n"
              << std::fixed << std::setprecision(2)
              << "  Max SW_down / clear SW_net   : " << max_swd << " / " << mean_swn_clear << " W/m^2\n"
              << "  Snow vs Lake T_skin (T2m)    : " << mean_ts_snow << " (" << mean_t2m_snow
              << ") K vs " << mean_ts_lake << " (" << mean_t2m_lake << ") K\n";

    const bool rad_ok = is_daytime ? (max_swd > 250.0 && mean_swn_clear > 150.0)
                                   : (max_swd == 0.0 && mean_ts_snow < 270.8 && mean_ts_lake > mean_ts_snow + 10.0);
    const bool helm_ok = (st.max_helm_rel_res <= 3.0e-4);

    const bool ok = inv_ok && rad_ok && helm_ok;
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << label << " invariants verified\n";
    return ok;
}

// =============================================================================
// Closed Periodic Flat-Terrain Conservation + Helmholtz Crucible (32x32x60)
//   Directly enforces exact dry mass (< 1e-13), water mass (< 1e-6), flat
//   Helmholtz residual (<= 1.0e-5), and periodic 3x3 tile / MG2D wrap parity!
// =============================================================================
bool run_closed_conservation_case(int n_steps, CaseSnapshot& out_snap) {
    const std::string label = "Case 3: Closed Periodic Flat-Terrain Conservation";
    std::cout << "\n=== " << label << " (32x32x60, dx=2 km, z_top=32 km, dt=60 s, "
              << n_steps << " steps) ===\n";

    GridConfig gcfg;
    gcfg.nx         = 32;
    gcfg.ny         = 32;
    gcfg.nz         = 60;
    gcfg.ng         = 3;
    gcfg.n_ens      = 1;
    gcfg.dx         = 2000.0;
    gcfg.dy         = 2000.0;
    gcfg.z_top      = 32000.0;
    gcfg.dz_stretch = 2.2;
    gcfg.bc_x       = BoundaryType::Periodic;
    gcfg.bc_y       = BoundaryType::Periodic;

    Grid grid(gcfg);
    ReferenceState ref(grid);
    auto th_profile = [](double z) {
        constexpr double z_trop = 11000.0;
        const double th_trop = 278.0 + 3.6e-3 * z_trop;
        if (z <= z_trop) return 278.0 + 3.6e-3 * z;
        return th_trop * std::exp((phys::g / (phys::cp * 216.0)) * (z - z_trop));
    };
    ref.init_from_profile(grid, th_profile, [](double z) { return 0.005 * std::exp(-z / 2500.0); });

    ModelConfig mcfg;
    mcfg.dycore               = DycoreType::GALE;
    mcfg.dt                   = 60.0;
    mcfg.rayleigh_depth       = 6000.0;
    mcfg.rayleigh_tau         = 300.0;
    mcfg.enable_turbulence    = true;
    mcfg.smag_cs              = 0.21;
    mcfg.enable_pbl_tke       = false;
    mcfg.enable_surface       = false;
    mcfg.enable_radiation     = false;
    mcfg.enable_microphysics  = true;
    mcfg.enable_p3_ice        = true;
    mcfg.p3_nc0               = 1.0e8;

    GaleSettings gs;
    gs.alpha_si                 = 0.55;
    gs.n_fast_modes             = 15;
    gs.cheb_local_sweeps        = 6;
    gs.cheb_outer_iters         = 8;
    gs.cheb_lmin                = 0.48;
    gs.cheb_lmax                = 1.26;
    gs.enable_duhamel           = false;
    gs.enable_qdeim             = false;
    gs.enable_wet_p3_compaction = true;
    mcfg.gale                   = gs;

    State state(gcfg);
    state.init_moisture_from_ref(ref);

    // Seed periodic-boundary-straddling cloud/ice patch + 25 m/s flow (stresses periodic wrap!)
    auto h_zs  = grid.host_z_s();
    auto h_u   = Kokkos::create_mirror_view(state.u);
    auto h_v   = Kokkos::create_mirror_view(state.v);
    auto h_thp = Kokkos::create_mirror_view(state.theta_p);
    auto h_qv  = Kokkos::create_mirror_view(state.qv);
    auto h_qc  = Kokkos::create_mirror_view(state.qc);
    auto h_nc  = Kokkos::create_mirror_view(state.nc);
    auto h_qr  = Kokkos::create_mirror_view(state.qr);
    auto h_nr  = Kokkos::create_mirror_view(state.nr);
    auto h_qi  = Kokkos::create_mirror_view(state.qi);
    auto h_qir = Kokkos::create_mirror_view(state.qir);
    auto h_bir = Kokkos::create_mirror_view(state.bir);
    auto h_ni  = Kokkos::create_mirror_view(state.ni);
    Kokkos::deep_copy(h_qv, state.qv);
    Kokkos::deep_copy(h_u, 22.0f);
    Kokkos::deep_copy(h_v, 8.0f);

    for (int j = gcfg.ng; j < gcfg.ng + gcfg.ny; ++j) {
        const int jj = j - gcfg.ng;
        // Periodic distance from corner (ii=0, jj=0) so patch wraps across all 4 periodic boundaries!
        const int dy_p = std::min(jj, gcfg.ny - jj);
        for (int i = gcfg.ng; i < gcfg.ng + gcfg.nx; ++i) {
            const int ii = i - gcfg.ng;
            const int dx_p = std::min(ii, gcfg.nx - ii);
            const double rh = std::hypot(dx_p * gcfg.dx, dy_p * gcfg.dy) / 10000.0;
            if (rh >= 1.0) continue;
            const double h2 = std::pow(std::cos(0.5 * phys::pi_num * rh), 2.0);
            for (int k = 0; k < gcfg.nz; ++k) {
                const double z = static_cast<double>(h_zs(k, j, i));
                if (z >= 1200.0 && z <= 7500.0) {
                    const double vz = std::sin(phys::pi_num * (z - 1200.0) / 6300.0);
                    const double env = h2 * vz;
                    h_thp(0, k, j, i) = static_cast<Real>(1.5 * env);
                    h_qc(0, k, j, i)  = static_cast<Real>(1.2e-3 * env);
                    h_nc(0, k, j, i)  = static_cast<Real>(8.0e7 * env);
                    h_qr(0, k, j, i)  = static_cast<Real>(6.0e-4 * env);
                    h_nr(0, k, j, i)  = static_cast<Real>(2.0e3 * env);
                    h_qi(0, k, j, i)  = static_cast<Real>(8.0e-4 * env);
                    h_ni(0, k, j, i)  = static_cast<Real>(3.0e4 * env);
                    h_qir(0, k, j, i) = static_cast<Real>(1.5e-4 * env);
                    h_bir(0, k, j, i) = static_cast<Real>(3.0e-7 * env);
                }
            }
        }
    }

    Kokkos::deep_copy(state.u,       h_u);
    Kokkos::deep_copy(state.v,       h_v);
    Kokkos::deep_copy(state.theta_p, h_thp);
    Kokkos::deep_copy(state.qv,      h_qv);
    Kokkos::deep_copy(state.qc,      h_qc);
    Kokkos::deep_copy(state.nc,      h_nc);
    Kokkos::deep_copy(state.qr,      h_qr);
    Kokkos::deep_copy(state.nr,      h_nr);
    Kokkos::deep_copy(state.qi,      h_qi);
    Kokkos::deep_copy(state.qir,     h_qir);
    Kokkos::deep_copy(state.bir,     h_bir);
    Kokkos::deep_copy(state.ni,      h_ni);

    Gale3DDycore dycore(grid, ref, mcfg, gs);
    dycore.set_tucker_audit_interval(1000);
    dycore.set_diag_interval(1);
    dycore.reset_mass_baselines(state);

    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    dycore.advance(state, n_steps, mcfg.dt);
    Kokkos::fence();
    const auto t1 = std::chrono::steady_clock::now();

    const double secs = std::chrono::duration<double>(t1 - t0).count();
    const double ms_per_step = (secs / static_cast<double>(n_steps)) * 1000.0;
    const double total_cells = static_cast<double>(gcfg.nx) * gcfg.ny * gcfg.nz * n_steps;
    const double mcups = (total_cells / secs) * 1.0e-6;

    const auto& st = dycore.last_stats();
    out_snap = capture_snapshot(label, gcfg, state, st, ms_per_step, mcups);

    bool all_finite = true;
    double min_moist = 0.0, max_qir_excess = 0.0;
    const bool inv_ok = check_state_invariants(out_snap, all_finite, min_moist, max_qir_excess);

    std::cout << std::fixed << std::setprecision(2)
              << "  Runtime                      : " << ms_per_step << " ms/step ("
              << mcups << " MCUPS, " << secs << " s total)\n"
              << std::scientific << std::setprecision(3)
              << "  Max flat Helmholtz residual  : " << st.max_helm_rel_res << " (gate <= 1.0e-5)\n"
              << "  Dry mass rel drift           : " << st.dry_mass_rel_drift << " (gate < 1.0e-12)\n"
              << "  Water mass rel drift         : " << st.water_rel_drift << " (gate < 1.0e-6)\n"
              << "  Min moist / max(qir - qi)    : " << min_moist << " / " << max_qir_excess << "\n";

    const bool ok = inv_ok &&
                    (st.max_helm_rel_res <= 1.0e-5) &&
                    (std::abs(st.dry_mass_rel_drift) < 1.0e-12) &&
                    (std::abs(st.water_rel_drift) < 1.0e-6);
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << label << " invariants verified\n";
    return ok;
}

bool compare_case_parity(const CaseSnapshot& cur, const CaseSnapshot& ref, bool phase_b_mode) {
    std::cout << "\n--- Parity Comparison: " << cur.name << " ---\n";
    if (cur.nx != ref.nx || cur.ny != ref.ny || cur.nz != ref.nz) {
        std::cout << "  [FAIL] Grid mismatch!\n";
        return false;
    }

    const double speedup = (cur.ms_per_step > 0.0) ? (ref.ms_per_step / cur.ms_per_step) : 0.0;
    std::cout << std::fixed << std::setprecision(2)
              << "  Speed: " << ref.ms_per_step << " -> " << cur.ms_per_step
              << " ms/step (" << speedup << "x)\n";

    // Strict Phase A exact-equivalence gates (default) vs Phase B controlled-approx gates
    const double tol_vel_r  = phase_b_mode ? 5.0e-2 : 5.0e-4;
    const double tol_vel_m  = phase_b_mode ? 2.5e-1 : 5.0e-3;
    const double tol_t_r    = phase_b_mode ? 5.0e-2 : 1.0e-3;
    const double tol_t_m    = phase_b_mode ? 2.5e-1 : 1.0e-2;
    const double tol_pi_r   = phase_b_mode ? 1.0e-5 : 1.0e-6;
    const double tol_pi_m   = phase_b_mode ? 5.0e-5 : 1.0e-5;
    const double tol_qv_r   = phase_b_mode ? 5.0e-5 : 1.0e-6;
    const double tol_qh_r   = phase_b_mode ? 2.0e-5 : 1.0e-6;
    const double tol_u10_r  = phase_b_mode ? 5.0e-2 : 1.0e-3;
    const double tol_rad_r  = phase_b_mode ? 1.0e-1 : 1.0e-3;
    const double tol_rad_m  = phase_b_mode ? 4.5e-1 : 1.0e-2;

    std::vector<FieldDiff> diffs;
    diffs.push_back(diff_vec("u",       cur.u,       ref.u,       tol_vel_r, tol_vel_m));
    diffs.push_back(diff_vec("v",       cur.v,       ref.v,       tol_vel_r, tol_vel_m));
    diffs.push_back(diff_vec("w",       cur.w,       ref.w,       tol_vel_r, tol_vel_m));
    diffs.push_back(diff_vec("theta_p", cur.theta_p, ref.theta_p, tol_t_r,   tol_t_m));
    diffs.push_back(diff_vec("pi_p",    cur.pi_p,    ref.pi_p,    tol_pi_r,  tol_pi_m));
    diffs.push_back(diff_vec("qv",      cur.qv,      ref.qv,      tol_qv_r,  -1.0));
    diffs.push_back(diff_vec("qc",      cur.qc,      ref.qc,      tol_qh_r,  -1.0));
    diffs.push_back(diff_vec("qr",      cur.qr,      ref.qr,      tol_qh_r,  -1.0));
    diffs.push_back(diff_vec("qi",      cur.qi,      ref.qi,      tol_qh_r,  -1.0));
    diffs.push_back(diff_vec("t2m",     cur.t2m,     ref.t2m,     tol_t_r,   tol_t_m));
    diffs.push_back(diff_vec("q2m",     cur.q2m,     ref.q2m,     tol_qv_r,  -1.0));
    diffs.push_back(diff_vec("u10m",    cur.u10m,    ref.u10m,    tol_u10_r, -1.0));
    diffs.push_back(diff_vec("v10m",    cur.v10m,    ref.v10m,    tol_u10_r, -1.0));
    diffs.push_back(diff_vec("sw_net",  cur.sw_net,  ref.sw_net,  tol_rad_r, tol_rad_m));
    diffs.push_back(diff_vec("lw_net",  cur.lw_net,  ref.lw_net,  tol_rad_r, tol_rad_m));
    diffs.push_back(diff_vec("t_skin",  cur.t_skin,  ref.t_skin,  tol_t_r,   tol_t_m));
    // Informational diagnostics on number/rime/TKE fields
    diffs.push_back(diff_vec("tke",     cur.tke,     ref.tke,     0.0, -1.0, false));
    diffs.push_back(diff_vec("nc",      cur.nc,      ref.nc,      0.0, -1.0, false));
    diffs.push_back(diff_vec("nr",      cur.nr,      ref.nr,      0.0, -1.0, false));
    diffs.push_back(diff_vec("ni",      cur.ni,      ref.ni,      0.0, -1.0, false));
    diffs.push_back(diff_vec("qir",     cur.qir,     ref.qir,     0.0, -1.0, false));
    diffs.push_back(diff_vec("bir",     cur.bir,     ref.bir,     0.0, -1.0, false));

    bool ok = true;
    for (const auto& d : diffs) {
        const bool pass_r = (!d.hard_gate) || (d.rmse <= d.tol_rmse);
        const bool pass_m = (!d.hard_gate) || (d.tol_max <= 0.0) || (d.max_abs <= d.tol_max);
        const bool pass   = pass_r && pass_m;
        if (!pass) ok = false;
        std::cout << "  " << std::left << std::setw(8) << d.name << std::right
                  << " | RMSE=" << std::scientific << std::setprecision(3) << d.rmse
                  << " | max=" << d.max_abs;
        if (d.hard_gate) {
            std::cout << " (gate RMSE<=" << d.tol_rmse;
            if (d.tol_max > 0.0) std::cout << ", max<=" << d.tol_max;
            std::cout << ") " << (pass ? "[OK]" : "[FAIL]");
        } else {
            std::cout << " [info]";
        }
        std::cout << "\n";
    }
    return ok;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string save_ref_path;
    std::string compare_ref_path;
    bool phase_b_mode = false;
    int n_steps = 20;

    if (const char* env_ref = std::getenv("ECHO_PARITY_REF"); env_ref != nullptr && env_ref[0] != '\0') {
        compare_ref_path = env_ref;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--save-ref" && i + 1 < argc) {
            save_ref_path = argv[++i];
        } else if (arg == "--compare-ref" && i + 1 < argc) {
            compare_ref_path = argv[++i];
        } else if (arg == "--steps" && i + 1 < argc) {
            n_steps = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--phase-b") {
            phase_b_mode = true;
        }
    }

    Kokkos::initialize(argc, argv);
    bool all_ok = true;
    {
        std::cout << "=====================================================================\n"
                  << "  ECHO-GALE Multi-Regime 3D Optimization Parity & Speedup Benchmark\n"
                  << "  Execution Space: " << echo::ExecSpace::name()
                  << " (concurrency=" << echo::ExecSpace().concurrency() << ")\n"
                  << "=====================================================================\n";

        std::vector<CaseSnapshot> snaps(3);
        const bool ok1 = run_multiregime_case("Case 1: Daytime 6-Regime (mu0 > 0.35)",   true,  n_steps, snaps[0]);
        const bool ok2 = run_multiregime_case("Case 2: Nocturnal 6-Regime (mu0 = 0)",    false, n_steps, snaps[1]);
        const bool ok3 = run_closed_conservation_case(std::min(10, n_steps), snaps[2]);
        all_ok = ok1 && ok2 && ok3;

        if (!save_ref_path.empty()) {
            if (save_snapshots(save_ref_path, snaps)) {
                std::cout << "\n[REF] Saved baseline parity snapshot to " << save_ref_path << "\n";
            } else {
                std::cerr << "\n[FAIL] Could not write reference snapshot to " << save_ref_path << "\n";
                all_ok = false;
            }
        }

        if (!compare_ref_path.empty()) {
            std::vector<CaseSnapshot> ref_snaps;
            if (!load_snapshots(compare_ref_path, ref_snaps) || ref_snaps.size() != snaps.size()) {
                std::cerr << "\n[FAIL] Could not load valid reference snapshot from " << compare_ref_path << "\n";
                all_ok = false;
            } else {
                for (size_t idx = 0; idx < snaps.size(); ++idx) {
                    if (!compare_case_parity(snaps[idx], ref_snaps[idx], phase_b_mode)) {
                        all_ok = false;
                    }
                }
            }
        }

        std::cout << "\n=====================================================================\n"
                  << (all_ok ? "  [PASS] ECHO-GALE Optimization Parity Benchmark PASSED!\n"
                             : "  [FAIL] ECHO-GALE Optimization Parity Benchmark FAILED!\n")
                  << "=====================================================================\n";
    }
    Kokkos::finalize();
    return all_ok ? 0 : 1;
}
