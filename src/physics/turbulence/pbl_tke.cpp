#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "dynamics/boundary.hpp"

namespace echo::turbulence {

namespace {

struct CGridPBLScalarColumn {
    int e, j, i;
    View4D<Real> v_u, v_v, v_thp, v_pip, v_qv, v_qc, v_nc, v_tke, v_km;
    View4D<StorageReal> v_rad;
    View3D<Real> v_hfx, v_lhfx, v_ustar, v_pblh, v_snow_swe;
    View2D<Real> v_land_mask, v_ice_frac;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_z_s, v_z_w, v_dz_s, v_dz_w;

    ECHO_INLINE Real z_sfc() const        { return v_z_w(0, j, i); }
    ECHO_INLINE Real z_s(int k) const     { return v_z_s(k, j, i); }
    ECHO_INLINE Real z_w(int kh_i) const  { return v_z_w(kh_i, j, i); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s(k, j, i); }
    ECHO_INLINE Real dz_w(int kh_i) const { return v_dz_w(kh_i, j, i); }
    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar(k, j, i); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar(k, j, i); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar(k, j, i); }
    ECHO_INLINE Real u_col(int k) const   { return Real(0.5) * (v_u(e, k, j, i) + v_u(e, k, j, i + 1)); }
    ECHO_INLINE Real v_col(int k) const   { return Real(0.5) * (v_v(e, k, j, i) + v_v(e, k, j + 1, i)); }
    ECHO_INLINE Real pip(int k) const     { return v_pip(e, k, j, i); }
    ECHO_INLINE Real rad_tend(int k) const { return static_cast<Real>(v_rad(e, k, j, i)); }

    ECHO_INLINE Real& thp(int k) { return v_thp(e, k, j, i); }
    ECHO_INLINE Real& qv(int k)  { return v_qv(e, k, j, i); }
    ECHO_INLINE Real& qc(int k)  { return v_qc(e, k, j, i); }
    ECHO_INLINE Real& nc(int k)  { return v_nc(e, k, j, i); }
    ECHO_INLINE Real& tke(int k) { return v_tke(e, k, j, i); }
    ECHO_INLINE Real& km(int k)  { return v_km(e, k, j, i); }

    ECHO_INLINE Real hfx() const   { return v_hfx(e, j, i); }
    ECHO_INLINE Real lhfx() const  { return v_lhfx(e, j, i); }
    ECHO_INLINE Real ustar() const { return v_ustar(e, j, i); }
    ECHO_INLINE Real& pblh()       { return v_pblh(e, j, i); }
    ECHO_INLINE Real latent_sfc() const {
        const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j, i)));
        const Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_ice_frac(j, i)));
        const Real f_snow = Kokkos::min(Real(1.0), v_snow_swe(e, j, i) / Real(25.0));
        const Real f_subl = f_ice + f_land * ((f_snow > Real(0.5)) ? Real(1.0) : Real(0.0));
        return (Real(1.0) - f_subl) * static_cast<Real>(phys::Lv) + f_subl * static_cast<Real>(phys::Ls);
    }
};

struct CGridStaggeredUColumn {
    int e, j, i;
    View4D<Real> v_u, v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_dz_s, v_dz_w;

    ECHO_INLINE SolverReal rho(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_rho_bar(k, j, i - 1)) +
                                  static_cast<SolverReal>(v_rho_bar(k, j, i)));
    }
    ECHO_INLINE SolverReal km(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_km(e, k, j, i - 1)) +
                                  static_cast<SolverReal>(v_km(e, k, j, i)));
    }
    ECHO_INLINE SolverReal dz_s(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_dz_s(k, j, i - 1)) +
                                  static_cast<SolverReal>(v_dz_s(k, j, i)));
    }
    ECHO_INLINE SolverReal dz_w(int kh_i) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_dz_w(kh_i, j, i - 1)) +
                                  static_cast<SolverReal>(v_dz_w(kh_i, j, i)));
    }
    ECHO_INLINE Real& vel(int k) { return v_u(e, k, j, i); }
};

struct CGridStaggeredVColumn {
    int e, j, i;
    View4D<Real> v_v, v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_dz_s, v_dz_w;

    ECHO_INLINE SolverReal rho(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_rho_bar(k, j - 1, i)) +
                                  static_cast<SolverReal>(v_rho_bar(k, j, i)));
    }
    ECHO_INLINE SolverReal km(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_km(e, k, j - 1, i)) +
                                  static_cast<SolverReal>(v_km(e, k, j, i)));
    }
    ECHO_INLINE SolverReal dz_s(int k) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_dz_s(k, j - 1, i)) +
                                  static_cast<SolverReal>(v_dz_s(k, j, i)));
    }
    ECHO_INLINE SolverReal dz_w(int kh_i) const {
        return SolverReal(0.5) * (static_cast<SolverReal>(v_dz_w(kh_i, j - 1, i)) +
                                  static_cast<SolverReal>(v_dz_w(kh_i, j, i)));
    }
    ECHO_INLINE Real& vel(int k) { return v_v(e, k, j, i); }
};

// Zero-VRAM FP32 high-pass subgrid terrain std-dev sigma_h [m] around cell (jc, ic).
// Subtracts the local resolved 2 km plane slope (hx, hy) so resolved mountain ramps are
// NEVER double-counted as subgrid Beljaars et al. (2004) <2 km TOFD roughness!
ECHO_INLINE float local_topo_sigma(const View2D<Real>& h_topo, int jc, int ic,
                                   int ny_tot, int nx_tot) {
    const int jm = (jc > 0) ? (jc - 1) : 0;
    const int jp = (jc + 1 < ny_tot) ? (jc + 1) : (ny_tot - 1);
    const int im = (ic > 0) ? (ic - 1) : 0;
    const int ip = (ic + 1 < nx_tot) ? (ic + 1) : (nx_tot - 1);
    const float h_c = static_cast<float>(h_topo(jc, ic));
    // Fast flat/ocean early-out: check if center and all 8 neighbors are identically zero
    if (h_c == 0.0f &&
        static_cast<float>(h_topo(jm, ic)) == 0.0f && static_cast<float>(h_topo(jp, ic)) == 0.0f &&
        static_cast<float>(h_topo(jc, im)) == 0.0f && static_cast<float>(h_topo(jc, ip)) == 0.0f &&
        static_cast<float>(h_topo(jm, im)) == 0.0f && static_cast<float>(h_topo(jm, ip)) == 0.0f &&
        static_cast<float>(h_topo(jp, im)) == 0.0f && static_cast<float>(h_topo(jp, ip)) == 0.0f) {
        return 0.0f;
    }
    const float hx = (ip > im) ? ((static_cast<float>(h_topo(jc, ip)) - static_cast<float>(h_topo(jc, im))) /
                                  static_cast<float>(ip - im))
                               : 0.0f;
    const float hy = (jp > jm) ? ((static_cast<float>(h_topo(jp, ic)) - static_cast<float>(h_topo(jm, ic))) /
                                  static_cast<float>(jp - jm))
                               : 0.0f;
    float sum_r  = 0.0f;
    float sum_r2 = 0.0f;
    float r_min  = 0.0f;
    float r_max  = 0.0f;
    int n_pts = 0;
    for (int jj = jm; jj <= jp; ++jj) {
        const float dy_i = static_cast<float>(jj - jc);
        for (int ii = im; ii <= ip; ++ii) {
            const float dx_i = static_cast<float>(ii - ic);
            const float r = (static_cast<float>(h_topo(jj, ii)) - h_c) - (hx * dx_i + hy * dy_i);
            sum_r  += r;
            sum_r2 += r * r;
            if (r < r_min) r_min = r;
            if (r > r_max) r_max = r;
            ++n_pts;
        }
    }
    if (n_pts <= 1 || (r_max - r_min) < 1.0f) return 0.0f;
    const float inv_n  = 1.0f / static_cast<float>(n_pts);
    const float mean_r = sum_r * inv_n;
    const float var    = Kokkos::max(0.0f, sum_r2 * inv_n - mean_r * mean_r);
    return Kokkos::sqrt(var);
}

// Beljaars, Brown & Wood (2004, QJRMS 130) turbulent orographic form drag coefficient [m^-1]:
//   K_tofd(z) = 1.094e-7 * sigma_flt^2 * exp(-(z/1500)^1.5) * max(10, z)^(-1.2)
// Pure FP32 SFU (__expf/__powf on CUDA) -> 10x faster than FP64 pow/exp on GPU!
ECHO_INLINE float beljaars_tofd_k(float sigma_flt, float z_agl) {
    const float z_eff  = Kokkos::max(10.0f, z_agl);
    const float z_n    = z_eff * (1.0f / 1500.0f);
    const float z_n15  = z_n * Kokkos::sqrt(z_n);
    const float c_base = 1.094e-7f * sigma_flt * sigma_flt;
#if defined(__CUDA_ARCH__)
    return c_base * __expf(-z_n15) * __powf(z_eff, -1.2f);
#else
    return c_base * Kokkos::exp(-z_n15) * Kokkos::pow(z_eff, -1.2f);
#endif
}

template <int MAX_K>
void launch_pbl_scalars(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_y,
                        bool has_moist, bool has_sfc) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto u   = state.u;
    auto v   = state.v;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto nc  = state.nc;
    auto tke = state.tke;
    auto km  = state.km;
    auto rad = state.rad_dth_dt;

    auto hfx       = state.sfc.hfx;
    auto lhfx      = state.sfc.lhfx;
    auto ustar     = state.sfc.ustar;
    auto pblh      = state.sfc.pblh;
    auto snow_swe  = state.sfc.snow_swe;
    auto land_mask = state.sfc.land_mask;
    auto ice_frac  = state.sfc.ice_frac;

    auto th_bar  = ref.theta_bar;
    auto pi_bar  = ref.pi_bar;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto dz_w    = grid.dz_w;
    auto dx_s_v  = grid.dx_s;
    auto dy_s_v  = grid.dy_s;

    Kokkos::parallel_for(
        "pbl.tke_scalars",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real dx_loc = has_y ? Kokkos::sqrt(dx_s_v(i) * dy_s_v(j)) : dx_s_v(i);
            CGridPBLScalarColumn col{
                e, j, i,
                u, v, thp, pip, qv, qc, nc, tke, km, rad,
                hfx, lhfx, ustar, pblh, snow_swe, land_mask, ice_frac,
                th_bar, pi_bar, rho_bar, z_s, z_w, dz_s, dz_w
            };
            step_pbl_scalars_and_tke_column<MAX_K>(col, nz, dt, dx_loc, has_moist, has_sfc);
        });
}

// Strictly non-negative cell-centered scalar surface drag conductance c_drag = rho * C_d * |U| >= 0
// extracted from MOST (taux, tauy) and lowest-level (u, v) — zero extra VRAM, NVCC-safe (no nested lambda).
ECHO_INLINE float cell_surface_cdrag_u(int e, int j, int ic, int nx_u, int ny_v, bool has_y,
                                       const View3D<Real>& taux, const View3D<Real>& tauy,
                                       const View4D<Real>& u, const View4D<Real>& v) {
    const float tx   = static_cast<float>(taux(e, j, ic));
    const float ty   = has_y ? static_cast<float>(tauy(e, j, ic)) : 0.0f;
    const float tmag = Kokkos::sqrt(tx * tx + ty * ty);
    if (tmag <= 1.0e-12f) return 0.0f;
    const int icp = (ic + 1 < nx_u) ? (ic + 1) : (nx_u - 1);
    const float uc = 0.5f * (static_cast<float>(u(e, 0, j, ic)) +
                             static_cast<float>(u(e, 0, j, icp)));
    const int jp = (j + 1 < ny_v) ? (j + 1) : (ny_v - 1);
    const float vc = has_y ? 0.5f * (static_cast<float>(v(e, 0, j, ic)) +
                                     static_cast<float>(v(e, 0, jp, ic)))
                           : 0.0f;
    const float spd_c = Kokkos::sqrt(uc * uc + vc * vc);
    return (spd_c > 0.05f) ? (tmag / spd_c) : 0.0f;
}

ECHO_INLINE float cell_surface_cdrag_v(int e, int jc, int i, int nx_u, int ny_v,
                                       const View3D<Real>& taux, const View3D<Real>& tauy,
                                       const View4D<Real>& u, const View4D<Real>& v) {
    const float ty = static_cast<float>(tauy(e, jc, i));
    const int jcp = (jc + 1 < ny_v) ? (jc + 1) : (ny_v - 1);
    const float vc = 0.5f * (static_cast<float>(v(e, 0, jc, i)) +
                             static_cast<float>(v(e, 0, jcp, i)));
    // v is untouched prior to vdiff_v, so |tauy| / |vc| == rho * C_d * |U| exactly whenever |vc| > 0.05!
    const float avc = Kokkos::abs(vc);
    if (avc > 0.05f) {
        const float aty = Kokkos::abs(ty);
        if (aty > 1.0e-12f) return aty / avc;
    }
    const float tx   = static_cast<float>(taux(e, jc, i));
    const float tmag = Kokkos::sqrt(tx * tx + ty * ty);
    if (tmag <= 1.0e-12f) return 0.0f;
    const int ip = (i + 1 < nx_u) ? (i + 1) : (nx_u - 1);
    const float uc = 0.5f * (static_cast<float>(u(e, 0, jc, i)) +
                             static_cast<float>(u(e, 0, jc, ip)));
    const float spd_c = Kokkos::sqrt(uc * uc + vc * vc);
    return (spd_c > 0.05f) ? (tmag / spd_c) : 0.0f;
}

template <int MAX_K>
void launch_pbl_vdiff_u(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_y, bool has_sfc) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ny_tot = grid.cfg.ny_tot();
    const int nx_tot = grid.cfg.nx_tot();
    const float dt_f = static_cast<float>(dt);

    auto u       = state.u;
    auto v       = state.v;
    auto km      = state.km;
    auto taux    = state.sfc.taux;
    auto tauy    = state.sfc.tauy;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto dz_w    = grid.dz_w;
    auto h_topo  = grid.h_topo;
    const int nx_u = static_cast<int>(u.extent(3));
    const int ny_v = has_y ? static_cast<int>(v.extent(2)) : 1;

    Kokkos::parallel_for(
        "pbl.vdiff_u",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            // Strictly non-negative C-grid scalar surface drag conductance c_drag = rho * C_d * |U| >= 0
            // averaged from cells (i-1) and (i) onto the staggered u-face -> 100% implicit diagonal drag,
            // guaranteeing strict energy dissipation even across steep-mountain lee-rotor wind reversals!
            SolverReal c_drag_u = SolverReal(0.0);
            if (has_sfc) {
                const float cd_l = cell_surface_cdrag_u(e, j, i - 1, nx_u, ny_v, has_y, taux, tauy, u, v);
                const float cd_r = cell_surface_cdrag_u(e, j, i,     nx_u, ny_v, has_y, taux, tauy, u, v);
                c_drag_u = SolverReal(0.5) * static_cast<SolverReal>(cd_l + cd_r);
            }
            CGridStaggeredUColumn col{e, j, i, u, km, rho_bar, dz_s, dz_w};
            step_pbl_momentum_column<MAX_K>(col, nz, dt, SolverReal(0.0), c_drag_u);

            // Unconditionally stable implicit Beljaars (2004) <2 km subgrid TOFD (0 FLOPs on flat/ocean!)
            const float sig_u = Kokkos::min(
                120.0f,
                0.5f * (local_topo_sigma(h_topo, j, i - 1, ny_tot, nx_tot) +
                        local_topo_sigma(h_topo, j, i, ny_tot, nx_tot)));
            if (sig_u > 1.0f) {
                const float z0_u = 0.5f * (static_cast<float>(z_w(0, j, i - 1)) +
                                           static_cast<float>(z_w(0, j, i)));
                for (int k = 0; k < nz; ++k) {
                    const float z_agl = 0.5f * (static_cast<float>(z_s(k, j, i - 1)) +
                                                static_cast<float>(z_s(k, j, i))) - z0_u;
                    if (z_agl > 4500.0f) break;
                    const float uk = static_cast<float>(u(e, k, j, i));
                    const float vk = has_y
                                         ? 0.25f * (static_cast<float>(v(e, k, j, i - 1)) +
                                                    static_cast<float>(v(e, k, j + 1, i - 1)) +
                                                    static_cast<float>(v(e, k, j, i)) +
                                                    static_cast<float>(v(e, k, j + 1, i)))
                                         : 0.0f;
                    const float spd = Kokkos::sqrt(uk * uk + vk * vk);
                    if (spd > 1.0e-3f) {
                        const float k_tofd = beljaars_tofd_k(sig_u, z_agl);
                        u(e, k, j, i) = static_cast<Real>(uk / (1.0f + dt_f * k_tofd * spd));
                    }
                }
            }
        });
}

template <int MAX_K>
void launch_pbl_vdiff_v(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_sfc) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const int ny_tot = grid.cfg.ny_tot();
    const int nx_tot = grid.cfg.nx_tot();
    const float dt_f = static_cast<float>(dt);

    auto u       = state.u;
    auto v       = state.v;
    auto km      = state.km;
    auto taux    = state.sfc.taux;
    auto tauy    = state.sfc.tauy;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto dz_w    = grid.dz_w;
    auto h_topo  = grid.h_topo;
    const int nx_u = static_cast<int>(u.extent(3));
    const int ny_v = static_cast<int>(v.extent(2));

    Kokkos::parallel_for(
        "pbl.vdiff_v",
        make_policy_3d({0, ng, ng}, {ne, ng + ny + 1, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            // Strictly non-negative C-grid scalar surface drag conductance c_drag = rho * C_d * |U| >= 0
            // averaged from cells (j-1) and (j) onto the staggered v-face -> 100% implicit diagonal drag!
            SolverReal c_drag_v = SolverReal(0.0);
            if (has_sfc) {
                const float cd_s = cell_surface_cdrag_v(e, j - 1, i, nx_u, ny_v, taux, tauy, u, v);
                const float cd_n = cell_surface_cdrag_v(e, j,     i, nx_u, ny_v, taux, tauy, u, v);
                c_drag_v = SolverReal(0.5) * static_cast<SolverReal>(cd_s + cd_n);
            }
            CGridStaggeredVColumn col{e, j, i, v, km, rho_bar, dz_s, dz_w};
            step_pbl_momentum_column<MAX_K>(col, nz, dt, SolverReal(0.0), c_drag_v);

            const float sig_v = Kokkos::min(
                120.0f,
                0.5f * (local_topo_sigma(h_topo, j - 1, i, ny_tot, nx_tot) +
                        local_topo_sigma(h_topo, j, i, ny_tot, nx_tot)));
            if (sig_v > 1.0f) {
                const float z0_v = 0.5f * (static_cast<float>(z_w(0, j - 1, i)) +
                                           static_cast<float>(z_w(0, j, i)));
                for (int k = 0; k < nz; ++k) {
                    const float z_agl = 0.5f * (static_cast<float>(z_s(k, j - 1, i)) +
                                                static_cast<float>(z_s(k, j, i))) - z0_v;
                    if (z_agl > 4500.0f) break;
                    const float vk = static_cast<float>(v(e, k, j, i));
                    const float uk = 0.25f * (static_cast<float>(u(e, k, j - 1, i)) +
                                              static_cast<float>(u(e, k, j - 1, i + 1)) +
                                              static_cast<float>(u(e, k, j, i)) +
                                              static_cast<float>(u(e, k, j, i + 1)));
                    const float spd = Kokkos::sqrt(uk * uk + vk * vk);
                    if (spd > 1.0e-3f) {
                        const float k_tofd = beljaars_tofd_k(sig_v, z_agl);
                        v(e, k, j, i) = static_cast<Real>(vk / (1.0f + dt_f * k_tofd * spd));
                    }
                }
            }
        });
}

// Terrain-following slope-consistent w projection (0 B VRAM, 0 FLOPs on flat/ocean columns!):
//   sign = -1 before vdiff_u/v: w(k) <- omega_old(k) = w_old(k) - m*(u_bar_old*gxw + v_bar_old*gyw)
//   sign = +1 after  vdiff_u/v: w(k) <- omega_old(k) + m*(u_bar_new*gxw + v_bar_new*gyw)
//                                      = w_old(k) + m*(du_bar*gxw + dv_bar*gyw), plus exact kinematic w(0)!
// Guarantees surface friction, PBL momentum diffusion, and Beljaars TOFD act strictly PARALLEL to
// steep mountain slopes (Delta omega == 0 identically) instead of launching a phantom vertical jet!
void launch_pbl_w_slope_project(const Grid& grid, State& state, bool has_y, float sign) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto u    = state.u;
    auto v    = state.v;
    auto w    = state.w;
    auto gx_w = grid.gx_w;
    auto gy_w = grid.gy_w;
    auto h1   = grid.h_topo1;
    auto h2   = grid.h_topo2;
    auto msf  = grid.msf;

    Kokkos::parallel_for(
        (sign < 0.0f) ? "pbl.w_slope_sub" : "pbl.w_slope_add",
        make_policy_3d({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const bool flat_x = (h1(j, i - 1) == h1(j, i + 1)) && (h2(j, i - 1) == h2(j, i + 1));
            const bool flat_y = !has_y || ((h1(j - 1, i) == h1(j + 1, i)) && (h2(j - 1, i) == h2(j + 1, i)));
            if (flat_x && flat_y) return;

            const float mc = static_cast<float>(msf(j, i));

            if (sign > 0.0f) {
                const float gxw0 = static_cast<float>(gx_w(0, j, i));
                const float gyw0 = has_y ? static_cast<float>(gy_w(0, j, i)) : 0.0f;
                const float u0 = 0.5f * (static_cast<float>(u(e, 0, j, i)) +
                                         static_cast<float>(u(e, 0, j, i + 1)));
                const float v0 = has_y ? 0.5f * (static_cast<float>(v(e, 0, j, i)) +
                                                 static_cast<float>(v(e, 0, j + 1, i)))
                                       : 0.0f;
                w(e, 0, j, i) = static_cast<Real>(mc * (u0 * gxw0 + v0 * gyw0));
            }

            float u_lo = 0.5f * (static_cast<float>(u(e, 0, j, i)) +
                                 static_cast<float>(u(e, 0, j, i + 1)));
            float v_lo = has_y ? 0.5f * (static_cast<float>(v(e, 0, j, i)) +
                                         static_cast<float>(v(e, 0, j + 1, i)))
                               : 0.0f;
            for (int k = 1; k < nz; ++k) {
                const float u_hi = 0.5f * (static_cast<float>(u(e, k, j, i)) +
                                           static_cast<float>(u(e, k, j, i + 1)));
                const float v_hi = has_y ? 0.5f * (static_cast<float>(v(e, k, j, i)) +
                                                   static_cast<float>(v(e, k, j + 1, i)))
                                         : 0.0f;
                const float gxk = static_cast<float>(gx_w(k, j, i));
                const float gyk = has_y ? static_cast<float>(gy_w(k, j, i)) : 0.0f;
                if (gxk != 0.0f || gyk != 0.0f) {
                    const float w_slope = mc * (0.5f * (u_lo + u_hi) * gxk + 0.5f * (v_lo + v_hi) * gyk);
                    w(e, k, j, i) = static_cast<Real>(static_cast<float>(w(e, k, j, i)) + sign * w_slope);
                }
                u_lo = u_hi;
                v_lo = v_hi;
            }
        });
}

}  // namespace

void step_pbl_tke(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt) {
    if (!mcfg.enable_pbl_tke) return;

    const int nz = grid.cfg.nz;
    const bool has_y = (grid.cfg.ny > 1);
    const bool has_moist = mcfg.enable_microphysics;
    const bool has_sfc = mcfg.enable_surface;

    // 1. Column-resident TKE update, PBL depth diagnosis, and implicit mixing of (theta_p, qv, qc, nc, tke)
    //    Dispatch MAX_K=64 when nz<=64 (cuts local stack 5.5x on 60-level runs -> higher Hopper SM occupancy!)
    if (nz <= 64) launch_pbl_scalars<64>(grid, ref, state, dt, has_y, has_moist, has_sfc);
    else          launch_pbl_scalars<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_moist, has_sfc);

    bc::fill_scalar_halos_1(state.km, grid.cfg);
    if (has_sfc) {
        bc::fill_2d_ens_halos_1(state.sfc.taux, grid.cfg);
        bc::fill_2d_ens_halos_1(state.sfc.tauy, grid.cfg);
    }

    // 2. Preserve contravariant vertical velocity omega = w - m*(u*gx_w + v*gy_w) across
    //    surface friction, PBL momentum diffusion, and Beljaars TOFD on sloped mountain terrain!
    launch_pbl_w_slope_project(grid, state, has_y, -1.0f);

    // 3. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered u columns
    if (nz <= 64) launch_pbl_vdiff_u<64>(grid, ref, state, dt, has_y, has_sfc);
    else          launch_pbl_vdiff_u<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_sfc);

    // 4. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered v columns
    if (has_y) {
        if (nz <= 64) launch_pbl_vdiff_v<64>(grid, ref, state, dt, has_sfc);
        else          launch_pbl_vdiff_v<PBL_MAX_NZ>(grid, ref, state, dt, has_sfc);
    }

    // 5. Restore slope-consistent w(k) = omega_old(k) + m*(u_new*gx_w + v_new*gy_w) + kinematic w(0)
    launch_pbl_w_slope_project(grid, state, has_y, +1.0f);
}

}  // namespace echo::turbulence
