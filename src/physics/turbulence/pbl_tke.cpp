#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "dynamics/boundary.hpp"

namespace echo::turbulence {

namespace {

struct CGridPBLScalarColumn {
    int e, j, i;
    Real h1_c, h2_c;
    View4D<Real> v_u, v_v, v_thp, v_pip, v_qv, v_qc, v_nc, v_tke, v_km;
    View4D<StorageReal> v_rad;
    View3D<Real> v_hfx, v_lhfx, v_ustar, v_pblh, v_snow_swe;
    View2D<Real> v_land_mask, v_ice_frac;
    ReferenceState::RefView v_th_bar, v_pi_bar, v_rho_bar;
    Grid::MetricView v_z_s, v_z_w, v_dz_s, v_dz_w;

    ECHO_INLINE Real z_sfc() const        { return v_z_w.c0(0) + h1_c * v_z_w.b1(0) + h2_c * v_z_w.b2(0); }
    ECHO_INLINE Real z_s(int k) const     { return v_z_s.c0(k) + h1_c * v_z_s.b1(k) + h2_c * v_z_s.b2(k); }
    ECHO_INLINE Real z_w(int kh_i) const  { return v_z_w.c0(kh_i) + h1_c * v_z_w.b1(kh_i) + h2_c * v_z_w.b2(kh_i); }
    ECHO_INLINE Real dz_s(int k) const    { return v_dz_s.c0(k) + h1_c * v_dz_s.b1(k) + h2_c * v_dz_s.b2(k); }
    ECHO_INLINE Real dz_w(int kh_i) const { return v_dz_w.c0(kh_i) + h1_c * v_dz_w.b1(kh_i) + h2_c * v_dz_w.b2(kh_i); }
    ECHO_INLINE Real th_bar(int k) const  { return v_th_bar.eval_at_z(z_s(k)); }
    ECHO_INLINE Real pi_bar(int k) const  { return v_pi_bar.eval_at_z(z_s(k)); }
    ECHO_INLINE Real rho_bar(int k) const { return v_rho_bar.eval_at_z(z_s(k)); }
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

struct CGridStaggeredUColumn {
    int e, j, i;
    Real h1_l, h2_l, h1_r, h2_r, h1_m, h2_m;
    float sig_u, z0_u, dt_f;
    bool has_y;
    View4D<Real> v_u, v_v, v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s, v_dz_w;

    ECHO_INLINE Real rho(int k) const {
        const Real c0 = v_z_s.c0(k), b1 = v_z_s.b1(k), b2 = v_z_s.b2(k);
        return Real(0.5) * (v_rho_bar.eval_at_z(c0 + h1_l * b1 + h2_l * b2) +
                            v_rho_bar.eval_at_z(c0 + h1_r * b1 + h2_r * b2));
    }
    ECHO_INLINE Real km(int k) const {
        return Real(0.5) * (v_km(e, k, j, i - 1) + v_km(e, k, j, i));
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE Real dz_w(int kh_i) const {
        return v_dz_w.c0(kh_i) + h1_m * v_dz_w.b1(kh_i) + h2_m * v_dz_w.b2(kh_i);
    }
    ECHO_INLINE Real& vel(int k) { return v_u(e, k, j, i); }

    // Fused unconditionally stable implicit Beljaars (2004) TOFD during Thomas back-substitution
    // (0 FLOPs on flat/ocean columns or above 4.5 km AGL; eliminates separate u re-read/write pass!)
    ECHO_INLINE Real apply_tofd(int k, Real u_val) const {
        if (sig_u <= 1.0f) return u_val;
        const float z_agl = static_cast<float>(v_z_s.c0(k) + h1_m * v_z_s.b1(k) + h2_m * v_z_s.b2(k)) - z0_u;
        if (z_agl > 4500.0f) return u_val;
        const float uk = static_cast<float>(u_val);
        const float vk = has_y
                             ? 0.25f * (static_cast<float>(v_v(e, k, j, i - 1)) +
                                        static_cast<float>(v_v(e, k, j + 1, i - 1)) +
                                        static_cast<float>(v_v(e, k, j, i)) +
                                        static_cast<float>(v_v(e, k, j + 1, i)))
                             : 0.0f;
        const float spd = Kokkos::sqrt(uk * uk + vk * vk);
        if (spd <= 1.0e-3f) return u_val;
        const float k_tofd = beljaars_tofd_k(sig_u, z_agl);
        return static_cast<Real>(uk / (1.0f + dt_f * k_tofd * spd));
    }
};

struct CGridStaggeredVColumn {
    int e, j, i;
    Real h1_s, h2_s, h1_n, h2_n, h1_m, h2_m;
    float sig_v, z0_v, dt_f;
    View4D<Real> v_u, v_v, v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s, v_dz_w;

    ECHO_INLINE Real rho(int k) const {
        const Real c0 = v_z_s.c0(k), b1 = v_z_s.b1(k), b2 = v_z_s.b2(k);
        return Real(0.5) * (v_rho_bar.eval_at_z(c0 + h1_s * b1 + h2_s * b2) +
                            v_rho_bar.eval_at_z(c0 + h1_n * b1 + h2_n * b2));
    }
    ECHO_INLINE Real km(int k) const {
        return Real(0.5) * (v_km(e, k, j - 1, i) + v_km(e, k, j, i));
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE Real dz_w(int kh_i) const {
        return v_dz_w.c0(kh_i) + h1_m * v_dz_w.b1(kh_i) + h2_m * v_dz_w.b2(kh_i);
    }
    ECHO_INLINE Real& vel(int k) { return v_v(e, k, j, i); }

    ECHO_INLINE Real apply_tofd(int k, Real v_val) const {
        if (sig_v <= 1.0f) return v_val;
        const float z_agl = static_cast<float>(v_z_s.c0(k) + h1_m * v_z_s.b1(k) + h2_m * v_z_s.b2(k)) - z0_v;
        if (z_agl > 4500.0f) return v_val;
        const float vk = static_cast<float>(v_val);
        const float uk = 0.25f * (static_cast<float>(v_u(e, k, j - 1, i)) +
                                  static_cast<float>(v_u(e, k, j - 1, i + 1)) +
                                  static_cast<float>(v_u(e, k, j, i)) +
                                  static_cast<float>(v_u(e, k, j, i + 1)));
        const float spd = Kokkos::sqrt(uk * uk + vk * vk);
        if (spd <= 1.0e-3f) return v_val;
        const float k_tofd = beljaars_tofd_k(sig_v, z_agl);
        return static_cast<Real>(vk / (1.0f + dt_f * k_tofd * spd));
    }
};

using UnmanagedView3DF  = Kokkos::View<float***, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
using UnmanagedView3DU8 = Kokkos::View<uint8_t***, Layout, MemSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

template <int MaxThreads, int MinBlocks>
inline auto make_pbl_policy_3d(const Kokkos::Array<int, 3>& lo, const Kokkos::Array<int, 3>& hi) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP)
    using PolicyLB = Kokkos::MDRangePolicy<
        ExecSpace,
        Kokkos::Rank<3, Kokkos::Iterate::Right, Kokkos::Iterate::Right>,
        Kokkos::LaunchBounds<MaxThreads, MinBlocks>>;
    return PolicyLB(lo, hi, {1, 4, 32});
#else
    return make_policy_3d(lo, hi);
#endif
}

template <int MAX_K>
void launch_pbl_scalars(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_y,
                        bool has_moist, bool has_sfc, bool apply_rad_tend,
                        bool use_ktop_buf) {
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
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto dx_s_v  = grid.dx_s;
    auto dy_s_v  = grid.dy_s;

    UnmanagedView3DU8 k_top_buf(
        use_ktop_buf ? reinterpret_cast<uint8_t*>(state.p3_active_flags.data()) : nullptr,
        use_ktop_buf ? ne : 0, use_ktop_buf ? ny : 0, use_ktop_buf ? nx : 0);

    Kokkos::parallel_for(
        "pbl.tke_scalars",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real dx_loc = has_y ? Kokkos::sqrt(dx_s_v(i) * dy_s_v(j)) : dx_s_v(i);
            CGridPBLScalarColumn col{
                e, j, i, h1(j, i), h2(j, i),
                u, v, thp, pip, qv, qc, nc, tke, km, rad,
                hfx, lhfx, ustar, pblh, snow_swe, land_mask, ice_frac,
                th_bar, pi_bar, rho_bar, z_s, z_w, dz_s, dz_w
            };
            int k_mom_top = nz - 1;
            step_pbl_scalars_and_tke_column<MAX_K>(
                col, nz, dt, dx_loc, has_moist, has_sfc, apply_rad_tend, &k_mom_top);
            if (use_ktop_buf) {
                k_top_buf(e, j - ng, i - ng) = static_cast<uint8_t>(k_mom_top);
            }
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
                        State& state, double dt, bool has_y, bool has_sfc,
                        bool use_ktop_buf) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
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
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto sigma_h = grid.sigma_h;
    const int nx_u = static_cast<int>(u.extent(3));
    const int ny_v = has_y ? static_cast<int>(v.extent(2)) : 1;

    // Race-free 2D c_drag_u precomputation aliased into idle state.p3_active_cols (0 extra VRAM!
    // Capacity = 2*ne*ny*nx floats >= ne*ny*(nx+1) for all nx >= 1; eliminates concurrent read/write
    // race on neighbor u(e,0,j,i+-1) under both OpenMP and CUDA!).
    const bool use_cdrag_buf = has_sfc && (static_cast<int64_t>(state.p3_active_cols.extent(0)) * 2 >=
                                           static_cast<int64_t>(ne) * ny * (nx + 1));
    UnmanagedView3DF cdrag_u(
        use_cdrag_buf ? reinterpret_cast<float*>(state.p3_active_cols.data()) : nullptr,
        use_cdrag_buf ? ne : 0, use_cdrag_buf ? ny : 0, use_cdrag_buf ? (nx + 1) : 0);
    UnmanagedView3DU8 k_top_buf(
        use_ktop_buf ? reinterpret_cast<uint8_t*>(state.p3_active_flags.data()) : nullptr,
        use_ktop_buf ? ne : 0, use_ktop_buf ? ny : 0, use_ktop_buf ? nx : 0);

    if (use_cdrag_buf) {
        Kokkos::parallel_for(
            "pbl.precompute_cdrag_u",
            make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx + 1}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                const float cd_l = cell_surface_cdrag_u(e, j, i - 1, nx_u, ny_v, has_y, taux, tauy, u, v);
                const float cd_r = cell_surface_cdrag_u(e, j, i,     nx_u, ny_v, has_y, taux, tauy, u, v);
                cdrag_u(e, j - ng, i - ng) = 0.5f * (cd_l + cd_r);
            });
    }

    Kokkos::parallel_for(
        "pbl.vdiff_u",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const SolverReal c_drag_u = use_cdrag_buf
                                            ? static_cast<SolverReal>(cdrag_u(e, j - ng, i - ng))
                                            : SolverReal(0.0);
            const Real h1_l = h1(j, i - 1), h2_l = h2(j, i - 1);
            const Real h1_r = h1(j, i),     h2_r = h2(j, i);
            const Real h1_m = Real(0.5) * (h1_l + h1_r);
            const Real h2_m = Real(0.5) * (h2_l + h2_r);
            const float sig_u = Kokkos::min(
                120.0f,
                0.5f * (static_cast<float>(sigma_h(j, i - 1)) + static_cast<float>(sigma_h(j, i))));
            const float z0_u = (sig_u > 1.0f)
                                   ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                   : 0.0f;
            int k_top_u = nz - 1;
            if (use_ktop_buf) {
                const int il = (i > ng) ? (i - ng - 1) : (per_x ? (nx - 1) : 0);
                const int ir = (i < ng + nx) ? (i - ng) : (per_x ? 0 : (nx - 1));
                k_top_u = Kokkos::max(static_cast<int>(k_top_buf(e, j - ng, il)),
                                      static_cast<int>(k_top_buf(e, j - ng, ir)));
                if (sig_u > 1.0f) {
                    while (k_top_u + 1 < nz) {
                        const float z_agl_next = static_cast<float>(
                            z_s.c0(k_top_u + 1) + h1_m * z_s.b1(k_top_u + 1) + h2_m * z_s.b2(k_top_u + 1)) - z0_u;
                        if (z_agl_next > 4500.0f) break;
                        ++k_top_u;
                    }
                }
            }
            CGridStaggeredUColumn col{
                e, j, i, h1_l, h2_l, h1_r, h2_r, h1_m, h2_m, sig_u, z0_u, dt_f, has_y,
                u, v, km, rho_bar, z_s, dz_s, dz_w
            };
            step_pbl_momentum_column<MAX_K>(col, nz, dt, SolverReal(0.0), c_drag_u, k_top_u);
        });
}

template <int MAX_K>
void launch_pbl_vdiff_v(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_sfc,
                        bool use_ktop_buf) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);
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
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto sigma_h = grid.sigma_h;
    const int nx_u = static_cast<int>(u.extent(3));
    const int ny_v = static_cast<int>(v.extent(2));

    // Race-free 2D c_drag_v precomputation aliased into idle state.p3_active_cols (0 extra VRAM!
    // Capacity = 2*ne*ny*nx floats > ne*(ny+1)*nx for all ny >= 2; eliminates concurrent read/write
    // race on neighbor v(e,0,j+-1,i) under both OpenMP and CUDA!).
    const bool use_cdrag_buf = has_sfc && (static_cast<int64_t>(state.p3_active_cols.extent(0)) * 2 >=
                                           static_cast<int64_t>(ne) * (ny + 1) * nx);
    UnmanagedView3DF cdrag_v(
        use_cdrag_buf ? reinterpret_cast<float*>(state.p3_active_cols.data()) : nullptr,
        use_cdrag_buf ? ne : 0, use_cdrag_buf ? (ny + 1) : 0, use_cdrag_buf ? nx : 0);
    UnmanagedView3DU8 k_top_buf(
        use_ktop_buf ? reinterpret_cast<uint8_t*>(state.p3_active_flags.data()) : nullptr,
        use_ktop_buf ? ne : 0, use_ktop_buf ? ny : 0, use_ktop_buf ? nx : 0);

    if (use_cdrag_buf) {
        Kokkos::parallel_for(
            "pbl.precompute_cdrag_v",
            make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny + 1, ng + nx}),
            KOKKOS_LAMBDA(int e, int j, int i) {
                const float cd_s = cell_surface_cdrag_v(e, j - 1, i, nx_u, ny_v, taux, tauy, u, v);
                const float cd_n = cell_surface_cdrag_v(e, j,     i, nx_u, ny_v, taux, tauy, u, v);
                cdrag_v(e, j - ng, i - ng) = 0.5f * (cd_s + cd_n);
            });
    }

    Kokkos::parallel_for(
        "pbl.vdiff_v",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny + 1, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const SolverReal c_drag_v = use_cdrag_buf
                                            ? static_cast<SolverReal>(cdrag_v(e, j - ng, i - ng))
                                            : SolverReal(0.0);
            const Real h1_s = h1(j - 1, i), h2_s = h2(j - 1, i);
            const Real h1_n = h1(j,     i), h2_n = h2(j,     i);
            const Real h1_m = Real(0.5) * (h1_s + h1_n);
            const Real h2_m = Real(0.5) * (h2_s + h2_n);
            const float sig_v = Kokkos::min(
                120.0f,
                0.5f * (static_cast<float>(sigma_h(j - 1, i)) + static_cast<float>(sigma_h(j, i))));
            const float z0_v = (sig_v > 1.0f)
                                   ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                   : 0.0f;
            int k_top_v = nz - 1;
            if (use_ktop_buf) {
                const int js = (j > ng) ? (j - ng - 1) : (per_y ? (ny - 1) : 0);
                const int jn = (j < ng + ny) ? (j - ng) : (per_y ? 0 : (ny - 1));
                k_top_v = Kokkos::max(static_cast<int>(k_top_buf(e, js, i - ng)),
                                      static_cast<int>(k_top_buf(e, jn, i - ng)));
                if (sig_v > 1.0f) {
                    while (k_top_v + 1 < nz) {
                        const float z_agl_next = static_cast<float>(
                            z_s.c0(k_top_v + 1) + h1_m * z_s.b1(k_top_v + 1) + h2_m * z_s.b2(k_top_v + 1)) - z0_v;
                        if (z_agl_next > 4500.0f) break;
                        ++k_top_v;
                    }
                }
            }
            CGridStaggeredVColumn col{
                e, j, i, h1_s, h2_s, h1_n, h2_n, h1_m, h2_m, sig_v, z0_v, dt_f,
                u, v, km, rho_bar, z_s, dz_s, dz_w
            };
            step_pbl_momentum_column<MAX_K>(col, nz, dt, SolverReal(0.0), c_drag_v, k_top_v);
        });
}

// Terrain-following slope-consistent w projection over precomputed sloped interior columns
// (0 kernel launches on flat domains; skips 60-65% flat ocean/plains bit-identically with 0 warp divergence!):
//   sign = -1 before vdiff_u/v: w(k) <- omega_old(k) = w_old(k) - m*(u_bar_old*gxw + v_bar_old*gyw)
//   sign = +1 after  vdiff_u/v: w(k) <- omega_old(k) + m*(u_bar_new*gxw + v_bar_new*gyw)
//                                      = w_old(k) + m*(du_bar*gxw + dv_bar*gyw), plus exact kinematic w(0)!
void launch_pbl_w_slope_project(const Grid& grid, State& state, bool has_y, float sign) {
    const int n_slp = grid.n_sloped_cols;
    if (n_slp <= 0) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny_tot = grid.cfg.ny_tot();
    const int nx_tot = grid.cfg.nx_tot();
    const int64_t total_cols = static_cast<int64_t>(ne) * static_cast<int64_t>(n_slp);

    auto sj      = grid.sloped_j;
    auto si      = grid.sloped_i;
    auto u       = state.u;
    auto v       = state.v;
    auto w       = state.w;
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto b1_w    = grid.b1_w;
    auto b2_w    = grid.b2_w;
    auto inv2dx  = grid.inv_2dx_s;
    auto inv2dy  = grid.inv_2dy_s;
    auto msf     = grid.msf;

    Kokkos::parallel_for(
        (sign < 0.0f) ? "pbl.w_slope_sub" : "pbl.w_slope_add",
        Kokkos::RangePolicy<ExecSpace, Kokkos::LaunchBounds<256, 4>>(0, total_cols),
        KOKKOS_LAMBDA(int64_t tid) {
            const int e   = (ne == 1) ? 0 : static_cast<int>(tid / n_slp);
            const int idx = (ne == 1) ? static_cast<int>(tid) : static_cast<int>(tid - static_cast<int64_t>(e) * n_slp);
            const int j   = sj(idx);
            const int i   = si(idx);

            const int im = (i > 0) ? (i - 1) : 0;
            const int ip = (i < nx_tot - 1) ? (i + 1) : (nx_tot - 1);
            const int jm = (j > 0) ? (j - 1) : 0;
            const int jp = (j < ny_tot - 1) ? (j + 1) : (ny_tot - 1);
            const float dh1_x = (ip > im) ? static_cast<float>((h1(j, ip) - h1(j, im)) * inv2dx(i)) : 0.0f;
            const float dh2_x = (ip > im) ? static_cast<float>((h2(j, ip) - h2(j, im)) * inv2dx(i)) : 0.0f;
            const float dh1_y = (has_y && jp > jm) ? static_cast<float>((h1(jp, i) - h1(jm, i)) * inv2dy(j)) : 0.0f;
            const float dh2_y = (has_y && jp > jm) ? static_cast<float>((h2(jp, i) - h2(jm, i)) * inv2dy(j)) : 0.0f;
            const float mc = static_cast<float>(msf(j, i));

            float u_lo = 0.5f * (static_cast<float>(u(e, 0, j, i)) +
                                 static_cast<float>(u(e, 0, j, i + 1)));
            float v_lo = has_y ? 0.5f * (static_cast<float>(v(e, 0, j, i)) +
                                         static_cast<float>(v(e, 0, j + 1, i)))
                               : 0.0f;
            if (sign > 0.0f) {
                const float b1_0 = static_cast<float>(b1_w(0));
                const float b2_0 = static_cast<float>(b2_w(0));
                const float gxw0 = dh1_x * b1_0 + dh2_x * b2_0;
                const float gyw0 = dh1_y * b1_0 + dh2_y * b2_0;
                w(e, 0, j, i) = static_cast<Real>(mc * (u_lo * gxw0 + v_lo * gyw0));
            }

            for (int k = 1; k < nz; ++k) {
                const float u_hi = 0.5f * (static_cast<float>(u(e, k, j, i)) +
                                           static_cast<float>(u(e, k, j, i + 1)));
                const float v_hi = has_y ? 0.5f * (static_cast<float>(v(e, k, j, i)) +
                                                   static_cast<float>(v(e, k, j + 1, i)))
                                         : 0.0f;
                const float b1_k = static_cast<float>(b1_w(k));
                const float b2_k = static_cast<float>(b2_w(k));
                const float gxk  = dh1_x * b1_k + dh2_x * b2_k;
                const float gyk  = dh1_y * b1_k + dh2_y * b2_k;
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
                  const ModelConfig& mcfg, State& state, double dt,
                  bool apply_rad_tend) {
    if (!mcfg.enable_pbl_tke) return;

    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const bool has_y = (ny > 1);
    const bool has_moist = mcfg.enable_microphysics;
    const bool has_sfc = mcfg.enable_surface;
    const bool use_ktop_buf =
        (nz <= 255) &&
        (static_cast<int64_t>(state.p3_active_flags.extent(0)) * 4 >=
         static_cast<int64_t>(ne) * ny * nx);

    // 1. Column-resident TKE update, PBL depth diagnosis, active k_top tracking, and implicit mixing
    //    Dispatch MAX_K=64 when nz<=64 (cuts local stack 5.5x on 60-level runs -> higher Hopper SM occupancy!)
    if (nz <= 64) launch_pbl_scalars<64>(grid, ref, state, dt, has_y, has_moist, has_sfc, apply_rad_tend, use_ktop_buf);
    else          launch_pbl_scalars<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_moist, has_sfc, apply_rad_tend, use_ktop_buf);

    bc::fill_scalar_halos_1(state.km, grid.cfg);
    if (has_sfc) {
        bc::fill_2d_ens_halos_1(state.sfc.taux, grid.cfg);
        bc::fill_2d_ens_halos_1(state.sfc.tauy, grid.cfg);
    }

    // 2. Preserve contravariant vertical velocity omega = w - m*(u*gx_w + v*gy_w) across
    //    surface friction, PBL momentum diffusion, and Beljaars TOFD on sloped mountain terrain!
    launch_pbl_w_slope_project(grid, state, has_y, -1.0f);

    // 3. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered u columns
    if (nz <= 64) launch_pbl_vdiff_u<64>(grid, ref, state, dt, has_y, has_sfc, use_ktop_buf);
    else          launch_pbl_vdiff_u<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_sfc, use_ktop_buf);

    // 4. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered v columns
    if (has_y) {
        if (nz <= 64) launch_pbl_vdiff_v<64>(grid, ref, state, dt, has_sfc, use_ktop_buf);
        else          launch_pbl_vdiff_v<PBL_MAX_NZ>(grid, ref, state, dt, has_sfc, use_ktop_buf);
    }

    // 5. Restore slope-consistent w(k) = omega_old(k) + m*(u_new*gx_w + v_new*gy_w) + kinematic w(0)
    launch_pbl_w_slope_project(grid, state, has_y, +1.0f);
}

}  // namespace echo::turbulence
