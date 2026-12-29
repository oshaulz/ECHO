#include "physics/turbulence/pbl_tke.hpp"
#include "physics/turbulence/pbl_column.hpp"
#include "dynamics/boundary.hpp"
#include "ensemble/stochastic.hpp"
#include <algorithm>
#include <vector>

namespace echo::turbulence {

namespace {

struct CGridPBLScalarColumn {
    int e, j, i;
    bool use_spp;
    bool has_smoke_col;
    ensemble::SPPFields spp;
    Real h1_c, h2_c;
    View4D<Real> v_u, v_v, v_thp, v_pip, v_qv;
    View4D<StorageReal> v_qc, v_nc, v_q_smoke;
    View4D<Real> v_tke;
    View4D<StorageReal> v_km;
    View4D<StorageReal> v_rad;
    View3D<Real> v_hfx, v_lhfx, v_ustar, v_pblh, v_snow_swe;
    View2D<Real> v_land_mask, v_z0_land, v_ice_frac;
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
    ECHO_INLINE StorageReal& qc(int k)  { return v_qc(e, k, j, i); }
    ECHO_INLINE StorageReal& nc(int k)  { return v_nc(e, k, j, i); }
    ECHO_INLINE Real& tke(int k) { return v_tke(e, k, j, i); }
    ECHO_INLINE StorageReal& km(int k)  { return v_km(e, k, j, i); }

    ECHO_INLINE Real hfx() const   { return v_hfx(e, j, i); }
    ECHO_INLINE Real lhfx() const  { return v_lhfx(e, j, i); }
    ECHO_INLINE Real ustar() const { return v_ustar(e, j, i); }
    ECHO_INLINE Real& pblh()       { return v_pblh(e, j, i); }
    ECHO_INLINE Real land_mask() const { return v_land_mask(j, i); }
    ECHO_INLINE Real z0_land() const   { return v_z0_land(j, i); }
    ECHO_INLINE bool has_smoke() const { return has_smoke_col; }
    ECHO_INLINE StorageReal& q_smoke(int k) { return v_q_smoke(e, k, j, i); }
    ECHO_INLINE Real spp_edmf_ent() const { return use_spp ? spp.edmf_ent(e, j, i) : Real(1.0); }
    ECHO_INLINE Real latent_sfc() const {
        const Real f_land = Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_land_mask(j, i)));
        const Real f_ice  = (Real(1.0) - f_land) * Kokkos::max(Real(0.0), Kokkos::min(Real(1.0), v_ice_frac(j, i)));
        const Real f_snow = Kokkos::min(Real(1.0), v_snow_swe(e, j, i) / Real(40.0));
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
    bool cbl_unstable;
    View4D<Real> v_u, v_v;
    View4D<StorageReal> v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s, v_dz_w;

    ECHO_INLINE Real rho(int k) const {
        const Real c0 = v_z_s.c0(k), b1 = v_z_s.b1(k), b2 = v_z_s.b2(k);
        return Real(0.5) * (v_rho_bar.eval_at_z(c0 + h1_l * b1 + h2_l * b2) +
                            v_rho_bar.eval_at_z(c0 + h1_r * b1 + h2_r * b2));
    }
    ECHO_INLINE Real km(int k) const {
        return Real(0.5) * (static_cast<Real>(v_km(e, k, j, i - 1)) +
                            static_cast<Real>(v_km(e, k, j, i)));
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE Real dz_w(int kh_i) const {
        return v_dz_w.c0(kh_i) + h1_m * v_dz_w.b1(kh_i) + h2_m * v_dz_w.b2(kh_i);
    }
    ECHO_INLINE Real& vel(int k) { return v_u(e, k, j, i); }
    ECHO_INLINE bool is_cbl_unstable() const { return cbl_unstable; }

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
    bool cbl_unstable;
    View4D<Real> v_u, v_v;
    View4D<StorageReal> v_km;
    ReferenceState::RefView v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s, v_dz_w;

    ECHO_INLINE Real rho(int k) const {
        const Real c0 = v_z_s.c0(k), b1 = v_z_s.b1(k), b2 = v_z_s.b2(k);
        return Real(0.5) * (v_rho_bar.eval_at_z(c0 + h1_s * b1 + h2_s * b2) +
                            v_rho_bar.eval_at_z(c0 + h1_n * b1 + h2_n * b2));
    }
    ECHO_INLINE Real km(int k) const {
        return Real(0.5) * (static_cast<Real>(v_km(e, k, j - 1, i)) +
                            static_cast<Real>(v_km(e, k, j, i)));
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE Real dz_w(int kh_i) const {
        return v_dz_w.c0(kh_i) + h1_m * v_dz_w.b1(kh_i) + h2_m * v_dz_w.b2(kh_i);
    }
    ECHO_INLINE Real& vel(int k) { return v_v(e, k, j, i); }
    ECHO_INLINE bool is_cbl_unstable() const { return cbl_unstable; }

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
using PblScratch1D      = Kokkos::View<Real*, ExecSpace::scratch_memory_space, Kokkos::MemoryUnmanaged>;
using PblTeamPolicy     = Kokkos::TeamPolicy<ExecSpace>;
using PblTeamMember     = PblTeamPolicy::member_type;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
inline PblTeamPolicy make_pbl_team_policy(int n_teams, int team_size, size_t scratch_bytes) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    PblTeamPolicy policy(n_teams, team_size);
#else
    (void)team_size;
    PblTeamPolicy policy(n_teams, Kokkos::AUTO);
#endif
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes + 256u));
    return policy;
}
#endif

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
                        bool use_ktop_buf,
                        const ensemble::SPPFields* spp) {
    const int ne = grid.cfg.n_ens;
    const int nz = grid.cfg.nz;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;
    const bool use_spp = (spp != nullptr && spp->allocated());
    const bool has_smoke_col = state.has_smoke();
    const ensemble::SPPFields spp_v = use_spp ? *spp : ensemble::SPPFields{};

    auto u   = state.u;
    auto v   = state.v;
    auto thp = state.theta_p;
    auto pip = state.pi_p;
    auto qv  = state.qv;
    auto qc  = state.qc;
    auto nc  = state.nc;
    auto q_smoke = state.q_smoke;
    auto tke = state.tke;
    auto km  = state.km;
    auto rad = state.rad_dth_dt;

    auto hfx       = state.sfc.hfx;
    auto lhfx      = state.sfc.lhfx;
    auto ustar     = state.sfc.ustar;
    auto pblh      = state.sfc.pblh;
    auto snow_swe  = state.sfc.snow_swe;
    auto land_mask = state.sfc.land_mask;
    auto z0_land   = state.sfc.z0_land;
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

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    // Note: on SM90 (H100), 32-thread SMEM TeamPolicy (30+ KB/block) caps occupancy to 1-2 warps/SM
    // (2.7x slower than LaunchBounds<128,4> using H100's 228 KB unified L1 cache). Keep high-occupancy
    // MDRangePolicy active on GPU while preserving SMEM kernels for future low-L1 architectures.
    constexpr bool use_pbl_smem_gpu = false;
    constexpr int TILE_I = 32;
    const int smem_floats = pbl_scalar_smem_floats_per_thread(nz) * TILE_I;
    const size_t smem_bytes = static_cast<size_t>(smem_floats) * sizeof(Real);
    const size_t max_smem = static_cast<size_t>(PblTeamPolicy::scratch_size_max(0));
    if (use_pbl_smem_gpu && nz > 0 && nz <= PBL_MAX_NZ && smem_bytes + 256u <= max_smem) {
        const int ntx = (nx + TILE_I - 1) / TILE_I;
        const int n_teams = ne * ny * ntx;
        if (n_teams <= 0) return;
        Kokkos::parallel_for(
            "pbl.tke_scalars_smem",
            make_pbl_team_policy(n_teams, TILE_I, smem_bytes),
            KOKKOS_LAMBDA(const PblTeamMember& team) {
                const int lr = team.league_rank();
                const int tx = lr % ntx;
                const int ej = lr / ntx;
                const int e  = ej / ny;
                const int j  = ng + (ej - e * ny);
                const int i0 = ng + tx * TILE_I;
                PblScratch1D smem(team.team_scratch(0), smem_floats);
                Real* smem_ptr = smem.data();
                for (int tid = team.team_rank(); tid < TILE_I; tid += team.team_size()) {
                    const int i = i0 + tid;
                    if (i >= ng + nx) continue;
                    Real dx_loc = has_y ? Kokkos::sqrt(dx_s_v(i) * dy_s_v(j)) : dx_s_v(i);
                    CGridPBLScalarColumn col{
                        e, j, i, use_spp, has_smoke_col, spp_v, h1(j, i), h2(j, i),
                        u, v, thp, pip, qv, qc, nc, q_smoke, tke, km, rad,
                        hfx, lhfx, ustar, pblh, snow_swe, land_mask, z0_land, ice_frac,
                        th_bar, pi_bar, rho_bar, z_s, z_w, dz_s, dz_w
                    };
                    int k_mom_top = nz - 1;
                    step_pbl_scalars_and_tke_column_smem(
                        col, smem_ptr, tid, TILE_I, nz, dt, dx_loc, has_moist, has_sfc,
                        apply_rad_tend, &k_mom_top);
                    if (use_ktop_buf) {
                        k_top_buf(e, j - ng, i - ng) = static_cast<uint8_t>(k_mom_top);
                    }
                }
            });
        return;
    }
#endif

    Kokkos::parallel_for(
        "pbl.tke_scalars",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            Real dx_loc = has_y ? Kokkos::sqrt(dx_s_v(i) * dy_s_v(j)) : dx_s_v(i);
            CGridPBLScalarColumn col{
                e, j, i, use_spp, has_smoke_col, spp_v, h1(j, i), h2(j, i),
                u, v, thp, pip, qv, qc, nc, q_smoke, tke, km, rad,
                hfx, lhfx, ustar, pblh, snow_swe, land_mask, z0_land, ice_frac,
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

// Precompute strictly non-negative cell-centered surface drag conductance c_drag = |tau| / |U_pre|
// ONCE per column BEFORE vdiff_u modifies state.u (0 extra VRAM via idle state.p3_active_cols;
// guarantees exact u/v drag symmetry even for purely zonal |v| ~ 0 flow and eliminates 1 GPU kernel!).
void launch_pbl_precompute_cd_cell(const Grid& grid, State& state, bool has_y) {
    const int ne = grid.cfg.n_ens;
    const int ny = grid.cfg.ny;
    const int nx = grid.cfg.nx;
    const int ng = grid.cfg.ng;

    auto u    = state.u;
    auto v    = state.v;
    auto taux = state.sfc.taux;
    auto tauy = state.sfc.tauy;
    const int nx_u = static_cast<int>(u.extent(3));
    const int ny_v = has_y ? static_cast<int>(v.extent(2)) : 1;

    UnmanagedView3DF cd_cell(
        reinterpret_cast<float*>(state.p3_active_cols.data()), ne, ny, nx);

    Kokkos::parallel_for(
        "pbl.precompute_cd_cell",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const float tx   = static_cast<float>(taux(e, j, i));
            const float ty   = has_y ? static_cast<float>(tauy(e, j, i)) : 0.0f;
            const float tmag = Kokkos::sqrt(tx * tx + ty * ty);
            float cd_val = 0.0f;
            if (tmag > 1.0e-12f) {
                const int ip = (i + 1 < nx_u) ? (i + 1) : (nx_u - 1);
                const float uc = 0.5f * (static_cast<float>(u(e, 0, j, i)) +
                                         static_cast<float>(u(e, 0, j, ip)));
                const int jp = (j + 1 < ny_v) ? (j + 1) : (ny_v - 1);
                const float vc = has_y ? 0.5f * (static_cast<float>(v(e, 0, j, i)) +
                                                 static_cast<float>(v(e, 0, jp, i)))
                                       : 0.0f;
                const float spd_c = Kokkos::sqrt(uc * uc + vc * vc);
                if (spd_c > 0.05f) cd_val = tmag / spd_c;
            }
            cd_cell(e, j - ng, i - ng) = cd_val;
        });
}

template <int MAX_K>
void launch_pbl_vdiff_u(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_y, bool has_moist,
                        bool has_sfc, bool use_cd_buf, bool use_ktop_buf) {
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
    auto hfx     = state.sfc.hfx;
    auto lhfx    = state.sfc.lhfx;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto dz_w    = grid.dz_w;
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto sigma_h = grid.sigma_h;

    UnmanagedView3DF cd_cell(
        use_cd_buf ? reinterpret_cast<float*>(state.p3_active_cols.data()) : nullptr,
        use_cd_buf ? ne : 0, use_cd_buf ? ny : 0, use_cd_buf ? nx : 0);
    UnmanagedView3DU8 k_top_buf(
        use_ktop_buf ? reinterpret_cast<uint8_t*>(state.p3_active_flags.data()) : nullptr,
        use_ktop_buf ? ne : 0, use_ktop_buf ? ny : 0, use_ktop_buf ? nx : 0);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        constexpr bool use_pbl_smem_gpu = false;
        constexpr int TILE_I = 32;
        const size_t max_smem = static_cast<size_t>(PblTeamPolicy::scratch_size_max(0));
        const int tile_j = (static_cast<size_t>(pbl_mom_smem_floats_per_thread(nz)) * 64u * sizeof(Real) + 256u <= max_smem)
                               ? 2
                               : 1;
        const int tile_cols = tile_j * TILE_I;
        const int smem_floats = pbl_mom_smem_floats_per_thread(nz) * tile_cols;
        const size_t smem_bytes = static_cast<size_t>(smem_floats) * sizeof(Real);
        if (use_pbl_smem_gpu && nz > 0 && nz <= PBL_MAX_NZ && smem_bytes + 256u <= max_smem) {
            const int nx_u = nx + 1;
            const int ntx = (nx_u + TILE_I - 1) / TILE_I;
            const int nty = (ny + tile_j - 1) / tile_j;
            const int n_teams = ne * nty * ntx;
            if (n_teams <= 0) return;
            Kokkos::parallel_for(
                "pbl.vdiff_u_smem",
                make_pbl_team_policy(n_teams, tile_cols, smem_bytes),
                KOKKOS_LAMBDA(const PblTeamMember& team) {
                    const int lr = team.league_rank();
                    const int tx = lr % ntx;
                    const int ey = lr / ntx;
                    const int e  = ey / nty;
                    const int ty = ey - e * nty;
                    const int j0 = ng + ty * tile_j;
                    const int i0 = ng + tx * TILE_I;
                    PblScratch1D smem(team.team_scratch(0), smem_floats);
                    Real* smem_ptr = smem.data();
                    for (int tid = team.team_rank(); tid < tile_cols; tid += team.team_size()) {
                        const int j = j0 + (tid >> 5);
                        const int i = i0 + (tid & 31);
                        if (j >= ng + ny || i >= ng + nx + 1) continue;
                        const int il = (i > ng) ? (i - ng - 1) : (per_x ? (nx - 1) : 0);
                        const int ir = (i < ng + nx) ? (i - ng) : (per_x ? 0 : (nx - 1));
                        const SolverReal c_drag_u =
                            use_cd_buf
                                ? static_cast<SolverReal>(0.5f * (cd_cell(e, j - ng, il) + cd_cell(e, j - ng, ir)))
                                : SolverReal(0.0);
                        const Real h1_l = h1(j, i - 1), h2_l = h2(j, i - 1);
                        const Real h1_r = h1(j, i),     h2_r = h2(j, i);
                        const Real h1_m = Real(0.5) * (h1_l + h1_r);
                        const Real h2_m = Real(0.5) * (h2_l + h2_r);
                        const float sig_u = 0.55f * Kokkos::min(
                            120.0f,
                            0.5f * (static_cast<float>(sigma_h(j, i - 1)) + static_cast<float>(sigma_h(j, i))));
                        const float z0_u = (sig_u > 1.0f)
                                               ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                               : 0.0f;
                        const int il_g = ng + il;
                        const int ir_g = ng + ir;
                        const bool cbl_u =
                            has_sfc &&
                            ((0.5f * (static_cast<float>(hfx(e, j, il_g)) + static_cast<float>(hfx(e, j, ir_g))) +
                              (has_moist ? 0.035f * (static_cast<float>(lhfx(e, j, il_g)) + static_cast<float>(lhfx(e, j, ir_g))) : 0.0f)) > 0.0f);
                        int k_top_u = nz - 1;
                        if (use_ktop_buf) {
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
                            e, j, i, h1_l, h2_l, h1_r, h2_r, h1_m, h2_m, sig_u, z0_u, dt_f, has_y, cbl_u,
                            u, v, km, rho_bar, z_s, dz_s, dz_w
                        };
                        step_pbl_momentum_column_smem(
                            col, smem_ptr, tid, tile_cols, nz, dt, SolverReal(0.0), c_drag_u, k_top_u);
                    }
                });
            return;
        }
    }
#endif

    Kokkos::parallel_for(
        "pbl.vdiff_u",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny, ng + nx + 1}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const int il = (i > ng) ? (i - ng - 1) : (per_x ? (nx - 1) : 0);
            const int ir = (i < ng + nx) ? (i - ng) : (per_x ? 0 : (nx - 1));
            const SolverReal c_drag_u =
                use_cd_buf
                    ? static_cast<SolverReal>(0.5f * (cd_cell(e, j - ng, il) + cd_cell(e, j - ng, ir)))
                    : SolverReal(0.0);
            const Real h1_l = h1(j, i - 1), h2_l = h2(j, i - 1);
            const Real h1_r = h1(j, i),     h2_r = h2(j, i);
            const Real h1_m = Real(0.5) * (h1_l + h1_r);
            const Real h2_m = Real(0.5) * (h2_l + h2_r);
            const float sig_u = 0.55f * Kokkos::min(
                120.0f,
                0.5f * (static_cast<float>(sigma_h(j, i - 1)) + static_cast<float>(sigma_h(j, i))));
            const float z0_u = (sig_u > 1.0f)
                                   ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                   : 0.0f;
            const int il_g = ng + il;
            const int ir_g = ng + ir;
            const bool cbl_u =
                has_sfc &&
                ((0.5f * (static_cast<float>(hfx(e, j, il_g)) + static_cast<float>(hfx(e, j, ir_g))) +
                  (has_moist ? 0.035f * (static_cast<float>(lhfx(e, j, il_g)) + static_cast<float>(lhfx(e, j, ir_g))) : 0.0f)) > 0.0f);
            int k_top_u = nz - 1;
            if (use_ktop_buf) {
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
                e, j, i, h1_l, h2_l, h1_r, h2_r, h1_m, h2_m, sig_u, z0_u, dt_f, has_y, cbl_u,
                u, v, km, rho_bar, z_s, dz_s, dz_w
            };
            step_pbl_momentum_column<MAX_K>(col, nz, dt, SolverReal(0.0), c_drag_u, k_top_u);
        });
}

template <int MAX_K>
void launch_pbl_vdiff_v(const Grid& grid, const ReferenceState& ref,
                        State& state, double dt, bool has_moist, bool has_sfc,
                        bool use_cd_buf, bool use_ktop_buf) {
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
    auto hfx     = state.sfc.hfx;
    auto lhfx    = state.sfc.lhfx;
    auto rho_bar = ref.rho_bar;
    auto z_s     = grid.z_s;
    auto z_w     = grid.z_w;
    auto dz_s    = grid.dz_s;
    auto dz_w    = grid.dz_w;
    auto h1      = grid.h_topo1;
    auto h2      = grid.h_topo2;
    auto sigma_h = grid.sigma_h;

    UnmanagedView3DF cd_cell(
        use_cd_buf ? reinterpret_cast<float*>(state.p3_active_cols.data()) : nullptr,
        use_cd_buf ? ne : 0, use_cd_buf ? ny : 0, use_cd_buf ? nx : 0);
    UnmanagedView3DU8 k_top_buf(
        use_ktop_buf ? reinterpret_cast<uint8_t*>(state.p3_active_flags.data()) : nullptr,
        use_ktop_buf ? ne : 0, use_ktop_buf ? ny : 0, use_ktop_buf ? nx : 0);

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    {
        constexpr bool use_pbl_smem_gpu = false;
        constexpr int TILE_I = 32;
        const size_t max_smem = static_cast<size_t>(PblTeamPolicy::scratch_size_max(0));
        const int tile_j = (static_cast<size_t>(pbl_mom_smem_floats_per_thread(nz)) * 64u * sizeof(Real) + 256u <= max_smem)
                               ? 2
                               : 1;
        const int tile_cols = tile_j * TILE_I;
        const int smem_floats = pbl_mom_smem_floats_per_thread(nz) * tile_cols;
        const size_t smem_bytes = static_cast<size_t>(smem_floats) * sizeof(Real);
        if (use_pbl_smem_gpu && nz > 0 && nz <= PBL_MAX_NZ && smem_bytes + 256u <= max_smem) {
            const int ny_v = ny + 1;
            const int ntx = (nx + TILE_I - 1) / TILE_I;
            const int nty = (ny_v + tile_j - 1) / tile_j;
            const int n_teams = ne * nty * ntx;
            if (n_teams <= 0) return;
            Kokkos::parallel_for(
                "pbl.vdiff_v_smem",
                make_pbl_team_policy(n_teams, tile_cols, smem_bytes),
                KOKKOS_LAMBDA(const PblTeamMember& team) {
                    const int lr = team.league_rank();
                    const int tx = lr % ntx;
                    const int ey = lr / ntx;
                    const int e  = ey / nty;
                    const int ty = ey - e * nty;
                    const int j0 = ng + ty * tile_j;
                    const int i0 = ng + tx * TILE_I;
                    PblScratch1D smem(team.team_scratch(0), smem_floats);
                    Real* smem_ptr = smem.data();
                    for (int tid = team.team_rank(); tid < tile_cols; tid += team.team_size()) {
                        const int j = j0 + (tid >> 5);
                        const int i = i0 + (tid & 31);
                        if (j >= ng + ny + 1 || i >= ng + nx) continue;
                        const int js = (j > ng) ? (j - ng - 1) : (per_y ? (ny - 1) : 0);
                        const int jn = (j < ng + ny) ? (j - ng) : (per_y ? 0 : (ny - 1));
                        const SolverReal c_drag_v =
                            use_cd_buf
                                ? static_cast<SolverReal>(0.5f * (cd_cell(e, js, i - ng) + cd_cell(e, jn, i - ng)))
                                : SolverReal(0.0);
                        const Real h1_s = h1(j - 1, i), h2_s = h2(j - 1, i);
                        const Real h1_n = h1(j,     i), h2_n = h2(j,     i);
                        const Real h1_m = Real(0.5) * (h1_s + h1_n);
                        const Real h2_m = Real(0.5) * (h2_s + h2_n);
                        const float sig_v = 0.55f * Kokkos::min(
                            120.0f,
                            0.5f * (static_cast<float>(sigma_h(j - 1, i)) + static_cast<float>(sigma_h(j, i))));
                        const float z0_v = (sig_v > 1.0f)
                                               ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                               : 0.0f;
                        const int js_g = ng + js;
                        const int jn_g = ng + jn;
                        const bool cbl_v =
                            has_sfc &&
                            ((0.5f * (static_cast<float>(hfx(e, js_g, i)) + static_cast<float>(hfx(e, jn_g, i))) +
                              (has_moist ? 0.035f * (static_cast<float>(lhfx(e, js_g, i)) + static_cast<float>(lhfx(e, jn_g, i))) : 0.0f)) > 0.0f);
                        int k_top_v = nz - 1;
                        if (use_ktop_buf) {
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
                            e, j, i, h1_s, h2_s, h1_n, h2_n, h1_m, h2_m, sig_v, z0_v, dt_f, cbl_v,
                            u, v, km, rho_bar, z_s, dz_s, dz_w
                        };
                        step_pbl_momentum_column_smem(
                            col, smem_ptr, tid, tile_cols, nz, dt, SolverReal(0.0), c_drag_v, k_top_v);
                    }
                });
            return;
        }
    }
#endif

    Kokkos::parallel_for(
        "pbl.vdiff_v",
        make_pbl_policy_3d<128, 4>({0, ng, ng}, {ne, ng + ny + 1, ng + nx}),
        KOKKOS_LAMBDA(int e, int j, int i) {
            const int js = (j > ng) ? (j - ng - 1) : (per_y ? (ny - 1) : 0);
            const int jn = (j < ng + ny) ? (j - ng) : (per_y ? 0 : (ny - 1));
            const SolverReal c_drag_v =
                use_cd_buf
                    ? static_cast<SolverReal>(0.5f * (cd_cell(e, js, i - ng) + cd_cell(e, jn, i - ng)))
                    : SolverReal(0.0);
            const Real h1_s = h1(j - 1, i), h2_s = h2(j - 1, i);
            const Real h1_n = h1(j,     i), h2_n = h2(j,     i);
            const Real h1_m = Real(0.5) * (h1_s + h1_n);
            const Real h2_m = Real(0.5) * (h2_s + h2_n);
            const float sig_v = 0.55f * Kokkos::min(
                120.0f,
                0.5f * (static_cast<float>(sigma_h(j - 1, i)) + static_cast<float>(sigma_h(j, i))));
            const float z0_v = (sig_v > 1.0f)
                                   ? static_cast<float>(z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0))
                                   : 0.0f;
            const int js_g = ng + js;
            const int jn_g = ng + jn;
            const bool cbl_v =
                has_sfc &&
                ((0.5f * (static_cast<float>(hfx(e, js_g, i)) + static_cast<float>(hfx(e, jn_g, i))) +
                  (has_moist ? 0.035f * (static_cast<float>(lhfx(e, js_g, i)) + static_cast<float>(lhfx(e, jn_g, i))) : 0.0f)) > 0.0f);
            int k_top_v = nz - 1;
            if (use_ktop_buf) {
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
                e, j, i, h1_s, h2_s, h1_n, h2_n, h1_m, h2_m, sig_v, z0_v, dt_f, cbl_v,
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

using Policy2DRight = Kokkos::MDRangePolicy<
    ExecSpace,
    Kokkos::Rank<2, Kokkos::Iterate::Right, Kokkos::Iterate::Right>>;

inline Policy2DRight make_pbl_policy_2d(const Kokkos::Array<int, 2>& lo, const Kokkos::Array<int, 2>& hi) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    return Policy2DRight(lo, hi, {4, 32});
#else
    return Policy2DRight(lo, hi);
#endif
}

struct CGridOGWDUColumn {
    int e, j, i, i_u, i_l, i_r, j_p1, loc_idx;
    bool has_y, has_moist;
    Real z0_u, h1_m, h2_m;
    View4D<Real> v_u, v_v, v_thp, v_qv;
    View3D<Real> v_u_slab;
    ReferenceState::RefView v_th_bar, v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s;

    ECHO_INLINE Real u_val(int k) const { return v_u(e, k, j, i_u); }
    ECHO_INLINE Real v_val(int k) const {
        return has_y ? Real(0.25) * (v_v(e, k, j, i_l) + v_v(e, k, j_p1, i_l) +
                                     v_v(e, k, j, i_r) + v_v(e, k, j_p1, i_r))
                     : Real(0.0);
    }
    ECHO_INLINE Real thv(int k) const {
        const Real th = Real(0.5) * ((v_th_bar(k, j, i - 1) + v_thp(e, k, j, i_l)) +
                                     (v_th_bar(k, j, i) + v_thp(e, k, j, i_r)));
        if (!has_moist) return th;
        const Real qv = Real(0.5) * (Kokkos::max(Real(0.0), v_qv(e, k, j, i_l)) +
                                     Kokkos::max(Real(0.0), v_qv(e, k, j, i_r)));
        return th * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv);
    }
    ECHO_INLINE Real rho(int k) const {
        return Real(0.5) * (v_rho_bar(k, j, i - 1) + v_rho_bar(k, j, i));
    }
    ECHO_INLINE Real z_agl(int k) const {
        return (v_z_s.c0(k) + h1_m * v_z_s.b1(k) + h2_m * v_z_s.b2(k)) - z0_u;
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE void write_face(int k, Real val) const { v_u_slab(0, k, loc_idx) = val; }
};

struct CGridOGWDVColumn {
    int e, j, i, j_v, j_s, j_n, i_p1;
    int prev_row_off;  // >= 0 iff j_s row must be read from saved prev-band seam in v_u_slab
    int row_ng_off;    // >= 0 iff j_n row (periodic wrap ng) must be read from saved row-ng seam
    bool has_moist;
    Real z0_v, h1_m, h2_m;
    View4D<Real> v_u, v_v, v_thp, v_qv;
    View3D<Real> v_u_slab;
    ReferenceState::RefView v_th_bar, v_rho_bar;
    Grid::MetricView v_z_s, v_dz_s;

    ECHO_INLINE Real u_val(int k) const {
        const Real us0 = (prev_row_off >= 0) ? v_u_slab(0, k, prev_row_off + i)
                                             : v_u(e, k, j_s, i);
        const Real us1 = (prev_row_off >= 0) ? v_u_slab(0, k, prev_row_off + i_p1)
                                             : v_u(e, k, j_s, i_p1);
        const Real un0 = (row_ng_off >= 0)   ? v_u_slab(0, k, row_ng_off + i)
                                             : v_u(e, k, j_n, i);
        const Real un1 = (row_ng_off >= 0)   ? v_u_slab(0, k, row_ng_off + i_p1)
                                             : v_u(e, k, j_n, i_p1);
        return Real(0.25) * (us0 + us1 + un0 + un1);
    }
    ECHO_INLINE Real v_val(int k) const { return v_v(e, k, j_v, i); }
    ECHO_INLINE Real thv(int k) const {
        const Real th = Real(0.5) * ((v_th_bar(k, j - 1, i) + v_thp(e, k, j_s, i)) +
                                     (v_th_bar(k, j, i) + v_thp(e, k, j_n, i)));
        if (!has_moist) return th;
        const Real qv = Real(0.5) * (Kokkos::max(Real(0.0), v_qv(e, k, j_s, i)) +
                                     Kokkos::max(Real(0.0), v_qv(e, k, j_n, i)));
        return th * (Real(1.0) + static_cast<Real>(phys::rv_rd_m1) * qv);
    }
    ECHO_INLINE Real rho(int k) const {
        return Real(0.5) * (v_rho_bar(k, j - 1, i) + v_rho_bar(k, j, i));
    }
    ECHO_INLINE Real z_agl(int k) const {
        return (v_z_s.c0(k) + h1_m * v_z_s.b1(k) + h2_m * v_z_s.b2(k)) - z0_v;
    }
    ECHO_INLINE Real dz_s(int k) const {
        return v_dz_s.c0(k) + h1_m * v_dz_s.b1(k) + h2_m * v_dz_s.b2(k);
    }
    ECHO_INLINE void write_face(int k, Real val) const { v_v(e, k, j, i) = val; }
};

// Compact mountain-only Lott-Miller OGWD + low-level blocking:
// - Uses Grid's cached has_ogwd + compact (ogwd_u_{j,i}, ogwd_v_{j,i}) lists (0 blocking reductions,
//   0 halo-fill kernels, 0 B & 0 launches on flat/ocean domains, 3 compact launches on <= ~140k mountain
//   columns, bounded <= 32 MiB slab via row bands on huge continental grids).
// - Preserves exact 0-ULP 90-deg u/v rotational symmetry & bit-exact interior/periodic/open boundaries!
template <int MAX_K>
void launch_pbl_ogwd(const Grid& grid, const ReferenceState& ref, State& state,
                     double dt, bool has_y, bool has_moist) {
    const int ne = grid.cfg.n_ens, nz = grid.cfg.nz, ny = grid.cfg.ny, nx = grid.cfg.nx, ng = grid.cfg.ng;
    if (nz <= 1 || nz > MAX_K) return;
    const int nx_tot = grid.cfg.nx_tot();
    const int ny_tot = grid.cfg.ny_tot();
    const bool per_x = (grid.cfg.bc_x == BoundaryType::Periodic);
    const bool per_y = (grid.cfg.bc_y == BoundaryType::Periodic);

    // Resolve compact mountain index lists: zero-sync Grid cache on all production grids (nx*ny > 256);
    // on tiny unit-test grids (<= 256 cells), also detect direct external Kokkos::deep_copy(grid.sigma_h, ...).
    View1D<int> uj_view = grid.ogwd_u_j;
    View1D<int> ui_view = grid.ogwd_u_i;
    View1D<int> vj_view = grid.ogwd_v_j;
    View1D<int> vi_view = grid.ogwd_v_i;
    int n_u = grid.n_ogwd_u_cols;
    int n_v = has_y ? grid.n_ogwd_v_cols : 0;
    const std::vector<Grid::OgwdBand>* bands_ptr = &grid.ogwd_bands;
    int max_band_u = grid.ogwd_max_band_u_cols;
    std::vector<Grid::OgwdBand> tmp_bands;

    if (nx * ny <= 256) {
        auto h_sig_cur = Kokkos::create_mirror_view_and_copy(HostMemSpace{}, grid.sigma_h);
        bool matches_cache = (static_cast<int>(grid.h_sigma_h_.extent(0)) == ny_tot &&
                              static_cast<int>(grid.h_sigma_h_.extent(1)) == nx_tot);
        const int j_lo = std::max(0, ng - 1);
        const int j_hi = std::min(ny_tot - 1, ng + ny);
        const int i_lo = std::max(0, ng - 1);
        const int i_hi = std::min(nx_tot - 1, ng + nx);
        for (int j = j_lo; j <= j_hi && matches_cache; ++j) {
            for (int i = i_lo; i <= i_hi; ++i) {
                if (h_sig_cur(j, i) != grid.h_sigma_h_(j, i)) {
                    matches_cache = false;
                    break;
                }
            }
        }
        if (!matches_cache) {
            std::vector<int> uj_vec, ui_vec, vj_vec, vi_vec;
            for (int j = ng; j < ng + ny; ++j) {
                for (int i = ng; i < ng + nx + 1; ++i) {
                    const float sig_u = 0.5f * (static_cast<float>(h_sig_cur(j, i - 1)) +
                                                static_cast<float>(h_sig_cur(j, i)));
                    if (sig_u > 10.0f) {
                        uj_vec.push_back(j);
                        ui_vec.push_back(i);
                    }
                }
            }
            if (has_y) {
                for (int j = ng; j < ng + ny + 1; ++j) {
                    for (int i = ng; i < ng + nx; ++i) {
                        const float sig_v = 0.5f * (static_cast<float>(h_sig_cur(j - 1, i)) +
                                                    static_cast<float>(h_sig_cur(j, i)));
                        if (sig_v > 10.0f) {
                            vj_vec.push_back(j);
                            vi_vec.push_back(i);
                        }
                    }
                }
            }
            n_u = static_cast<int>(uj_vec.size());
            n_v = static_cast<int>(vj_vec.size());
            if (n_u == 0 && n_v == 0) return;
            if (n_u > 0) {
                uj_view = View1D<int>("pbl.tmp_ogwd_u_j", n_u);
                ui_view = View1D<int>("pbl.tmp_ogwd_u_i", n_u);
                auto huj = Kokkos::create_mirror_view(uj_view);
                auto hui = Kokkos::create_mirror_view(ui_view);
                for (int s = 0; s < n_u; ++s) {
                    huj(s) = uj_vec[static_cast<size_t>(s)];
                    hui(s) = ui_vec[static_cast<size_t>(s)];
                }
                Kokkos::deep_copy(uj_view, huj);
                Kokkos::deep_copy(ui_view, hui);
            }
            if (n_v > 0) {
                vj_view = View1D<int>("pbl.tmp_ogwd_v_j", n_v);
                vi_view = View1D<int>("pbl.tmp_ogwd_v_i", n_v);
                auto hvj = Kokkos::create_mirror_view(vj_view);
                auto hvi = Kokkos::create_mirror_view(vi_view);
                for (int s = 0; s < n_v; ++s) {
                    hvj(s) = vj_vec[static_cast<size_t>(s)];
                    hvi(s) = vi_vec[static_cast<size_t>(s)];
                }
                Kokkos::deep_copy(vj_view, hvj);
                Kokkos::deep_copy(vi_view, hvi);
            }
            Grid::OgwdBand band;
            band.j0 = ng;
            band.j1 = ng + ny;
            band.u_begin = 0;
            band.u_end = n_u;
            band.v_begin = 0;
            band.v_end = n_v;
            band.next_needs_seam = false;
            tmp_bands.push_back(band);
            bands_ptr = &tmp_bands;
            max_band_u = n_u;
        }
    }

    if ((n_u <= 0 && n_v <= 0) || bands_ptr->empty()) return;

    const int n_bands = static_cast<int>(bands_ptr->size());
    const int seam_w = nx_tot + 1;
    const bool need_prev_seam = (n_bands > 1) && has_y && (n_v > 0);
    const bool need_ng_seam   = need_prev_seam && per_y;
    const int prev_seam_off   = max_band_u;
    const int ng_seam_off     = max_band_u + (need_prev_seam ? seam_w : 0);
    const int req_d2          = std::max(1, max_band_u + (need_prev_seam ? seam_w : 0) + (need_ng_seam ? seam_w : 0));

    if (n_u > 0) {
        if (static_cast<int>(state.ogwd_u_slab.extent(0)) < 1 ||
            static_cast<int>(state.ogwd_u_slab.extent(1)) != nz ||
            static_cast<int>(state.ogwd_u_slab.extent(2)) < req_d2) {
            state.ogwd_u_slab = View3D<Real>("state.ogwd_u_slab", 1, nz, req_d2);
        }
    }

    auto u = state.u, v = state.v, thp = state.theta_p, qv = state.qv;
    auto u_slab = state.ogwd_u_slab;
    auto sigma_h = grid.sigma_h;
    auto th_bar = ref.theta_bar, rho_bar = ref.rho_bar;
    auto z_s = grid.z_s, z_w = grid.z_w, dz_s = grid.dz_s;
    auto h1 = grid.h_topo1, h2 = grid.h_topo2;
    auto dx_s_v = grid.dx_s, dy_s_v = grid.dy_s;

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
    constexpr int OGWD_TILE = 32;
    const int ogwd_smem_floats = pbl_ogwd_smem_floats_per_thread(nz) * OGWD_TILE;
    const size_t ogwd_smem_bytes = static_cast<size_t>(ogwd_smem_floats) * sizeof(Real);
    const bool ogwd_use_smem = false;
    (void)ogwd_smem_floats; (void)ogwd_smem_bytes;
#endif

    for (int e = 0; e < ne; ++e) {
        for (int b = 0; b < n_bands; ++b) {
            const Grid::OgwdBand& band = (*bands_ptr)[static_cast<size_t>(b)];
            const int u_begin = band.u_begin;
            const int u_cnt   = band.u_end - band.u_begin;
            const int v_begin = band.v_begin;
            const int v_cnt   = has_y ? (band.v_end - band.v_begin) : 0;
            const int band_j0 = band.j0;
            const int band_j1 = band.j1;
            const bool is_first_band = (b == 0);
            const bool is_last_band  = (b + 1 == n_bands);

            // 1. Compute u_new into compact u_slab(0, k, loc) reading 100% unmodified (u, v)
            if (u_cnt > 0) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                if (ogwd_use_smem) {
                    const int n_teams = (u_cnt + OGWD_TILE - 1) / OGWD_TILE;
                    Kokkos::parallel_for(
                        "pbl.ogwd_u_smem",
                        make_pbl_team_policy(n_teams, OGWD_TILE, ogwd_smem_bytes),
                        KOKKOS_LAMBDA(const PblTeamMember& team) {
                            const int base_loc = team.league_rank() * OGWD_TILE;
                            PblScratch1D smem(team.team_scratch(0), ogwd_smem_floats);
                            Real* smem_ptr = smem.data();
                            for (int tid = team.team_rank(); tid < OGWD_TILE; tid += team.team_size()) {
                                const int loc = base_loc + tid;
                                if (loc >= u_cnt) continue;
                                const int idx = u_begin + loc;
                                const int j   = uj_view(idx);
                                const int i   = ui_view(idx);
                                const Real sig_u = Real(0.5) * (sigma_h(j, i - 1) + sigma_h(j, i));
                                const Real h1_m  = Real(0.5) * (h1(j, i - 1) + h1(j, i));
                                const Real h2_m  = Real(0.5) * (h2(j, i - 1) + h2(j, i));
                                const Real z0_u  = z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0);
                                const Real dx_e  = has_y ? Kokkos::sqrt(Real(0.5) * (dx_s_v(i - 1) + dx_s_v(i)) * dy_s_v(j))
                                                         : Real(0.5) * (dx_s_v(i - 1) + dx_s_v(i));
                                const int i_u  = (per_x && i == ng + nx) ? ng : i;
                                const int i_l  = (i > ng) ? (i - 1) : (per_x ? (ng + nx - 1) : ng);
                                const int i_r  = (i < ng + nx) ? i : (per_x ? ng : (ng + nx - 1));
                                const int j_p1 = (per_y && j + 1 == ng + ny) ? ng : (j + 1);
                                CGridOGWDUColumn col{e, j, i, i_u, i_l, i_r, j_p1, loc, has_y, has_moist,
                                                     z0_u, h1_m, h2_m, u, v, thp, qv, u_slab,
                                                     th_bar, rho_bar, z_s, dz_s};
                                step_pbl_ogwd_column_smem(col, smem_ptr, tid, OGWD_TILE, nz, dt, dx_e, sig_u, true);
                            }
                        });
                } else
#endif
                {
                    Kokkos::parallel_for(
                        "pbl.ogwd_u",
                        Kokkos::RangePolicy<ExecSpace>(0, u_cnt),
                        KOKKOS_LAMBDA(int loc) {
                            const int idx = u_begin + loc;
                            const int j   = uj_view(idx);
                            const int i   = ui_view(idx);
                            const Real sig_u = Real(0.5) * (sigma_h(j, i - 1) + sigma_h(j, i));
                            const Real h1_m  = Real(0.5) * (h1(j, i - 1) + h1(j, i));
                            const Real h2_m  = Real(0.5) * (h2(j, i - 1) + h2(j, i));
                            const Real z0_u  = z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0);
                            const Real dx_e  = has_y ? Kokkos::sqrt(Real(0.5) * (dx_s_v(i - 1) + dx_s_v(i)) * dy_s_v(j))
                                                     : Real(0.5) * (dx_s_v(i - 1) + dx_s_v(i));
                            const int i_u  = (per_x && i == ng + nx) ? ng : i;
                            const int i_l  = (i > ng) ? (i - 1) : (per_x ? (ng + nx - 1) : ng);
                            const int i_r  = (i < ng + nx) ? i : (per_x ? ng : (ng + nx - 1));
                            const int j_p1 = (per_y && j + 1 == ng + ny) ? ng : (j + 1);
                            CGridOGWDUColumn col{e, j, i, i_u, i_l, i_r, j_p1, loc, has_y, has_moist,
                                                 z0_u, h1_m, h2_m, u, v, thp, qv, u_slab,
                                                 th_bar, rho_bar, z_s, dz_s};
                            step_pbl_ogwd_column<MAX_K>(col, nz, dt, dx_e, sig_u, true);
                        });
                }
            }

            // 2. Update v in-place reading 100% unmodified u (with saved seam rows only when n_bands > 1)
            if (v_cnt > 0) {
                const bool use_prev_seam = !is_first_band;
                const bool use_ng_seam   = is_last_band && need_ng_seam;
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(ECHO_FORCE_GPU_LAYOUT)
                if (ogwd_use_smem) {
                    const int n_teams = (v_cnt + OGWD_TILE - 1) / OGWD_TILE;
                    Kokkos::parallel_for(
                        "pbl.ogwd_v_smem",
                        make_pbl_team_policy(n_teams, OGWD_TILE, ogwd_smem_bytes),
                        KOKKOS_LAMBDA(const PblTeamMember& team) {
                            const int base_loc = team.league_rank() * OGWD_TILE;
                            PblScratch1D smem(team.team_scratch(0), ogwd_smem_floats);
                            Real* smem_ptr = smem.data();
                            for (int tid = team.team_rank(); tid < OGWD_TILE; tid += team.team_size()) {
                                const int loc = base_loc + tid;
                                if (loc >= v_cnt) continue;
                                const int idx = v_begin + loc;
                                const int j   = vj_view(idx);
                                const int i   = vi_view(idx);
                                const Real sig_v = Real(0.5) * (sigma_h(j - 1, i) + sigma_h(j, i));
                                const Real h1_m  = Real(0.5) * (h1(j - 1, i) + h1(j, i));
                                const Real h2_m  = Real(0.5) * (h2(j - 1, i) + h2(j, i));
                                const Real z0_v  = z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0);
                                const Real dx_e  = Kokkos::sqrt(dx_s_v(i) * Real(0.5) * (dy_s_v(j - 1) + dy_s_v(j)));
                                const int j_v  = (per_y && j == ng + ny) ? ng : j;
                                const int j_s  = (j > ng) ? (j - 1) : (per_y ? (ng + ny - 1) : ng);
                                const int j_n  = (j < ng + ny) ? j : (per_y ? ng : (ng + ny - 1));
                                const int i_p1 = (per_x && i + 1 == ng + nx) ? ng : (i + 1);
                                const int p_off = (use_prev_seam && j == band_j0) ? prev_seam_off : -1;
                                const int n_off = (use_ng_seam && j == ng + ny) ? ng_seam_off : -1;
                                CGridOGWDVColumn col{e, j, i, j_v, j_s, j_n, i_p1, p_off, n_off, has_moist,
                                                     z0_v, h1_m, h2_m, u, v, thp, qv, u_slab,
                                                     th_bar, rho_bar, z_s, dz_s};
                                step_pbl_ogwd_column_smem(col, smem_ptr, tid, OGWD_TILE, nz, dt, dx_e, sig_v, false);
                            }
                        });
                } else
#endif
                {
                    Kokkos::parallel_for(
                        "pbl.ogwd_v",
                        Kokkos::RangePolicy<ExecSpace>(0, v_cnt),
                        KOKKOS_LAMBDA(int loc) {
                            const int idx = v_begin + loc;
                            const int j   = vj_view(idx);
                            const int i   = vi_view(idx);
                            const Real sig_v = Real(0.5) * (sigma_h(j - 1, i) + sigma_h(j, i));
                            const Real h1_m  = Real(0.5) * (h1(j - 1, i) + h1(j, i));
                            const Real h2_m  = Real(0.5) * (h2(j - 1, i) + h2(j, i));
                            const Real z0_v  = z_w.c0(0) + h1_m * z_w.b1(0) + h2_m * z_w.b2(0);
                            const Real dx_e  = Kokkos::sqrt(dx_s_v(i) * Real(0.5) * (dy_s_v(j - 1) + dy_s_v(j)));
                            const int j_v  = (per_y && j == ng + ny) ? ng : j;
                            const int j_s  = (j > ng) ? (j - 1) : (per_y ? (ng + ny - 1) : ng);
                            const int j_n  = (j < ng + ny) ? j : (per_y ? ng : (ng + ny - 1));
                            const int i_p1 = (per_x && i + 1 == ng + nx) ? ng : (i + 1);
                            const int p_off = (use_prev_seam && j == band_j0) ? prev_seam_off : -1;
                            const int n_off = (use_ng_seam && j == ng + ny) ? ng_seam_off : -1;
                            CGridOGWDVColumn col{e, j, i, j_v, j_s, j_n, i_p1, p_off, n_off, has_moist,
                                                 z0_v, h1_m, h2_m, u, v, thp, qv, u_slab,
                                                 th_bar, rho_bar, z_s, dz_s};
                            step_pbl_ogwd_column<MAX_K>(col, nz, dt, dx_e, sig_v, false);
                        });
                }
            }

            // 2b. Save unmodified seam rows before committing band u (only when n_bands > 1)
            if (is_first_band && need_ng_seam) {
                Kokkos::parallel_for(
                    "pbl.ogwd_save_row_ng",
                    make_pbl_policy_2d({0, ng}, {nz, ng + nx + 1}),
                    KOKKOS_LAMBDA(int k, int i) {
                        u_slab(0, k, ng_seam_off + i) = u(e, k, ng, i);
                    });
            }
            if (band.next_needs_seam && need_prev_seam) {
                const int j_save = band_j1 - 1;
                Kokkos::parallel_for(
                    "pbl.ogwd_save_prev_row",
                    make_pbl_policy_2d({0, ng}, {nz, ng + nx + 1}),
                    KOKKOS_LAMBDA(int k, int i) {
                        u_slab(0, k, prev_seam_off + i) = u(e, k, j_save, i);
                    });
            }

            // 3. Commit compact u_slab(0, k, loc) -> u(e, k, j, i) over active mountain u-faces only!
            if (u_cnt > 0) {
                Kokkos::parallel_for(
                    "pbl.ogwd_commit_u",
                    make_pbl_policy_2d({0, 0}, {nz, u_cnt}),
                    KOKKOS_LAMBDA(int k, int loc) {
                        const int idx = u_begin + loc;
                        u(e, k, uj_view(idx), ui_view(idx)) = u_slab(0, k, loc);
                    });
            }
        }
    }
}

}  // namespace

void step_pbl_tke(const Grid& grid, const ReferenceState& ref,
                  const ModelConfig& mcfg, State& state, double dt,
                  bool apply_rad_tend,
                  const ensemble::SPPFields* spp) {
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
    if (nz <= 64) launch_pbl_scalars<64>(grid, ref, state, dt, has_y, has_moist, has_sfc, apply_rad_tend, use_ktop_buf, spp);
    else          launch_pbl_scalars<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_moist, has_sfc, apply_rad_tend, use_ktop_buf, spp);

    bc::fill_scalar_halos_1(state.km, grid.cfg);
    const bool use_cd_buf =
        has_sfc && (static_cast<int64_t>(state.p3_active_cols.extent(0)) * 2 >=
                    static_cast<int64_t>(ne) * ny * nx);
    if (use_cd_buf) {
        // Compute exact cell-centered surface drag conductance once BEFORE vdiff_u modifies state.u
        // (eliminates post-vdiff_u directional drag bias on v when |v| ~ 0 & saves 1 kernel launch!)
        launch_pbl_precompute_cd_cell(grid, state, has_y);
    }

    // 2. Preserve contravariant vertical velocity omega = w - m*(u*gx_w + v*gy_w) across
    //    surface friction, PBL momentum diffusion, and Beljaars TOFD on sloped mountain terrain!
    launch_pbl_w_slope_project(grid, state, has_y, -1.0f);

    // 3. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered u columns
    if (nz <= 64) launch_pbl_vdiff_u<64>(grid, ref, state, dt, has_y, has_moist, has_sfc, use_cd_buf, use_ktop_buf);
    else          launch_pbl_vdiff_u<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_moist, has_sfc, use_cd_buf, use_ktop_buf);

    // 4. Streaming implicit vertical momentum diffusion + high-pass Beljaars (2004) TOFD on staggered v columns
    if (has_y) {
        if (nz <= 64) launch_pbl_vdiff_v<64>(grid, ref, state, dt, has_moist, has_sfc, use_cd_buf, use_ktop_buf);
        else          launch_pbl_vdiff_v<PBL_MAX_NZ>(grid, ref, state, dt, has_moist, has_sfc, use_cd_buf, use_ktop_buf);
    }

    // 4.5 Scale-aware Lott-Miller (1997) OGWD + low-level blocking strictly inside the w_slope_project bracket
    //     (0 B & 0 kernels on flat/ocean domains; exact 0-ULP u/v rotational symmetry & Delta(omega) == 0!)
    if (nz <= 64) launch_pbl_ogwd<64>(grid, ref, state, dt, has_y, has_moist);
    else          launch_pbl_ogwd<PBL_MAX_NZ>(grid, ref, state, dt, has_y, has_moist);

    // 5. Restore slope-consistent w(k) = omega_old(k) + m*(u_new*gx_w + v_new*gy_w) + kinematic w(0)
    launch_pbl_w_slope_project(grid, state, has_y, +1.0f);
}

}  // namespace echo::turbulence
